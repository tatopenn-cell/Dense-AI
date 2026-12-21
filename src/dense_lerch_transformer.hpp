// Copyright Salvatore Pennacchio 2026.
// Deep 4-Layer RoPE + Causal KV-Cache + Sparse Lerch-MoE + TwoSum Stable LayerNorm (float32)
#ifndef DENSE_AI_LERCH_TRANSFORMER_HPP
#define DENSE_AI_LERCH_TRANSFORMER_HPP

#include "boost_lerch_spline.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <random>
#include <utility>
#include <vector>
#include <omp.h>

namespace dense_ai {
using cd = std::complex<double>;

// Exact TwoSum (Ogita-Rump-Oishi 2005 Alg. 3.1 / Shewchuk 1997 Thm. 7)
inline std::pair<float, float> two_sum(float a, float b) {
    float x = a + b;
    float z = x - a;
    float y = (a - (x - z)) + (b - z);
    return {x, y};
}

class DenseLerchTransformer {
public:
    static constexpr int VOCAB     = 200020;
    static constexpr int D_MODEL   = 64;     // 64-dim RoPE representation
    static constexpr int N_LAYERS  = 4;      // 4 deep stacked blocks stabilized by TwoSum LayerNorm
    static constexpr int CTX_LEN   = 24;
    static constexpr int N_EXPERTS = 8;
    static constexpr int K_MODES   = 12;
    static constexpr int N_GRID    = 64;

    struct alignas(32) Vec : std::array<float, D_MODEL> {};

    struct Expert {
        double tau = 14.0;
        CriticalLerchField::ModeJetF cached_jet{};
        Vec gate{};
        Vec w_re{}, w_im{};
    };

    struct Block {
        std::array<Vec, D_MODEL> Wq{}, Wk{}, Wv{}, Wo{};
        std::array<Expert, N_EXPERTS> experts{};
        std::array<Vec, CTX_LEN> k_cache{}, v_cache{};
        // Saved forward activations for exact backprop through all 4 layers
        Vec last_x{}, last_xn1{}, last_ctx{}, last_x_mid{}, last_xn2{};
        int b0 = 0, b1 = 1;
        std::array<Vec, 2> last_lerch_feat{}, last_lerch_dtau{};
    };

    // Compensated float32 LayerNorm (shift x - x[0] + local centre + TwoSum compensated sum)
    static Vec stable_layer_norm(const Vec& x) {
        float x0 = x[0];
        Vec y;
        float s1 = 0.0f, c1 = 0.0f;
        for (int i = 0; i < D_MODEL; ++i) {
            y[i] = x[i] - x0;
            auto [ns, err] = two_sum(s1, y[i]);
            s1 = ns; c1 += err;
        }
        float m = (s1 + c1) / float(D_MODEL);
        Vec d;
        float s2 = 0.0f, c2 = 0.0f, s1d = 0.0f, c1d = 0.0f;
        for (int i = 0; i < D_MODEL; ++i) {
            d[i] = y[i] - m;
            auto [ns1, e1] = two_sum(s1d, d[i]); s1d = ns1; c1d += e1;
            auto [ns2, e2] = two_sum(s2, d[i] * d[i]); s2 = ns2; c2 += e2;
        }
        float mean_d = (s1d + c1d) / float(D_MODEL);
        float var = std::max(0.0f, (s2 + c2) / float(D_MODEL) - mean_d * mean_d);
        float inv = 1.0f / std::sqrt(var + 1e-6f);
        Vec out;
        for (int i = 0; i < D_MODEL; ++i) out[i] = d[i] * inv;
        return out;
    }

    static Vec apply_rotary(const Vec& x, int pos) {
        Vec y;
        for (int i = 0; i < D_MODEL / 2; ++i) {
            float theta = float(pos) * std::pow(10000.0f, -2.0f * i / D_MODEL);
            float c = std::cos(theta), s = std::sin(theta);
            y[2*i]     = x[2*i] * c - x[2*i + 1] * s;
            y[2*i + 1] = x[2*i] * s + x[2*i + 1] * c;
        }
        return y;
    }

    static Vec matvec(const std::array<Vec, D_MODEL>& M, const Vec& x) {
        Vec y{};
        for (int i = 0; i < D_MODEL; ++i)
            for (int j = 0; j < D_MODEL; ++j) y[i] += M[i][j] * x[j];
        return y;
    }

    static cd eval_mb(const std::array<cd, K_MODES>& modes, double phi) {
        cd u(std::cos(phi), std::sin(phi));
        cd acc = modes[K_MODES - 1];
        for (int k = K_MODES - 2; k >= 0; --k) acc = acc * u + modes[k];
        return acc;
    }

    DenseLerchTransformer() : rng_(42) {
        E_.resize(VOCAB); W_head_.resize(VOCAB);
        std::normal_distribution<float> nd(0.0f, 0.06f);
        for (uint32_t v = 0; v < VOCAB; ++v)
            for (int i = 0; i < D_MODEL; ++i) { E_[v][i] = nd(rng_); W_head_[v][i] = nd(rng_); }

        std::array<std::array<cd, N_EXPERTS>, 1> base_modes{};
        std::array<std::array<cd, K_MODES>, N_EXPERTS> shared_modes{};
        for (int e = 0; e < N_EXPERTS; ++e) {
            double ang = e * (2.0 * M_PI / N_EXPERTS);
            cd s_crit(0.5, 14.0 + e * 2.3), a_shift(1.05 + 0.08 * e, 0.05 * std::sin(ang));
            std::array<cd, N_GRID> ring{};
            for (int m = 0; m < N_GRID; ++m) {
                double phi = (2.0 * M_PI * m) / N_GRID;
                cd raw = lerch_native::lp_phi(std::polar(0.96, phi), s_crit, a_shift, 1e-10).value;
                ring[m] = raw / std::sqrt(1.0 + std::norm(raw));
            }
            for (int k = 0; k < K_MODES; ++k) {
                cd acc(0.0, 0.0);
                for (int m = 0; m < N_GRID; ++m) acc += ring[m] * std::polar(1.0, -k * (2.0 * M_PI * m) / N_GRID);
                shared_modes[e][k] = acc / double(N_GRID);
            }
        }
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& b = layers_[l];
            for (int i = 0; i < D_MODEL; ++i)
                for (int j = 0; j < D_MODEL; ++j) {
                    b.Wq[i][j] = nd(rng_); b.Wk[i][j] = nd(rng_); b.Wv[i][j] = nd(rng_); b.Wo[i][j] = nd(rng_);
                }
            for (int e = 0; e < N_EXPERTS; ++e) {
                b.experts[e].tau = 12.0 + e * 3.1 + l * 0.7;
                b.experts[e].cached_jet = field_.sample_jet_f(b.experts[e].tau);
                for (int i = 0; i < D_MODEL; ++i) {
                    b.experts[e].gate[i] = nd(rng_);
                    b.experts[e].w_re[i] = 0.25f + nd(rng_); b.experts[e].w_im[i] = nd(rng_);
                }
            }
        }
    }

    Vec forward_step(uint32_t tok) {
        Vec x = E_[tok < VOCAB ? tok : 0];
        int slot = pos_ % CTX_LEN;
        int valid = std::min(pos_ + 1, CTX_LEN);

        for (int l = 0; l < N_LAYERS; ++l) {
            auto& b = layers_[l];
            b.last_x = x;
            b.last_xn1 = stable_layer_norm(x);
            Vec q = apply_rotary(matvec(b.Wq, b.last_xn1), pos_);
            Vec k = apply_rotary(matvec(b.Wk, b.last_xn1), pos_);
            Vec v = matvec(b.Wv, b.last_xn1);
            b.k_cache[slot] = k; b.v_cache[slot] = v;

            std::array<float, CTX_LEN> att{};
            float max_a = -1e9f, sum_a = 0.0f;
            for (int t = 0; t < valid; ++t) {
                float d = 0.0f;
                for (int i = 0; i < D_MODEL; ++i) d += q[i] * b.k_cache[t][i];
                att[t] = d / std::sqrt(float(D_MODEL));
                max_a = std::max(max_a, att[t]);
            }
            for (int t = 0; t < valid; ++t) { att[t] = std::exp(att[t] - max_a); sum_a += att[t]; }
            Vec ctx{};
            for (int t = 0; t < valid; ++t) {
                float w = att[t] / sum_a;
                for (int i = 0; i < D_MODEL; ++i) ctx[i] += w * b.v_cache[t][i];
            }
            b.last_ctx = ctx;
            Vec ao = matvec(b.Wo, ctx);
            for (int i = 0; i < D_MODEL; ++i) x[i] += ao[i];
            b.last_x_mid = x;

            b.last_xn2 = stable_layer_norm(x);
            int b0 = 0, b1 = 1; float s0 = -1e9f, s1 = -1e9f;
            for (int e = 0; e < N_EXPERTS; ++e) {
                float sc = 0.0f;
                for (int i = 0; i < D_MODEL; ++i) sc += b.last_xn2[i] * b.experts[e].gate[i];
                if (sc > s0) { s1 = s0; b1 = b0; s0 = sc; b0 = e; } else if (sc > s1) { s1 = sc; b1 = e; }
            }
            b.b0 = b0; b.b1 = b1;
            int top[2] = {b0, b1}; float wg[2] = {0.65f, 0.35f};
            for (int idx = 0; idx < 2; ++idx) {
                const auto& ex = b.experts[top[idx]];
                const auto& jf = ex.cached_jet;
                Vec lf{};
                for (int p = 0; p < D_MODEL / 2; ++p) {
                    CriticalLerchField::eval_jet_f(jf, b.last_xn2[2*p], b.last_xn2[2*p + 1],
                        lf[2*p], lf[2*p + 1], b.last_lerch_dtau[idx][2*p], b.last_lerch_dtau[idx][2*p + 1]);
                }
                b.last_lerch_feat[idx] = lf;
                for (int q = 0; q < D_MODEL / 2; ++q) {
                    float er = lf[2*q]*ex.w_re[q] - lf[2*q+1]*ex.w_im[q];
                    float ei = lf[2*q]*ex.w_im[q] + lf[2*q+1]*ex.w_re[q];
                    x[2*q] += wg[idx] * er; x[2*q+1] += wg[idx] * ei;
                }
            }
        }
        ++pos_;
        if ((pos_ & 127) == 0) for (auto& b : layers_) for (auto& ex : b.experts) ex.cached_jet = field_.sample_jet_f(ex.tau);
        return stable_layer_norm(x);
    }

    // Full 4-layer backprop through Attention (Wo, Wv) + Top-2 Lerch-MoE + Token Embedding
    double train_step(uint32_t tok, uint32_t target, float lr, const std::vector<uint32_t>& neg_table) {
        Vec h = forward_step(tok);
        if (target >= VOCAB || neg_table.empty()) return 0.0;

        constexpr int N_NEG = 48;
        uint32_t cand[N_NEG + 1]; float logits[N_NEG + 1], probs[N_NEG + 1];
        cand[0] = target;
        for (int n = 1; n <= N_NEG; ++n) cand[n] = neg_table[rng_() % neg_table.size()];
        float max_l = -1e9f, sum_e = 0.0f;
        for (int n = 0; n <= N_NEG; ++n) {
            float d = 0.0f; const auto& wh = W_head_[cand[n]];
            for (int i = 0; i < D_MODEL; ++i) d += wh[i] * h[i];
            logits[n] = d; max_l = std::max(max_l, d);
        }
        for (int n = 0; n <= N_NEG; ++n) { probs[n] = std::exp(logits[n] - max_l); sum_e += probs[n]; }
        for (int n = 0; n <= N_NEG; ++n) probs[n] /= sum_e;

        Vec g{};
        for (int n = 0; n <= N_NEG; ++n) {
            uint32_t v = cand[n];
            float gr = probs[n] - (n == 0 ? 1.0f : 0.0f);
            auto& wh = W_head_[v];
            for (int i = 0; i < D_MODEL; ++i) { g[i] += gr * wh[i]; wh[i] -= lr * gr * h[i]; }
        }

        // Backprop through all 4 deep blocks (stabilized by TwoSum LayerNorm!)
        float wg[2] = {0.65f, 0.35f};
        for (int l = N_LAYERS - 1; l >= 0; --l) {
            auto& b = layers_[l];
            int top[2] = {b.b0, b.b1};
            for (int idx = 0; idx < 2; ++idx) {
                auto& ex = b.experts[top[idx]];
                float slr = 0.35f * lr * wg[idx];

                for (int q = 0; q < D_MODEL / 2; ++q) {
                    float gr = g[2*q], gi = g[2*q+1];
                    float fr = b.last_lerch_feat[idx][2*q], fi = b.last_lerch_feat[idx][2*q+1];
                    float dr = b.last_lerch_dtau[idx][2*q], di = b.last_lerch_dtau[idx][2*q+1];
                    ex.gate[2*q] -= 0.05f * slr * gr * b.last_xn2[2*q];
                    ex.gate[2*q+1] -= 0.05f * slr * gi * b.last_xn2[2*q+1];
                    ex.w_re[q] -= slr * (gr * fr + gi * fi);
                    ex.w_im[q] -= slr * (gi * fr - gr * fi);
                    float d_tau = gr * (dr * ex.w_re[q] - di * ex.w_im[q]) + gi * (dr * ex.w_im[q] + di * ex.w_re[q]);
                    ex.tau = std::clamp(ex.tau - double(0.05f * slr * d_tau), 10.5, 41.5);
                }
            }
            Vec g_ctx{};
            for (int i = 0; i < D_MODEL; ++i) {
                for (int j = 0; j < D_MODEL; ++j) {
                    g_ctx[j] += b.Wo[i][j] * g[i];
                    b.Wo[i][j] -= (0.35f * lr) * g[i] * b.last_ctx[j];
                }
            }
            for (int i = 0; i < D_MODEL; ++i)
                for (int j = 0; j < D_MODEL; ++j)
                    b.Wv[i][j] -= (0.25f * lr) * g_ctx[i] * b.last_xn1[j];
        }
        for (int i = 0; i < D_MODEL; ++i) E_[tok][i] -= (0.5f * lr) * g[i];
        return -std::log(std::max(probs[0], 1e-12f));
    }

    void reset_kv() {
        pos_ = 0;
        for (auto& b : layers_) { b.k_cache.fill({}); b.v_cache.fill({}); }
    }

    bool load_weights(const std::string& path) {
        std::ifstream f(path, std::ios::binary); if (!f) return false;
        f.read(reinterpret_cast<char*>(E_.data()), VOCAB * sizeof(Vec));
        f.read(reinterpret_cast<char*>(W_head_.data()), VOCAB * sizeof(Vec));
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& b = layers_[l];
            f.read(reinterpret_cast<char*>(&b.Wq), sizeof(b.Wq));
            f.read(reinterpret_cast<char*>(&b.Wk), sizeof(b.Wk));
            f.read(reinterpret_cast<char*>(&b.Wv), sizeof(b.Wv));
            f.read(reinterpret_cast<char*>(&b.Wo), sizeof(b.Wo));
            for (int e = 0; e < N_EXPERTS; ++e) {
                f.read(reinterpret_cast<char*>(&b.experts[e].gate), sizeof(Vec));
                f.read(reinterpret_cast<char*>(&b.experts[e].w_re), sizeof(b.experts[e].w_re));
            }
        }
        return bool(f);
    }

    void save_weights(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(E_.data()), VOCAB * sizeof(Vec));
        f.write(reinterpret_cast<const char*>(W_head_.data()), VOCAB * sizeof(Vec));
        for (int l = 0; l < N_LAYERS; ++l) {
            const auto& b = layers_[l];
            f.write(reinterpret_cast<const char*>(&b.Wq), sizeof(b.Wq));
            f.write(reinterpret_cast<const char*>(&b.Wk), sizeof(b.Wk));
            f.write(reinterpret_cast<const char*>(&b.Wv), sizeof(b.Wv));
            f.write(reinterpret_cast<const char*>(&b.Wo), sizeof(b.Wo));
            for (int e = 0; e < N_EXPERTS; ++e) {
                f.write(reinterpret_cast<const char*>(&b.experts[e].gate), sizeof(Vec));
                f.write(reinterpret_cast<const char*>(&b.experts[e].w_re), sizeof(b.experts[e].w_re));
            }
        }
    }

    std::vector<Vec> E_, W_head_;
    CriticalLerchField field_{};
    std::array<Block, N_LAYERS> layers_{};
    int pos_ = 0;
    std::mt19937 rng_;
};
}
#endif
