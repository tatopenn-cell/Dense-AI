// Copyright Salvatore Pennacchio 2026.
// Deep RoPE + Causal KV-Cache + Sparse Lerch-MoE + TwoSum Stable LayerNorm (float32), of any width and depth (DenseLerchTransformerT<D, layers, vocabulary>;
// DenseLerchTransformer is the one of 64 coordinates, 4 layers and 200020 tokens); RMSNorm, the rotary angles and the fixed-shape cache are the
// primitives of rotary_decoder_primitives.hpp (the rotary decoder of Dense-Armor). Three options, off by default (the stored weights are trained without them):
// use_rms_norm (RMSNorm instead of the stable LayerNorm), use_swiglu (a SwiGLU feed-forward after the MoE of every layer, swiglu.hpp) and matryoshka
// (the nested loss of Kusupati et al. 2022 on the head, with the prefix sizes MRL_DIMS of the shared head rows: the first 16 and 32 coordinates are a code too)
#ifndef DENSE_AI_LERCH_TRANSFORMER_HPP
#define DENSE_AI_LERCH_TRANSFORMER_HPP

#include "boost_lerch_spline.hpp"
#include "rotary_decoder_primitives.hpp"
#include "swiglu.hpp"
#include "simd_dot.hpp"
#include "dense_ai_portable.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <memory>
#include <random>
#include <thread>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace dense_ai {
using cd = std::complex<double>;

// Exact TwoSum (Ogita-Rump-Oishi 2005 Alg. 3.1 / Shewchuk 1997 Thm. 7)
inline std::pair<float, float> two_sum(float a, float b) {
    float x = a + b;
    float z = x - a;
    float y = (a - (x - z)) + (b - z);
    return {x, y};
}

// D_: the width (a multiple of 64: the attention has D_ / 64 heads of 64 coordinates), NL_: the layers, V_: the tokens
template <int D_ = 64, int NL_ = 4, int V_ = 200020>
class DenseLerchTransformerT {
    static_assert(D_ >= 64 && D_ % 64 == 0, "the width must be a multiple of 64");
public:
    static constexpr int VOCAB     = V_;
    static constexpr int D_MODEL   = D_;     // the representation
    static constexpr int N_LAYERS  = NL_;    // stacked blocks stabilized by TwoSum LayerNorm
    static constexpr int N_HEADS   = D_ / 64;
    static constexpr int CTX_LEN   = 24;
    static constexpr int N_EXPERTS = 8;
    static constexpr int K_MODES   = 12;
    static constexpr int N_GRID    = 64;
    static constexpr int SWIGLU_FF = 2 * D_;
    static constexpr int MRL_DIMS[3] = {D_ / 4, D_ / 2, D_};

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
        rotary::StaticKVCache<CTX_LEN, D_MODEL> cache{};
        SwiGLU ffn{D_MODEL, SWIGLU_FF};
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

    // RMSNorm of Dense-Armor (Zhang and Sennrich 2019, Eq.(4), eps inside the root), without gain; used instead of the stable LayerNorm when use_rms_norm is set
    static Vec rms_norm(const Vec& x) {
        Vec y;
        rotary::rms_norm<D_MODEL>(x.data(), nullptr, 1e-5f, y.data());
        return y;
    }
    Vec norm(const Vec& x) const { return use_rms_norm ? rms_norm(x) : stable_layer_norm(x); }

    static Vec apply_rotary(const Vec& x, int pos) {
        Vec y = x;
        float c[32], s[32];
        rotary::rotary_cs(pos, 64, c, s);
        rotary::apply_rotary_heads(y.data(), N_HEADS, 64, c, s);
        return y;
    }

    // y = M x with one dot product (eight independent accumulators, simd_dot.hpp) per row
    static Vec matvec(const std::array<Vec, D_MODEL>& M, const Vec& x) {
        Vec y{};
        for (int i = 0; i < D_MODEL; ++i) y[i] = dot(M[i].data(), x.data(), D_MODEL);
        return y;
    }

    // the score of every token of the vocabulary against h, split over `threads` threads (0: all), and the best one
    std::pair<uint32_t, float> best_token(const Vec& h, int threads = 0, float* scores = nullptr) const {
        const std::size_t nth = threads > 0 ? std::size_t(threads) : std::size_t(std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::pair<uint32_t, float>> part(nth, {0u, -3.0e38f});
        parallel_for(std::size_t(VOCAB), int(nth), [&](std::size_t b, std::size_t e) {
            std::pair<uint32_t, float> best{uint32_t(b), -3.0e38f};
            for (std::size_t v = b; v < e; ++v) {
                const float s = dot(W_head_[v].data(), h.data(), D_MODEL);
                if (scores) scores[v] = s;
                if (s > best.second) best = {uint32_t(v), s};
            }
            part[b / ((std::size_t(VOCAB) + nth - 1) / nth)] = best;
        });
        std::pair<uint32_t, float> best{0u, -3.0e38f};
        for (const auto& p : part) if (p.second > best.second) best = p;
        return best;
    }

    static cd eval_mb(const std::array<cd, K_MODES>& modes, double phi) {
        cd u(std::cos(phi), std::sin(phi));
        cd acc = modes[K_MODES - 1];
        for (int k = K_MODES - 2; k >= 0; --k) acc = acc * u + modes[k];
        return acc;
    }

    // A replica for data-parallel training (hogwild_trainer.hpp): it shares the embedding, the head and the spline field of `primary`, and has its own copy
    // of every other weight, its own caches and its own generator.
    DenseLerchTransformerT(DenseLerchTransformerT& primary, unsigned seed) : E_(primary.E_), W_head_(primary.W_head_), field_(primary.field_), rng_(seed), tied_(primary.tied_) {
        layers_ = primary.layers_;
        use_rms_norm = primary.use_rms_norm; use_swiglu = primary.use_swiglu; matryoshka = primary.matryoshka;
        swiglu_lr_scale = primary.swiglu_lr_scale; mrl_weight = primary.mrl_weight;
    }

    // tie_weights: the head is the embedding (one table of VOCAB rows instead of two, the weight tying of Press and Wolf 2017); the stored files then hold one table
    explicit DenseLerchTransformerT(bool tie_weights = false) : rng_(42), tied_(tie_weights) {
        E_own_.resize(VOCAB); E_ = E_own_.data();
        if (tied_) W_head_ = E_; else { H_own_.resize(VOCAB); W_head_ = H_own_.data(); }
        std::normal_distribution<float> nd(0.0f, 0.06f);
        for (uint32_t v = 0; v < VOCAB; ++v)
            for (int i = 0; i < D_MODEL; ++i) { E_[v][i] = nd(rng_); if (!tied_) W_head_[v][i] = nd(rng_); }

        std::array<std::array<cd, N_EXPERTS>, 1> base_modes{};
        std::array<std::array<cd, K_MODES>, N_EXPERTS> shared_modes{};
        for (int e = 0; e < N_EXPERTS; ++e) {
            double ang = e * (2.0 * M_PI / N_EXPERTS);
            cd s_crit(0.5, 14.0 + e * 2.3), a_shift(1.05 + 0.08 * e, 0.05 * std::sin(ang));
            std::array<cd, N_GRID> ring{};
            std::array<cd, N_GRID> circle{};
            const bool one_fft = lerch_table::direct_circle(0.96, 0.0, s_crit, a_shift, N_GRID, circle.data());
            for (int m = 0; m < N_GRID; ++m) {
                double phi = (2.0 * M_PI * m) / N_GRID;
                cd raw = one_fft ? circle[m] : lerch_native::lp_phi(std::polar(0.96, phi), s_crit, a_shift, 1e-10).value;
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
            { std::mt19937 rs(7001u + unsigned(l));   // its own generator: the draws of rng_ (and so the other weights) do not depend on the option
              const float wscale = std::sqrt(64.0f / float(D_MODEL));   // the spread of the weights follows 1 / sqrt(width): the values of the width 64 are the reference
              std::normal_distribution<float> nf(0.0f, 0.1f * wscale), no(0.0f, 0.02f * wscale);
              for (auto& w : b.ffn.W) w = nf(rs); for (auto& w : b.ffn.V) w = nf(rs); for (auto& w : b.ffn.W2) w = no(rs); }
            for (int e = 0; e < N_EXPERTS; ++e) {
                b.experts[e].tau = 12.0 + e * 3.1 + l * 0.7;
                b.experts[e].cached_jet = field_->sample_jet_f(b.experts[e].tau);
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
            b.last_xn1 = norm(x);
            Vec q = matvec(b.Wq, b.last_xn1), k = matvec(b.Wk, b.last_xn1), v = matvec(b.Wv, b.last_xn1);

            Vec ctx{};
            rotary::step_static<CTX_LEN, D_MODEL, N_HEADS>(q.data(), k.data(), v.data(), b.cache, pos_, ctx.data(), slot, valid);
            b.last_ctx = ctx;
            Vec ao = matvec(b.Wo, ctx);
            for (int i = 0; i < D_MODEL; ++i) x[i] += ao[i];
            b.last_x_mid = x;

            b.last_xn2 = norm(x);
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
            if (use_swiglu) {
                Vec xn3 = norm(x), f;
                b.ffn.forward(xn3.data(), f.data());
                for (int i = 0; i < D_MODEL; ++i) x[i] += f[i];
            }
        }
        ++pos_;
        if ((pos_ & 127) == 0) for (auto& b : layers_) for (auto& ex : b.experts) ex.cached_jet = field_->sample_jet_f(ex.tau);
        return norm(x);
    }

    // Full 4-layer backprop through Attention (Wo, Wv) + Top-2 Lerch-MoE + Token Embedding
    double train_step(uint32_t tok, uint32_t target, float lr, const std::vector<uint32_t>& neg_table, float shared_scale = 1.0f) {
        const float lr_sh = lr * shared_scale;   // the rows of the embedding and of the head, which the replicas share, use this rate
        Vec h = forward_step(tok);
        if (target >= VOCAB || neg_table.empty()) return 0.0;

        constexpr int N_NEG = 48;
        uint32_t cand[N_NEG + 1]; float logits[N_NEG + 1], probs[N_NEG + 1];
        cand[0] = target;
        for (int n = 1; n <= N_NEG; ++n) cand[n] = neg_table[rng_() % neg_table.size()];
        float max_l = -1e9f, sum_e = 0.0f;
        for (int n = 0; n <= N_NEG; ++n) {
            const float d = dot(W_head_[cand[n]].data(), h.data(), D_MODEL);
            logits[n] = d; max_l = std::max(max_l, d);
        }
        for (int n = 0; n <= N_NEG; ++n) { probs[n] = std::exp(logits[n] - max_l); sum_e += probs[n]; }
        for (int n = 0; n <= N_NEG; ++n) probs[n] /= sum_e;

        Vec g{};
        if (matryoshka) {
            // nested loss: the softmax over the candidates is repeated on the first m coordinates of h and of the head rows, weight mrl_weight each
            float prob0_full = 0.0f;
            for (int mi = 0; mi < 3; ++mi) {
                const int m = MRL_DIMS[mi];
                float lm[N_NEG + 1], pm[N_NEG + 1], mx = -1e9f, sm = 0.0f;
                for (int n = 0; n <= N_NEG; ++n) {
                    const float d = dot(W_head_[cand[n]].data(), h.data(), std::size_t(m));
                    lm[n] = d; mx = std::max(mx, d);
                }
                for (int n = 0; n <= N_NEG; ++n) { pm[n] = std::exp(lm[n] - mx); sm += pm[n]; }
                for (int n = 0; n <= N_NEG; ++n) pm[n] /= sm;
                if (m == D_MODEL) prob0_full = pm[0];
                for (int n = 0; n <= N_NEG; ++n) {
                    const float gr = (pm[n] - (n == 0 ? 1.0f : 0.0f)) * mrl_weight;
                    auto& wh = W_head_[cand[n]];
                    for (int i = 0; i < m; ++i) { g[i] += gr * wh[i]; wh[i] -= lr_sh * gr * h[i]; }
                }
            }
            probs[0] = prob0_full;
        } else
        for (int n = 0; n <= N_NEG; ++n) {
            uint32_t v = cand[n];
            float gr = probs[n] - (n == 0 ? 1.0f : 0.0f);
            auto& wh = W_head_[v];
            for (int i = 0; i < D_MODEL; ++i) { g[i] += gr * wh[i]; wh[i] -= lr_sh * gr * h[i]; }
        }

        // Backprop through all 4 deep blocks (stabilized by TwoSum LayerNorm!)
        float wg[2] = {0.65f, 0.35f};
        for (int l = N_LAYERS - 1; l >= 0; --l) {
            auto& b = layers_[l];
            if (use_swiglu) {
                Vec dxn3;
                b.ffn.backward(g.data(), dxn3.data());
                const float slr = swiglu_lr_scale * lr;
                for (size_t i = 0; i < b.ffn.W.size(); ++i) { b.ffn.W[i] -= slr * b.ffn.gW[i]; b.ffn.V[i] -= slr * b.ffn.gV[i]; b.ffn.gW[i] = 0.0f; b.ffn.gV[i] = 0.0f; }
                for (size_t i = 0; i < b.ffn.W2.size(); ++i) { b.ffn.W2[i] -= slr * b.ffn.gW2[i]; b.ffn.gW2[i] = 0.0f; }
                for (int i = 0; i < D_MODEL; ++i) g[i] += dxn3[i];
            }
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
        for (int i = 0; i < D_MODEL; ++i) E_[tok][i] -= (0.5f * lr_sh) * g[i];
        return -std::log(std::max(probs[0], 1e-12f));
    }

    // Every weight that a replica owns (all but the embedding and the head): f(pointer, count) for the arrays of floats, g(pointer) for the tau of an expert.
    // Used by the trainer to average the replicas.
    template <class F, class G>
    void for_each_param(F&& f, G&& g) {
        for (auto& b : layers_) {
            f(b.Wq[0].data(), std::size_t(D_MODEL) * D_MODEL); f(b.Wk[0].data(), std::size_t(D_MODEL) * D_MODEL);
            f(b.Wv[0].data(), std::size_t(D_MODEL) * D_MODEL); f(b.Wo[0].data(), std::size_t(D_MODEL) * D_MODEL);
            for (auto& ex : b.experts) { f(ex.gate.data(), std::size_t(D_MODEL)); f(ex.w_re.data(), std::size_t(D_MODEL)); f(ex.w_im.data(), std::size_t(D_MODEL)); g(&ex.tau); }
            if (use_swiglu) { f(b.ffn.W.data(), b.ffn.W.size()); f(b.ffn.V.data(), b.ffn.V.size()); f(b.ffn.W2.data(), b.ffn.W2.size()); }
        }
    }
    // after the weights changed: the jets of the experts follow their tau
    void refresh_jets() { for (auto& b : layers_) for (auto& ex : b.experts) ex.cached_jet = field_->sample_jet_f(ex.tau); }

    void reset_kv() {
        pos_ = 0;
        for (auto& b : layers_) b.cache.clear();
    }

    // The file of the weights. Version 3 (written by save_weights): a header "DAIT", the version, the width, the layers, the tokens and the flags (tied,
    // SwiGLU, RMSNorm, Matryoshka), then the embedding (and the head if it is not tied) and per layer the projections Wq Wk Wv Wo, per expert gate, w_re, w_im and
    // tau (double), and with SwiGLU the matrices W, V, W2: everything the training changes, so that it can go on after a load. The older files (the bundled
    // weights) have no header and hold only the embedding, the head, the projections and, per expert, gate and w_re: they are read when the model is the
    // one of 64 coordinates and 4 layers, not tied.
    static constexpr uint32_t FILE_VERSION = 3;

    bool load_weights(const std::string& path) {
        std::ifstream f(path, std::ios::binary); if (!f) return false;
        char magic[4] = {0, 0, 0, 0};
        f.read(magic, 4);
        if (std::string(magic, 4) == "DAIT") {
            uint32_t h[6];
            f.read(reinterpret_cast<char*>(h), sizeof h);
            if (!f || h[0] != FILE_VERSION || int(h[1]) != D_MODEL || int(h[2]) != N_LAYERS || int(h[3]) != VOCAB || bool(h[4] & 1u) != tied_) return false;
            use_swiglu = (h[4] & 2u) != 0; use_rms_norm = (h[4] & 4u) != 0; matryoshka = (h[4] & 8u) != 0;
            f.read(reinterpret_cast<char*>(E_), std::streamsize(VOCAB) * sizeof(Vec));
            if (!tied_) f.read(reinterpret_cast<char*>(W_head_), std::streamsize(VOCAB) * sizeof(Vec));
            for (auto& b : layers_) {
                f.read(reinterpret_cast<char*>(&b.Wq), sizeof(b.Wq)); f.read(reinterpret_cast<char*>(&b.Wk), sizeof(b.Wk));
                f.read(reinterpret_cast<char*>(&b.Wv), sizeof(b.Wv)); f.read(reinterpret_cast<char*>(&b.Wo), sizeof(b.Wo));
                for (auto& ex : b.experts) {
                    f.read(reinterpret_cast<char*>(&ex.gate), sizeof(Vec)); f.read(reinterpret_cast<char*>(&ex.w_re), sizeof(Vec));
                    f.read(reinterpret_cast<char*>(&ex.w_im), sizeof(Vec)); f.read(reinterpret_cast<char*>(&ex.tau), sizeof(double));
                }
                if (use_swiglu) {
                    f.read(reinterpret_cast<char*>(b.ffn.W.data()), std::streamsize(b.ffn.W.size() * sizeof(float)));
                    f.read(reinterpret_cast<char*>(b.ffn.V.data()), std::streamsize(b.ffn.V.size() * sizeof(float)));
                    f.read(reinterpret_cast<char*>(b.ffn.W2.data()), std::streamsize(b.ffn.W2.size() * sizeof(float)));
                }
            }
            if (!f) return false;
            refresh_jets();
            return true;
        }
        if (D_MODEL != 64 || N_LAYERS != 4 || tied_) return false;
        f.clear(); f.seekg(0);
        f.read(reinterpret_cast<char*>(E_), VOCAB * sizeof(Vec));
        f.read(reinterpret_cast<char*>(W_head_), VOCAB * sizeof(Vec));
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
        const bool ok = bool(f);
        if (ok) refresh_jets();
        return ok;
    }

    void save_weights(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        f.write("DAIT", 4);
        const uint32_t h[6] = {FILE_VERSION, uint32_t(D_MODEL), uint32_t(N_LAYERS), uint32_t(VOCAB),
                               (tied_ ? 1u : 0u) | (use_swiglu ? 2u : 0u) | (use_rms_norm ? 4u : 0u) | (matryoshka ? 8u : 0u), 0u};
        f.write(reinterpret_cast<const char*>(h), sizeof h);
        f.write(reinterpret_cast<const char*>(E_), std::streamsize(VOCAB) * sizeof(Vec));
        if (!tied_) f.write(reinterpret_cast<const char*>(W_head_), std::streamsize(VOCAB) * sizeof(Vec));
        for (const auto& b : layers_) {
            f.write(reinterpret_cast<const char*>(&b.Wq), sizeof(b.Wq)); f.write(reinterpret_cast<const char*>(&b.Wk), sizeof(b.Wk));
            f.write(reinterpret_cast<const char*>(&b.Wv), sizeof(b.Wv)); f.write(reinterpret_cast<const char*>(&b.Wo), sizeof(b.Wo));
            for (const auto& ex : b.experts) {
                f.write(reinterpret_cast<const char*>(&ex.gate), sizeof(Vec)); f.write(reinterpret_cast<const char*>(&ex.w_re), sizeof(Vec));
                f.write(reinterpret_cast<const char*>(&ex.w_im), sizeof(Vec)); f.write(reinterpret_cast<const char*>(&ex.tau), sizeof(double));
            }
            if (use_swiglu) {
                f.write(reinterpret_cast<const char*>(b.ffn.W.data()), std::streamsize(b.ffn.W.size() * sizeof(float)));
                f.write(reinterpret_cast<const char*>(b.ffn.V.data()), std::streamsize(b.ffn.V.size() * sizeof(float)));
                f.write(reinterpret_cast<const char*>(b.ffn.W2.data()), std::streamsize(b.ffn.W2.size() * sizeof(float)));
            }
        }
    }


    std::vector<Vec> E_own_, H_own_;       // the storage, empty in a replica
    Vec* E_ = nullptr;                     // the embedding and the head, shared by the replicas
    Vec* W_head_ = nullptr;
    std::shared_ptr<const CriticalLerchField> field_ = std::make_shared<const CriticalLerchField>();
    std::array<Block, N_LAYERS> layers_{};
    int pos_ = 0;
    bool use_rms_norm = false, use_swiglu = false, matryoshka = false;
    float swiglu_lr_scale = 0.01f * 64.0f / float(D_);   // the learning rate of the SwiGLU weights is this times the one of train_step (0.05 diverged with all three options on at width 64; the scale falls with the width)
    float mrl_weight = 1.0f;         // c_m of Eq.(1) of Kusupati et al. 2022, the same for every prefix size
    std::mt19937 rng_;
    bool tied_ = false;

    bool tied() const { return tied_; }
    // the trainable weights: the tables (one if tied), and per layer the projections, the experts (gate, w_re, w_im, tau) and, with use_swiglu, the SwiGLU
    std::size_t param_count() const {
        const std::size_t D = D_MODEL, V = VOCAB;
        std::size_t n = (tied_ ? 1 : 2) * V * D;
        n += std::size_t(N_LAYERS) * (4 * D * D + std::size_t(N_EXPERTS) * (3 * D + 1) + (use_swiglu ? 3 * D * std::size_t(SWIGLU_FF) : 0));
        return n;
    }
};

using DenseLerchTransformer = DenseLerchTransformerT<>;
}
#endif
