#ifndef DENSE_AI_LERCH_MOE_200K_HPP
#define DENSE_AI_LERCH_MOE_200K_HPP

#include "lerch_phi_native.hpp"
#include "dense_ai_portable.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <random>
#include <vector>

namespace dense_ai {
using cd = std::complex<double>;

class LerchMoE200k {
public:
    static constexpr int N_EXPERTS = 8;
    static constexpr int K_MODES   = 12;
    static constexpr int N_GRID    = 64;
    static constexpr int VOCAB     = 200020;

    struct Expert {
        std::array<cd, K_MODES> mb_modes{};
        double w_freq = 1.0, theta = 0.0;
        cd gate{1.0, 0.0};
        std::vector<std::array<float, 16>> W;
    };

    LerchMoE200k() : rng_(1337) {
        for (int e = 0; e < N_EXPERTS; ++e) {
            experts_[e].W.resize(VOCAB, {0.0f});
            double ang = e * (2.0 * M_PI / N_EXPERTS);
            cd s_crit(0.5, 14.0 + e * 2.3);
            cd a_shift(1.05 + 0.08 * e, 0.05 * std::sin(ang));
            std::array<cd, N_GRID> ring{};
            for (int m = 0; m < N_GRID; ++m) {
                double phi = (2.0 * M_PI * m) / N_GRID;
                cd raw = lerch_native::lp_phi(std::polar(0.96, phi), s_crit, a_shift, 1e-10).value;
                ring[m] = raw / std::sqrt(1.0 + std::norm(raw));
            }
            for (int k = 0; k < K_MODES; ++k) {
                cd acc(0.0, 0.0);
                for (int m = 0; m < N_GRID; ++m)
                    acc += ring[m] * std::polar(1.0, -k * (2.0 * M_PI * m) / N_GRID);
                experts_[e].mb_modes[k] = acc / double(N_GRID);
            }
            experts_[e].w_freq = 1.15 + 0.45 * (e % 4);
            experts_[e].theta  = ang;
            experts_[e].gate   = std::polar(1.0, ang);
        }
    }

    static inline cd eval_mb(const std::array<cd, K_MODES>& modes, double phi) {
        cd u(std::cos(phi), std::sin(phi));
        cd acc = modes[K_MODES - 1];
        for (int k = K_MODES - 2; k >= 0; --k) acc = acc * u + modes[k];
        return acc;
    }

    // Collision-free golden-ratio phase embedding on unit boundary for all 200,020 tokens
    static inline cd token_phase(uint32_t tok, double scale = 2.399963229728653) {
        double a = double(tok) * scale;
        return cd(std::cos(a), std::sin(a));
    }

    void extract_features(uint32_t tok, int& b0, int& b1, std::array<std::array<float, 16>, 2>& feats, cd& zf_next, cd& zs_next) const {
        cd v0 = token_phase(tok, 2.399963229728653);
        cd v1 = token_phase(prev1_, 1.618033988749895);
        cd v2 = token_phase(prev2_, 0.7548776662466927);
        zf_next = 0.55 * z_fast_ * token_phase(tok, 0.411516846) + 0.45 * v0;
        zs_next = 0.85 * z_slow_ * token_phase(tok, 0.173205080) + 0.15 * v0;

        b0 = 0; b1 = 1; double s0 = -1e9, s1 = -1e9;
        for (int e = 0; e < N_EXPERTS; ++e) {
            double sc = zf_next.real()*experts_[e].gate.real() + zf_next.imag()*experts_[e].gate.imag();
            if (sc > s0) { s1 = s0; b1 = b0; s0 = sc; b0 = e; }
            else if (sc > s1) { s1 = sc; b1 = e; }
        }
        int top[2] = {b0, b1};
        double af = std::atan2(zf_next.imag(), zf_next.real());
        double as = std::atan2(zs_next.imag(), zs_next.real());
        for (int k = 0; k < 2; ++k) {
            const Expert& ex = experts_[top[k]];
            cd pa = eval_mb(ex.mb_modes, ex.w_freq * af + ex.theta);
            cd pb = eval_mb(ex.mb_modes, ex.w_freq * as - ex.theta);
            cd pc = eval_mb(ex.mb_modes, double(tok) * 2.39996323 + ex.theta);
            feats[k] = {
                float(pa.real()), float(pa.imag()), float(pb.real()), float(pb.imag()),
                float(pc.real()), float(pc.imag()),
                float(pa.real()*pb.real() + pa.imag()*pb.imag()),
                float(pa.real()*pc.real() + pa.imag()*pc.imag()),
                float(v0.real()), float(v0.imag()), float(v1.real()), float(v1.imag()),
                float(v2.real()), float(v2.imag()),
                float(std::real(v0 * std::conj(v1))), 1.0f
            };
        }
    }

    double step_online(uint32_t tok, uint32_t target, bool learn, double lr, const std::vector<uint32_t>& neg_table) {
        int b0, b1; std::array<std::array<float, 16>, 2> feats{}; cd zfn, zsn;
        extract_features(tok, b0, b1, feats, zfn, zsn);
        double loss = 0.0;

        if (learn && target < VOCAB && !neg_table.empty()) {
            constexpr int N_NEG = 48;
            uint32_t cand[N_NEG + 1];
            double logits[N_NEG + 1], probs[N_NEG + 1];
            cand[0] = target;
            for (int n = 1; n <= N_NEG; ++n) cand[n] = neg_table[rng_() % neg_table.size()];

            int top[2] = {b0, b1}; double wg[2] = {0.65, 0.35};
            double max_l = -1e9, sum_e = 0.0;
            for (int n = 0; n <= N_NEG; ++n) {
                uint32_t v = cand[n];
                double dot = 0.0;
                for (int k = 0; k < 2; ++k) {
                    const auto& wv = experts_[top[k]].W[v];
                    double d = 0.0;
                    for (int i = 0; i < 16; ++i) d += wv[i] * feats[k][i];
                    dot += wg[k] * d;
                }
                logits[n] = dot; max_l = std::max(max_l, dot);
            }
            for (int n = 0; n <= N_NEG; ++n) { probs[n] = std::exp(logits[n] - max_l); sum_e += probs[n]; }
            for (int n = 0; n <= N_NEG; ++n) probs[n] /= sum_e;
            loss = -std::log(std::max(probs[0], 1e-12));

            for (int k = 0; k < 2; ++k) {
                Expert& ex = experts_[top[k]];
                float step = float((lr * wg[k]) / 8.0);
                for (int n = 0; n <= N_NEG; ++n) {
                    uint32_t v = cand[n];
                    float grad = float(probs[n] - (n == 0 ? 1.0 : 0.0));
                    for (int i = 0; i < 16; ++i)
                        ex.W[v][i] = 0.999995f * ex.W[v][i] - step * grad * feats[k][i];
                }
                ex.gate += (0.015 * step) * zfn;
                ex.gate /= std::max(1.0, std::abs(ex.gate));
            }
        }
        z_fast_ = zfn; z_slow_ = zsn; prev2_ = prev1_; prev1_ = tok;
        return loss;
    }

    bool load_weights(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        for (int e = 0; e < N_EXPERTS; ++e) {
            f.read(reinterpret_cast<char*>(&experts_[e].gate), sizeof(cd));
            f.read(reinterpret_cast<char*>(experts_[e].W.data()), VOCAB * sizeof(std::array<float, 16>));
        }
        return bool(f);
    }
    void save_weights(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        for (int e = 0; e < N_EXPERTS; ++e) {
            f.write(reinterpret_cast<const char*>(&experts_[e].gate), sizeof(cd));
            f.write(reinterpret_cast<const char*>(experts_[e].W.data()), VOCAB * sizeof(std::array<float, 16>));
        }
    }
    void reset_state() { z_fast_ = cd(0,0); z_slow_ = cd(0,0); prev1_ = 0; prev2_ = 0; }
    std::array<Expert, N_EXPERTS> experts_{};
    cd z_fast_{0,0}, z_slow_{0,0};
    uint32_t prev1_ = 0, prev2_ = 0;
    std::mt19937 rng_;
};
}
#endif
