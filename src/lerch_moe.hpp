// Copyright Salvatore Pennacchio 2026.
// Distributed under the Boost Software License, Version 1.0.

#ifndef DENSE_AI_LERCH_MOE_HPP
#define DENSE_AI_LERCH_MOE_HPP

#include "lerch_phi_native.hpp"
#include "dense_ai_portable.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace dense_ai {

using cd = std::complex<double>;

class LerchMoE {
public:
    static constexpr int N_EXPERTS = 8;
    static constexpr int K_MODES   = 12;
    static constexpr int N_GRID    = 64;
    static constexpr int VOCAB     = 33; // ' ' (0), a-z (1..26), punctuation (27..32)

    struct Expert {
        std::array<cd, K_MODES> mb_modes{};
        double w_freq = 1.0, theta = 0.0;
        cd gate{1.0, 0.0};
        std::array<std::array<double, 12>, VOCAB> W{};
    };

    LerchMoE() {
        for (int e = 0; e < N_EXPERTS; ++e) {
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
            experts_[e].w_freq = 1.2 + 0.55 * (e % 4);
            experts_[e].theta  = ang;
            experts_[e].gate   = std::polar(1.0, ang);
        } 
    }

    static inline int char_to_id(unsigned char c) {
        if (c >= 'A' && c <= 'Z') c = c - 'A' + 'a';
        if (c >= 'a' && c <= 'z') return 1 + (c - 'a');
        if (c == '.') return 27; if (c == ',') return 28; if (c == '!') return 29;
        if (c == '?') return 30; if (c == '\'') return 31; if (c == '-') return 32;
        return 0;
    }

    static inline char id_to_char(int id) {
        if (id >= 1 && id <= 26) return static_cast<char>('a' + id - 1);
        const char* punc = " .,!?'- ";
        if (id == 0) return ' ';
        if (id >= 27 && id <= 32) return punc[id - 26];
        return ' ';
    }

    static inline cd eval_mb(const std::array<cd, K_MODES>& modes, double phi) {
        cd u(std::cos(phi), std::sin(phi));
        cd acc = modes[K_MODES - 1];
        for (int k = K_MODES - 2; k >= 0; --k) acc = acc * u + modes[k];
        return acc;
    }

    std::array<double, VOCAB> step_probs(int tok_in, int tok_target, bool learn, double lr, double& loss_out) {
        double sym_ang = tok_in * (2.0 * M_PI / VOCAB);
        cd sym_vec(std::cos(sym_ang), std::sin(sym_ang));
        z_fast_ = 0.62 * z_fast_ * std::polar(1.0, 0.37 * tok_in) + 0.38 * sym_vec;
        z_slow_ = 0.88 * z_slow_ * std::polar(1.0, 0.17 * tok_in) + 0.12 * sym_vec;

        int b0 = 0, b1 = 1;
        double s0 = -1e9, s1 = -1e9;
        for (int e = 0; e < N_EXPERTS; ++e) {
            double sc = z_fast_.real()*experts_[e].gate.real() + z_fast_.imag()*experts_[e].gate.imag();
            if (sc > s0) { s1 = s0; b1 = b0; s0 = sc; b0 = e; }
            else if (sc > s1) { s1 = sc; b1 = e; }
        }

        std::array<double, VOCAB> logits{}, probs{};
        int top[2] = {b0, b1};
        double wg[2] = {0.65, 0.35};
        std::array<std::array<double, 12>, 2> feats{};

        for (int k = 0; k < 2; ++k) {
            Expert& ex = experts_[top[k]];
            cd pa = eval_mb(ex.mb_modes, ex.w_freq * std::atan2(z_fast_.imag(), z_fast_.real()) + ex.theta);
            cd pb = eval_mb(ex.mb_modes, ex.w_freq * std::atan2(z_slow_.imag(), z_slow_.real()) - ex.theta);
            double a_p1 = prev1_ * (2.0 * M_PI / VOCAB), a_p2 = prev2_ * (2.0 * M_PI / VOCAB);
            feats[k] = {pa.real(), pa.imag(), pb.real(), pb.imag(),
                        pa.real()*pb.real() + pa.imag()*pb.imag(),
                        pa.real()*pb.imag() - pa.imag()*pb.real(),
                        std::cos(a_p1), std::sin(a_p1), std::cos(a_p2), std::sin(a_p2),
                        sym_vec.real(), 1.0};
            for (int v = 0; v < VOCAB; ++v) {
                double dot = 0.0;
                for (int i = 0; i < 12; ++i) dot += ex.W[v][i] * feats[k][i];
                logits[v] += wg[k] * dot;
            }
        }

        double max_l = *std::max_element(logits.begin(), logits.end()), sum_e = 0.0;
        for (int v = 0; v < VOCAB; ++v) { probs[v] = std::exp(logits[v] - max_l); sum_e += probs[v]; }
        for (int v = 0; v < VOCAB; ++v) probs[v] /= sum_e;

        if (learn && tok_target >= 0) {
            loss_out = -std::log(std::max(probs[tok_target], 1e-12));
            for (int k = 0; k < 2; ++k) {
                Expert& ex = experts_[top[k]];
                double fnorm = 1.0;
                for (int i = 0; i < 12; ++i) fnorm += feats[k][i] * feats[k][i];
                double step = (lr * wg[k]) / fnorm;
                for (int v = 0; v < VOCAB; ++v) {
                    double grad = probs[v] - (v == tok_target ? 1.0 : 0.0);
                    for (int i = 0; i < 12; ++i)
                        ex.W[v][i] = 0.99995 * ex.W[v][i] - step * grad * feats[k][i];
                }
                ex.gate += (0.02 * step) * z_fast_;
                ex.gate /= std::max(1.0, std::abs(ex.gate));
            }
        }
        prev2_ = prev1_; prev1_ = tok_in;
        return probs;
    }

    void reset_state() { z_fast_ = cd(0,0); z_slow_ = cd(0,0); prev1_ = 0; prev2_ = 0; }
    std::size_t bytes() const { return sizeof(*this); }

private:
    std::array<Expert, N_EXPERTS> experts_{};
    cd z_fast_{0.0, 0.0}, z_slow_{0.0, 0.0};
    int prev1_ = 0, prev2_ = 0;
};

} // namespace dense_ai
#endif
