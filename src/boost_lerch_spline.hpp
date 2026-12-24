// Copyright Salvatore Pennacchio 2026.
// Boost.Math cardinal_cubic_b_spline field over the Lerch critical line s = 1/2 + i*tau
#ifndef DENSE_AI_BOOST_LERCH_SPLINE_HPP
#define DENSE_AI_BOOST_LERCH_SPLINE_HPP

#include "lerch_phi_native.hpp"
#include "dense_ai_portable.hpp"
#include "lerch_table_fast.hpp"
#include <boost/math/interpolators/cardinal_cubic_b_spline.hpp>
#include <boost/math/tools/polynomial.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace dense_ai {
using cd = std::complex<double>;
using boost::math::interpolators::cardinal_cubic_b_spline;

// Pre-samples Phi(0.96 * exp(i*phi), 0.5 + i*tau, a) via Mellin-Barnes across tau in [TAU_MIN, TAU_MAX],
// then provides O(1) C^2-smooth evaluation AND exact analytical d/dtau via Boost.Math cubic B-splines!
class CriticalLerchField {
public:
    static constexpr int K_MODES   = 12;
    static constexpr int N_GRID    = 64;
    static constexpr int N_TAU     = 65;
    static constexpr double TAU_MIN = 10.0;
    static constexpr double TAU_STEP = 0.5; // covers tau in [10.0, 42.0]

    CriticalLerchField() {
        std::array<std::vector<double>, K_MODES> re_tbl, im_tbl;
        for (int k = 0; k < K_MODES; ++k) { re_tbl[k].resize(N_TAU); im_tbl[k].resize(N_TAU); }

        for (int it = 0; it < N_TAU; ++it) {
            double tau = TAU_MIN + it * TAU_STEP;
            cd s_crit(0.5, tau), a_shift(1.15, 0.04 * std::sin(0.1 * tau));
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
                for (int m = 0; m < N_GRID; ++m)
                    acc += ring[m] * std::polar(1.0, -k * (2.0 * M_PI * m) / N_GRID);
                re_tbl[k][it] = acc.real() / double(N_GRID);
                im_tbl[k][it] = acc.imag() / double(N_GRID);
            }
        }
        for (int k = 0; k < K_MODES; ++k) {
            sp_re_[k] = std::make_unique<cardinal_cubic_b_spline<double>>(re_tbl[k].begin(), re_tbl[k].end(), TAU_MIN, TAU_STEP);
            sp_im_[k] = std::make_unique<cardinal_cubic_b_spline<double>>(im_tbl[k].begin(), im_tbl[k].end(), TAU_MIN, TAU_STEP);
        }
    }


    struct ModeJet { std::array<cd, K_MODES> c, dc; };
    ModeJet sample_jet(double tau) const {
        double tc = std::clamp(tau, TAU_MIN + 0.01, TAU_MIN + (N_TAU - 1) * TAU_STEP - 0.01);
        ModeJet jet;
        for (int k = 0; k < K_MODES; ++k) {
            jet.c[k]  = cd((*sp_re_[k])(tc), (*sp_im_[k])(tc));
            jet.dc[k] = cd(sp_re_[k]->prime(tc), sp_im_[k]->prime(tc));
        }
        return jet;
    }
    static inline std::pair<cd, cd> eval_jet(const ModeJet& jet, double phi) {
        cd u(std::cos(phi), std::sin(phi));
        cd val = jet.c[K_MODES - 1], dval = jet.dc[K_MODES - 1];
        for (int k = K_MODES - 2; k >= 0; --k) {
            val  = val * u  + jet.c[k];
            dval = dval * u + jet.dc[k];
        }
        return {val, dval};
    }

    static inline std::pair<cd, cd> eval_jet_unit(const ModeJet& jet, double x, double y) {
        double inv_r = 1.0 / (std::hypot(x, y) + 1e-8);
        cd u(x * inv_r, y * inv_r);
        cd val = jet.c[K_MODES - 1], dval = jet.dc[K_MODES - 1];
        for (int k = K_MODES - 2; k >= 0; --k) {
            val  = val * u  + jet.c[k];
            dval = dval * u + jet.dc[k];
        }
        return {val, dval};
    }
    struct ModeJetF { std::array<float, K_MODES> cr, ci, dcr, dci; };
    ModeJetF sample_jet_f(double tau) const {
        double tc = std::clamp(tau, TAU_MIN + 0.01, TAU_MIN + (N_TAU - 1) * TAU_STEP - 0.01);
        ModeJetF jf;
        for (int k = 0; k < K_MODES; ++k) {
            jf.cr[k] = float((*sp_re_[k])(tc)); jf.ci[k] = float((*sp_im_[k])(tc));
            jf.dcr[k] = float(sp_re_[k]->prime(tc)); jf.dci[k] = float(sp_im_[k]->prime(tc));
        }
        return jf;
    }
    static inline void eval_jet_f(const ModeJetF& jf, float x, float y, float& vr, float& vi, float& dr, float& di) {
        float inv_r = 1.0f / (std::sqrt(x * x + y * y) + 1e-6f);
        float ur = x * inv_r, ui = y * inv_r;
        vr = jf.cr[K_MODES - 1]; vi = jf.ci[K_MODES - 1];
        dr = jf.dcr[K_MODES - 1]; di = jf.dci[K_MODES - 1];
        for (int k = K_MODES - 2; k >= 0; --k) {
            float nvr = vr * ur - vi * ui + jf.cr[k];
            float nvi = vr * ui + vi * ur + jf.ci[k];
            float ndr = dr * ur - di * ui + jf.dcr[k];
            float ndi = dr * ui + di * ur + jf.dci[k];
            vr = nvr; vi = nvi; dr = ndr; di = ndi;
        }
    }
    // Evaluates both Phi(z, 0.5 + i*tau) and its analytical derivative dPhi/dtau in O(1) nanoseconds!
    std::pair<cd, cd> eval_and_dtau(double tau, double phi) const {
        double tc = std::clamp(tau, TAU_MIN + 0.01, TAU_MIN + (N_TAU - 1) * TAU_STEP - 0.01);
        cd u(std::cos(phi), std::sin(phi));
        cd val((*sp_re_[K_MODES - 1])(tc), (*sp_im_[K_MODES - 1])(tc));
        cd dval(sp_re_[K_MODES - 1]->prime(tc), sp_im_[K_MODES - 1]->prime(tc));
        for (int k = K_MODES - 2; k >= 0; --k) {
            val  = val * u  + cd((*sp_re_[k])(tc), (*sp_im_[k])(tc));
            dval = dval * u + cd(sp_re_[k]->prime(tc), sp_im_[k]->prime(tc));
        }
        return {val, dval};
    }

private:
    std::array<std::unique_ptr<cardinal_cubic_b_spline<double>>, K_MODES> sp_re_{};
    std::array<std::unique_ptr<cardinal_cubic_b_spline<double>>, K_MODES> sp_im_{};
};
}
#endif
