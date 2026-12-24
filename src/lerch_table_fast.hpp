//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Phi(z, s, a) on a circle |z| = r < 1 in one go. For z = r exp(i (theta_j + delta)), theta_j = 2 pi j / N, the defining series
//
//    Phi = sum_{k >= 0} (a + k)^(-s) r^k exp(i k delta) exp(i k theta_j)
//
// has the same coefficients for every j: they are computed once (one exp and one log per term, not per term and per point), added modulo N,
// and one FFT of length N gives the N values. At r = 0.99 this is 1400 terms and one FFT instead of 1024 evaluations of the series.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace lerch_table {

using cd = std::complex<double>;

// in-place FFT of a power of two length, with the sign +: x_j <- sum_m x_m exp(+2 pi i m j / n)
inline void fft_plus(std::vector<cd>& x)
{
   const std::size_t n = x.size();
   for (std::size_t i = 1, j = 0; i < n; ++i)
   {
      std::size_t bit = n >> 1;
      for (; j & bit; bit >>= 1)
         j ^= bit;
      j ^= bit;
      if (i < j)
         std::swap(x[i], x[j]);
   }
   for (std::size_t len = 2; len <= n; len <<= 1)
   {
      const double ang = 2.0 * 3.14159265358979323846 / static_cast<double>(len);
      const cd wl(std::cos(ang), std::sin(ang));
      for (std::size_t i = 0; i < n; i += len)
      {
         cd w(1.0, 0.0);
         for (std::size_t k = 0; k < len / 2; ++k)
         {
            const cd u = x[i + k], v = x[i + k + len / 2] * w;
            x[i + k] = u + v;
            x[i + k + len / 2] = u - v;
            w *= wl;
         }
      }
   }
}

// out[j] = Phi(r exp(i (2 pi j / n + delta)), s, a) for j < n, by the series; false if it does not converge within max_terms or if the terms
// cancel too much (the sum of the moduli of the terms above 1e4 times the largest value), where the caller must evaluate point by point.
inline bool direct_circle(double r, double delta, cd s, cd a, std::size_t n, cd* out, int* terms = nullptr, int max_terms = 40000)
{
   std::vector<cd> d(n, cd(0.0, 0.0));
   const cd rot = std::polar(r, delta);
   cd w(1.0, 0.0);
   double abs_sum = 0.0;
   int streak = 0, k = 0;
   bool done = false;
   const double abs_s = std::abs(s);
   for (; k < max_terms; ++k)
   {
      const cd c = std::exp(-s * std::log(a + static_cast<double>(k)));
      const cd t = c * w;
      d[static_cast<std::size_t>(k) % n] += t;
      const double m = std::abs(t);
      abs_sum += m;
      if (k > static_cast<int>(abs_s) + 5 && m <= 1e-12 * abs_sum)
      {
         if (++streak >= 8)
         {
            done = true;
            break;
         }
      }
      else
      {
         streak = 0;
      }
      w *= rot;
   }
   if (!done)
      return false;
   fft_plus(d);
   double biggest = 0.0;
   for (std::size_t j = 0; j < n; ++j)
   {
      out[j] = d[j];
      biggest = std::max(biggest, std::abs(d[j]));
   }
   if (terms)
      *terms = k + 1;
   return biggest > 0.0 && abs_sum <= 1e4 * biggest;
}

// zeta(1/2 + i t) by the Euler-Maclaurin formula (the one of Boost.Math's hurwitz_zeta for a = 1), with std only:
//
//    zeta(s) = sum_{n < N} n^(-s) + N^(1-s) / (s - 1) + N^(-s) / 2 + sum_{j = 1..12} B_2j / (2j)! s (s+1) ... (s + 2j - 2) N^(-s - 2j + 1),
//
// with N about abs(t) / 2 + 12, where the Bernoulli series converges to 1e-12 or better (checked against Arb for 0 <= t <= 1000). The cancellation index on
// the critical line is small, unlike the eta function (1 - 2^(1-s)) zeta(s) = Phi(-1, s, 1), which the engine refuses at about one point in five here.
inline cd zeta_half_line(double t)
{
   static const double b2j_over_fact[12] = {
      1.0 / 12.0,                      // B2 / 2!
      -1.0 / 720.0,                    // B4 / 4!
      1.0 / 30240.0,                   // B6 / 6!
      -1.0 / 1209600.0,                // B8 / 8!
      1.0 / 47900160.0,                // B10 / 10!
      -691.0 / 1307674368000.0,        // B12 / 12!
      1.0 / 74724249600.0,             // B14 / 14!
      -3617.0 / 10670622842880000.0,   // B16 / 16!
      43867.0 / 5109094217170944000.0, // B18 / 18!
      -174611.0 / 802857662698291200000.0, // B20 / 20!
      77683.0 / 14101100039391805440000.0, // B22 / 22!
      -236364091.0 / 1693824136731743669452800000.0}; // B24 / 24!
   const cd s(0.5, t);
   const int n = static_cast<int>(std::abs(t) / 2.0) + 12;
   cd sum(0.0, 0.0);
   for (int k = 1; k < n; ++k)
      sum += std::exp(-s * std::log(static_cast<double>(k)));
   const double ln_n = std::log(static_cast<double>(n));
   const cd n_ms = std::exp(-s * ln_n);
   sum += n_ms * static_cast<double>(n) / (s - 1.0) + 0.5 * n_ms;
   cd poch = s;                       // s (s + 1) ... (s + 2j - 2)
   cd n_pow = n_ms / static_cast<double>(n);   // N^(-s - 1)
   const double inv_n2 = 1.0 / (static_cast<double>(n) * static_cast<double>(n));
   for (int j = 1; j <= 12; ++j)
   {
      sum += b2j_over_fact[j - 1] * poch * n_pow;
      poch *= (s + (2.0 * j - 1.0)) * (s + 2.0 * j);
      n_pow *= inv_n2;
   }
   return sum;
}

// The band-limited tables (the cutoff of the synth is the order of truncation of the series). The table x_j = Phi(r exp(i theta_j)) is a trigonometric
// polynomial, x = sum_k h_k exp(i k theta): its harmonics are the terms of the Lerch series, so that the partial sum Phi_K is the table with the harmonics
// above K removed. For each level l, with K_l = floor(512 2^(-l/2)) harmonics, two tables are made from the spectrum of x, one for each end of the window:
//   Fejer  w_k = 1 - k / (K + 1)   (the mean of the partial sums: positive kernel, no ringing),
//   sharp  w_k = 1                 (the partial sum itself: Dirichlet kernel, Gibbs overshoot near the edge).
// The window is linear in q, so that the table for any q in [0, 1] is (1 - q) fejer + q sharp: the synth blends them in real time. A third window,
//   emphasis  w_k = (k / K)^6      (weight near the edge only),
// added to the sharp table with a gain beyond q = 1, gives a peak at the cutoff: sharp + (q - 1) 4 emphasis.
constexpr int LEVELS = 19;

inline int level_k(int l)
{
   const int k = static_cast<int>(std::floor(512.0 * std::pow(2.0, -0.5 * static_cast<double>(l)) + 1e-9));
   return k < 1 ? 1 : k;
}

// out_fejer, out_sharp and out_emph have LEVELS * n floats (level l at l * n); n is a power of two (1024) and K_l <= n / 2.
inline void band_limited_levels(const double* x, std::size_t n, float* out_fejer, float* out_sharp, float* out_emph)
{
   std::vector<cd> big_x(n), y(n);
   for (std::size_t j = 0; j < n; ++j)
      big_x[j] = cd(x[j], 0.0);
   fft_plus(big_x);
   for (int l = 0; l < LEVELS; ++l)
   {
      const std::size_t kk = static_cast<std::size_t>(level_k(l));
      for (int variant = 0; variant < 3; ++variant)
      {
         std::fill(y.begin(), y.end(), cd(0.0, 0.0));
         y[0] = std::conj(big_x[0]);
         for (std::size_t k = 1; k <= kk; ++k)
         {
            const double xk = static_cast<double>(k) / static_cast<double>(kk);
            const double w = variant == 0 ? 1.0 - static_cast<double>(k) / (static_cast<double>(kk) + 1.0) : (variant == 1 ? 1.0 : std::pow(xk, 6.0));
            y[k] = std::conj(big_x[k]) * w;
            y[n - k] = std::conj(big_x[n - k]) * w;
         }
         fft_plus(y);
         float* out = (variant == 0 ? out_fejer : (variant == 1 ? out_sharp : out_emph)) + static_cast<std::size_t>(l) * n;
         for (std::size_t j = 0; j < n; ++j)
            out[j] = static_cast<float>(y[j].real() / static_cast<double>(n));
      }
   }
}

} // namespace lerch_table
