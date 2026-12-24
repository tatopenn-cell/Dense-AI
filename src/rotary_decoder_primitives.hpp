// Copyright Salvatore Pennacchio 2026.
// The primitives of the rotary decoder of Dense-Armor (dense_armor/core/deep/neural/transformer/rotary_decoder.py), standard library only:
//   rms_norm            RMSNorm, Zhang and Sennrich 2019, Eq.(4) page 3, with eps inside the root (as RMSNorm of Dense-Armor)
//   rotary_cs           the cosines and sines of the rotation of position pos, Su et al. 2021, Eq.(15) page 5: theta_i = 10000^(-2 i / d_k)
//   apply_rotary_heads  the rotation of every adjacent pair of every head, Eq.(34) page 7
//   StaticKVCache       the key/value cache of fixed shape (L, D), zeros
//   step_static         one causal step against the cache: the key and the value of position pos go in row pos, the query attends to the rows
//                       0..pos (the later rows are masked), scores q.k / sqrt(d_k); the same as MultiHeadSelfAttention.step_static.
//                       With row and valid given, the cache is a ring: the token at pos is written in row and the query attends to the first valid rows
//                       (the rotation of the keys is the one of their own position, so the scores depend on the distances only)
#ifndef DENSE_AI_ROTARY_DECODER_PRIMITIVES_HPP
#define DENSE_AI_ROTARY_DECODER_PRIMITIVES_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include "simd_dot.hpp"

namespace dense_ai {
namespace rotary {

constexpr double kPi = 3.14159265358979323846;

template <std::size_t D>
inline void rms_norm(const float* x, const float* gain, float eps, float* y)
{
   double ss = 0.0;
   for (std::size_t i = 0; i < D; ++i) ss += double(x[i]) * double(x[i]);
   const double r = std::sqrt(ss / double(D) + double(eps));
   for (std::size_t i = 0; i < D; ++i) y[i] = float(double(x[i]) / r * (gain ? double(gain[i]) : 1.0));
}

inline void rotary_cs(int pos, int d_k, float* cos_out, float* sin_out, double base = 10000.0)
{
   for (int i = 0; i < d_k / 2; ++i) {
      const double theta = std::pow(base, -2.0 * double(i) / double(d_k));
      const double a = double(pos) * theta;
      cos_out[i] = float(std::cos(a));
      sin_out[i] = float(std::sin(a));
   }
}

inline void apply_rotary_heads(float* x, int n_heads, int d_k, const float* cos_in, const float* sin_in)
{
   for (int h = 0; h < n_heads; ++h) {
      float* xh = x + h * d_k;
      for (int i = 0; i < d_k / 2; ++i) {
         const float a = xh[2 * i], b = xh[2 * i + 1];
         xh[2 * i] = a * cos_in[i] - b * sin_in[i];
         xh[2 * i + 1] = a * sin_in[i] + b * cos_in[i];
      }
   }
}

template <std::size_t L, std::size_t D>
struct StaticKVCache {
   std::array<std::array<float, D>, L> k{}, v{};
   void clear() { for (auto& r : k) r.fill(0.0f); for (auto& r : v) r.fill(0.0f); }
};

// q, k_new, v_new: the projections of the token at position pos, each of width D = n_heads d_k (q and k_new are rotated here);
// ctx: the merged heads before the output projection; probs (optional, H x L): the attention weights of every head over the first `valid` rows. Returns false, and writes nothing, if pos is outside the cache (row = -1, valid = -1),
// or if row or valid are outside it.
template <std::size_t L, std::size_t D, int H>
inline bool step_static(float* q, float* k_new, const float* v_new, StaticKVCache<L, D>& cache, int pos, float* ctx, int row = -1, int valid = -1, float* probs = nullptr)
{
   static_assert(D % H == 0 && (D / H) % 2 == 0, "the head width must be even");
   constexpr int dk = int(D) / H;
   if (row < 0 && valid < 0) { if (pos < 0 || std::size_t(pos) >= L) return false; row = pos; valid = pos + 1; }
   if (pos < 0 || row < 0 || valid < 1 || std::size_t(row) >= L || std::size_t(valid) > L) return false;
   float c[dk / 2], s[dk / 2];
   rotary_cs(pos, dk, c, s);
   apply_rotary_heads(q, H, dk, c, s);
   apply_rotary_heads(k_new, H, dk, c, s);
   for (std::size_t i = 0; i < D; ++i) { cache.k[std::size_t(row)][i] = k_new[i]; cache.v[std::size_t(row)][i] = v_new[i]; }
   const float scale = 1.0f / std::sqrt(float(dk));
   for (int h = 0; h < H; ++h) {
      float sc[L];
      float mx = -3.0e38f;
      for (int t = 0; t < valid; ++t) {
         sc[t] = dot(q + h * dk, cache.k[std::size_t(t)].data() + h * dk, std::size_t(dk)) * scale;
         mx = std::max(mx, sc[t]);
      }
      float sum = 0.0f;
      for (int t = 0; t < valid; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
      for (int i = 0; i < dk; ++i) ctx[h * dk + i] = 0.0f;
      for (int t = 0; t < valid; ++t) {
         const float w = sc[t] / sum;
         if (probs) probs[std::size_t(h) * L + std::size_t(t)] = w;
         for (int i = 0; i < dk; ++i) ctx[h * dk + i] += w * cache.v[std::size_t(t)][std::size_t(h * dk + i)];
      }
   }
   return true;
}

} // namespace rotary
} // namespace dense_ai
#endif
