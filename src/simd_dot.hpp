// Copyright Salvatore Pennacchio 2026.
// Dot product with eight independent accumulators and a parallel loop on std::thread, standard library only.
// The dot product of a float loop `d += a[i] * b[i]` is a chain of dependent additions, which a compiler may not reorder without -ffast-math: it runs one
// product per cycle of latency. With eight independent sums (one per lane of a 256 bit register) the same loop compiles to vector multiply and add
// (SSE2 by default, AVX2 with -mavx2 -mfma, AVX-512 with -mavx512f) without a flag that relaxes the arithmetic. The sums are added in another order, so a
// result differs from the sequential one by a few units of the last digit of a float, not more.
#ifndef DENSE_AI_SIMD_DOT_HPP
#define DENSE_AI_SIMD_DOT_HPP

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace dense_ai {

inline float dot(const float* a, const float* b, std::size_t n)
{
   float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
   std::size_t i = 0;
   for (; i + 8 <= n; i += 8)
      for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
   float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
   for (; i < n; ++i) s += a[i] * b[i];
   return s;
}

// Calls f(begin, end) on contiguous chunks of [0, n) in `threads` threads (0: the number of hardware threads). In a build without threads
// (Emscripten without pthreads) or for a small n it runs in the calling thread.
template <class F>
inline void parallel_for(std::size_t n, int threads, F f)
{
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
   f(std::size_t(0), n);
#else
   unsigned hw = std::thread::hardware_concurrency();
   std::size_t t = threads > 0 ? std::size_t(threads) : std::size_t(hw ? hw : 1);
   if (t > n) t = n;
   if (t <= 1) { f(std::size_t(0), n); return; }
   std::vector<std::thread> pool;
   const std::size_t chunk = (n + t - 1) / t;
   for (std::size_t k = 1; k < t; ++k) {
      const std::size_t b = k * chunk, e = std::min(n, b + chunk);
      if (b < e) pool.emplace_back([=, &f] { f(b, e); });
   }
   f(std::size_t(0), std::min(n, chunk));
   for (auto& th : pool) th.join();
#endif
}

} // namespace dense_ai
#endif
