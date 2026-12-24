// Checks src/simd_dot.hpp: the dot product with eight accumulators against a sum in double, and that parallel_for covers every index exactly once.
#include "../src/simd_dot.hpp"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <vector>

int main()
{
   int failures = 0;
   double worst = 0.0;
   for (std::size_t n : {1u, 7u, 8u, 9u, 64u, 100u, 1000u}) {
      std::vector<float> a(n), b(n);
      double ref = 0.0, mag = 0.0;
      for (std::size_t i = 0; i < n; ++i) { a[i] = float(std::sin(0.37 * i + 1.0)); b[i] = float(std::cos(0.91 * i)); ref += double(a[i]) * b[i]; mag += std::fabs(double(a[i]) * b[i]); }
      worst = std::max(worst, std::fabs(double(dense_ai::dot(a.data(), b.data(), n)) - ref) / std::max(1.0, mag));
   }
   const bool ok1 = worst < 1e-6;
   std::printf("%s dot with eight accumulators against a sum in double: worst relative difference %.2e (limit 1e-06)\n", ok1 ? "ok  " : "FAIL", worst);
   failures += !ok1;
   bool ok2 = true;
   for (std::size_t n : {0u, 1u, 5u, 63u, 1000u, 200020u})
      for (int th : {0, 1, 2, 3, 8, 16}) {
         std::vector<std::atomic<int>> hit(n ? n : 1);
         for (auto& h : hit) h = 0;
         dense_ai::parallel_for(n, th, [&](std::size_t b, std::size_t e) { for (std::size_t i = b; i < e; ++i) ++hit[i]; });
         for (std::size_t i = 0; i < n; ++i) if (hit[i] != 1) ok2 = false;
      }
   std::printf("%s parallel_for visits every index exactly once (n up to 200020, 0 to 16 threads)\n", ok2 ? "ok  " : "FAIL");
   failures += !ok2;
   return failures ? 1 : 0;
}
