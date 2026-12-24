// Copyright Salvatore Pennacchio 2026.
// Bottleneck fusion of Dense-Armor (dense_armor/core/deep/neural/attention/bottleneck.py, class BottleneckFusion), forward only:
// one layer of the attention bottleneck of Nagrani et al. 2021 (Eq.(7) to Eq.(9)). Two streams exchange information only through a few shared
// tokens: each stream is concatenated with the bottleneck tokens fsn on the time axis, a transformer block of its own is applied, the output is
// split back into the stream and the stream's bottleneck, and the new bottleneck is the average of the two bottlenecks.
// The block is the encoder block of Vaswani et al. 2017 as in Dense-Armor (TransformerBlock, not causal, no rotary): y1 = LayerNorm(x + Attn(x)),
// y = LayerNorm(y1 + FFN(y1)) with FFN(t) = relu(t W1 + b1) W2 + b2. Matrices are row-major and used as x @ M, as in Dense-Armor.
#ifndef DENSE_AI_ATTENTION_BOTTLENECK_HPP
#define DENSE_AI_ATTENTION_BOTTLENECK_HPP

#include <algorithm>
#include <cmath>
#include <vector>

namespace dense_ai {

struct TransformerBlockF {
   int d, n_heads, d_ff;
   std::vector<float> Wq, Wk, Wv, Wo, ln1_gain, ln1_bias, ln2_gain, ln2_bias, W1, b1, W2, b2;

   TransformerBlockF(int d_, int n_heads_, int d_ff_)
       : d(d_), n_heads(n_heads_), d_ff(d_ff_), Wq(size_t(d_) * d_), Wk(size_t(d_) * d_), Wv(size_t(d_) * d_), Wo(size_t(d_) * d_),
         ln1_gain(d_, 1.0f), ln1_bias(d_, 0.0f), ln2_gain(d_, 1.0f), ln2_bias(d_, 0.0f), W1(size_t(d_) * d_ff_), b1(d_ff_, 0.0f),
         W2(size_t(d_ff_) * d_), b2(d_, 0.0f) {}

   static void matmul(const float* x, int T, int in, const float* M, int out, float* y)
   {
      for (int t = 0; t < T; ++t)
         for (int j = 0; j < out; ++j) {
            double s = 0.0;
            for (int i = 0; i < in; ++i) s += double(x[size_t(t) * in + i]) * M[size_t(i) * out + j];
            y[size_t(t) * out + j] = float(s);
         }
   }

   void layer_norm(float* x, int T, const std::vector<float>& gain, const std::vector<float>& bias) const
   {
      for (int t = 0; t < T; ++t) {
         float* r = x + size_t(t) * d;
         double mu = 0.0;
         for (int i = 0; i < d; ++i) mu += r[i];
         mu /= d;
         double var = 0.0;
         for (int i = 0; i < d; ++i) var += (r[i] - mu) * (r[i] - mu);
         var /= d;
         const double inv = 1.0 / std::sqrt(var + 1e-5);
         for (int i = 0; i < d; ++i) r[i] = float((r[i] - mu) * inv * gain[i] + bias[i]);
      }
   }

   // x: T x d; y: T x d
   void forward(const float* x, int T, float* y) const
   {
      const int dk = d / n_heads;
      std::vector<float> q(size_t(T) * d), k(size_t(T) * d), v(size_t(T) * d), merged(size_t(T) * d), attn(size_t(T) * d), x1(size_t(T) * d);
      matmul(x, T, d, Wq.data(), d, q.data());
      matmul(x, T, d, Wk.data(), d, k.data());
      matmul(x, T, d, Wv.data(), d, v.data());
      const float scale = 1.0f / std::sqrt(float(dk));
      std::vector<float> sc(T);
      for (int h = 0; h < n_heads; ++h)
         for (int t = 0; t < T; ++t) {
            float mx = -3.0e38f;
            for (int u = 0; u < T; ++u) {
               float s = 0.0f;
               for (int i = 0; i < dk; ++i) s += q[size_t(t) * d + h * dk + i] * k[size_t(u) * d + h * dk + i];
               sc[u] = s * scale; mx = std::max(mx, sc[u]);
            }
            float sum = 0.0f;
            for (int u = 0; u < T; ++u) { sc[u] = std::exp(sc[u] - mx); sum += sc[u]; }
            for (int i = 0; i < dk; ++i) {
               float a = 0.0f;
               for (int u = 0; u < T; ++u) a += sc[u] / sum * v[size_t(u) * d + h * dk + i];
               merged[size_t(t) * d + h * dk + i] = a;
            }
         }
      matmul(merged.data(), T, d, Wo.data(), d, attn.data());
      for (size_t i = 0; i < x1.size(); ++i) x1[i] = x[i] + attn[i];
      layer_norm(x1.data(), T, ln1_gain, ln1_bias);
      std::vector<float> hid(size_t(T) * d_ff), ffn(size_t(T) * d);
      matmul(x1.data(), T, d, W1.data(), d_ff, hid.data());
      for (int t = 0; t < T; ++t) for (int j = 0; j < d_ff; ++j) hid[size_t(t) * d_ff + j] = std::max(0.0f, hid[size_t(t) * d_ff + j] + b1[j]);
      matmul(hid.data(), T, d_ff, W2.data(), d, ffn.data());
      for (int t = 0; t < T; ++t) for (int i = 0; i < d; ++i) y[size_t(t) * d + i] = x1[size_t(t) * d + i] + ffn[size_t(t) * d + i] + b2[i];
      layer_norm(y, T, ln2_gain, ln2_bias);
   }
};

struct BottleneckFusion {
   int d, n_heads, nb;
   std::vector<float> fsn; // nb x d, the initial shared tokens (scale 0.02 in the paper)
   TransformerBlockF block_a, block_b;

   BottleneckFusion(int d_, int n_heads_, int nb_, int d_ff_ = -1)
       : d(d_), n_heads(n_heads_), nb(nb_), fsn(size_t(nb_) * d_, 0.0f), block_a(d_, n_heads_, d_ff_ > 0 ? d_ff_ : 4 * d_),
         block_b(d_, n_heads_, d_ff_ > 0 ? d_ff_ : 4 * d_) {}

   // a: Ta x d, b: Tb x d, fsn_in: nb x d or nullptr (the initial tokens fsn); outputs a_out (Ta x d), b_out (Tb x d), fsn_out (nb x d)
   void forward(const float* a, int Ta, const float* b, int Tb, const float* fsn_in, float* a_out, float* b_out, float* fsn_out) const
   {
      const float* f = fsn_in ? fsn_in : fsn.data();
      std::vector<float> ab(size_t(Ta + nb) * d), bb(size_t(Tb + nb) * d), ya(ab.size()), yb(bb.size());
      std::copy(a, a + size_t(Ta) * d, ab.begin());
      std::copy(f, f + size_t(nb) * d, ab.begin() + size_t(Ta) * d);
      std::copy(b, b + size_t(Tb) * d, bb.begin());
      std::copy(f, f + size_t(nb) * d, bb.begin() + size_t(Tb) * d);
      block_a.forward(ab.data(), Ta + nb, ya.data());
      block_b.forward(bb.data(), Tb + nb, yb.data());
      std::copy(ya.begin(), ya.begin() + size_t(Ta) * d, a_out);
      std::copy(yb.begin(), yb.begin() + size_t(Tb) * d, b_out);
      for (size_t i = 0; i < size_t(nb) * d; ++i) fsn_out[i] = 0.5f * (ya[size_t(Ta) * d + i] + yb[size_t(Tb) * d + i]);
   }
};

} // namespace dense_ai
#endif
