// Copyright Salvatore Pennacchio 2026.
// Bottleneck fusion of Dense-Armor (dense_armor/core/deep/neural/attention/bottleneck.py, class BottleneckFusion), forward and backward:
// one layer of the attention bottleneck of Nagrani et al. 2021 (Eq.(7) to Eq.(9)). Two streams exchange information only through a few shared
// tokens: each stream is concatenated with the bottleneck tokens fsn on the time axis, a transformer block of its own is applied, the output is
// split back into the stream and the stream's bottleneck, and the new bottleneck is the average of the two bottlenecks.
// The block is the encoder block of Vaswani et al. 2017 as in Dense-Armor (TransformerBlock, not causal, no rotary): y1 = LayerNorm(x + Attn(x)),
// y = LayerNorm(y1 + FFN(y1)) with FFN(t) = relu(t W1 + b1) W2 + b2. Matrices are row-major and used as x @ M, as in Dense-Armor.
// backward() uses what the last forward() saw, returns the gradient of the input and adds to the gradient members g* (the same names with a g).
#ifndef DENSE_AI_ATTENTION_BOTTLENECK_HPP
#define DENSE_AI_ATTENTION_BOTTLENECK_HPP

#include <algorithm>
#include <cmath>
#include <vector>

namespace dense_ai {

struct TransformerBlockF {
   int d, n_heads, d_ff;
   std::vector<float> Wq, Wk, Wv, Wo, ln1_gain, ln1_bias, ln2_gain, ln2_bias, W1, b1, W2, b2;
   std::vector<float> gWq, gWk, gWv, gWo, gln1_gain, gln1_bias, gln2_gain, gln2_bias, gW1, gb1, gW2, gb2;

   TransformerBlockF(int d_, int n_heads_, int d_ff_)
       : d(d_), n_heads(n_heads_), d_ff(d_ff_), Wq(size_t(d_) * d_), Wk(size_t(d_) * d_), Wv(size_t(d_) * d_), Wo(size_t(d_) * d_),
         ln1_gain(d_, 1.0f), ln1_bias(d_, 0.0f), ln2_gain(d_, 1.0f), ln2_bias(d_, 0.0f), W1(size_t(d_) * d_ff_), b1(d_ff_, 0.0f),
         W2(size_t(d_ff_) * d_), b2(d_, 0.0f),
         gWq(Wq.size(), 0.0f), gWk(Wk.size(), 0.0f), gWv(Wv.size(), 0.0f), gWo(Wo.size(), 0.0f), gln1_gain(d_, 0.0f), gln1_bias(d_, 0.0f),
         gln2_gain(d_, 0.0f), gln2_bias(d_, 0.0f), gW1(W1.size(), 0.0f), gb1(d_ff_, 0.0f), gW2(W2.size(), 0.0f), gb2(d_, 0.0f) {}

   static void matmul(const float* x, int T, int in, const float* M, int out, float* y)
   {
      for (int t = 0; t < T; ++t)
         for (int j = 0; j < out; ++j) {
            double s = 0.0;
            for (int i = 0; i < in; ++i) s += double(x[size_t(t) * in + i]) * M[size_t(i) * out + j];
            y[size_t(t) * out + j] = float(s);
         }
   }

   void layer_norm(float* x, int T, const std::vector<float>& gain, const std::vector<float>& bias, std::vector<float>* xhat = nullptr, std::vector<float>* inv_out = nullptr) const
   {
      if (xhat) { xhat->assign(size_t(T) * d, 0.0f); inv_out->assign(T, 0.0f); }
      for (int t = 0; t < T; ++t) {
         float* r = x + size_t(t) * d;
         double mu = 0.0;
         for (int i = 0; i < d; ++i) mu += r[i];
         mu /= d;
         double var = 0.0;
         for (int i = 0; i < d; ++i) var += (r[i] - mu) * (r[i] - mu);
         var /= d;
         const double inv = 1.0 / std::sqrt(var + 1e-5);
         if (xhat) { for (int i = 0; i < d; ++i) (*xhat)[size_t(t) * d + i] = float((r[i] - mu) * inv); (*inv_out)[t] = float(inv); }
         for (int i = 0; i < d; ++i) r[i] = float((r[i] - mu) * inv * gain[i] + bias[i]);
      }
   }

   // x: T x d; y: T x d
   void forward(const float* x, int T, float* y)
   {
      const int dk = d / n_heads;
      T_ = T; x_.assign(x, x + size_t(T) * d);
      q_.assign(size_t(T) * d, 0.0f); k_.assign(size_t(T) * d, 0.0f); v_.assign(size_t(T) * d, 0.0f); merged_.assign(size_t(T) * d, 0.0f); P_.assign(size_t(n_heads) * T * T, 0.0f);
      std::vector<float>& q = q_; std::vector<float>& k = k_; std::vector<float>& v = v_; std::vector<float>& merged = merged_;
      std::vector<float> attn(size_t(T) * d), x1(size_t(T) * d);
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
            for (int u = 0; u < T; ++u) P_[(size_t(h) * T + t) * T + u] = sc[u] / sum;
            for (int i = 0; i < dk; ++i) {
               float a = 0.0f;
               for (int u = 0; u < T; ++u) a += sc[u] / sum * v[size_t(u) * d + h * dk + i];
               merged[size_t(t) * d + h * dk + i] = a;
            }
         }
      matmul(merged.data(), T, d, Wo.data(), d, attn.data());
      for (size_t i = 0; i < x1.size(); ++i) x1[i] = x[i] + attn[i];
      layer_norm(x1.data(), T, ln1_gain, ln1_bias, &xhat1_, &inv1_);
      x1_ = x1;
      std::vector<float> hid(size_t(T) * d_ff), ffn(size_t(T) * d);
      matmul(x1.data(), T, d, W1.data(), d_ff, hid.data());
      for (int t = 0; t < T; ++t) for (int j = 0; j < d_ff; ++j) hid[size_t(t) * d_ff + j] = std::max(0.0f, hid[size_t(t) * d_ff + j] + b1[j]);
      hid_ = hid;
      matmul(hid.data(), T, d_ff, W2.data(), d, ffn.data());
      for (int t = 0; t < T; ++t) for (int i = 0; i < d; ++i) y[size_t(t) * d + i] = x1[size_t(t) * d + i] + ffn[size_t(t) * d + i] + b2[i];
      layer_norm(y, T, ln2_gain, ln2_bias, &xhat2_, &inv2_);
   }

   // dy: T x d; dx: T x d
   void backward(const float* dy, float* dx)
   {
      const int T = T_, dk = d / n_heads;
      std::vector<float> ds2(size_t(T) * d), dx1(size_t(T) * d), dhid(size_t(T) * d_ff), ds1(size_t(T) * d), dmerged(size_t(T) * d);
      ln_backward(dy, T, ln2_gain, xhat2_, inv2_, gln2_gain, gln2_bias, ds2.data());
      for (size_t i = 0; i < dx1.size(); ++i) dx1[i] = ds2[i];
      for (int t = 0; t < T; ++t) for (int i = 0; i < d; ++i) gb2[i] += ds2[size_t(t) * d + i];
      for (int t = 0; t < T; ++t)
         for (int j = 0; j < d_ff; ++j) {
            double s = 0.0;
            for (int i = 0; i < d; ++i) { s += double(ds2[size_t(t) * d + i]) * W2[size_t(j) * d + i]; gW2[size_t(j) * d + i] += hid_[size_t(t) * d_ff + j] * ds2[size_t(t) * d + i]; }
            dhid[size_t(t) * d_ff + j] = hid_[size_t(t) * d_ff + j] > 0.0f ? float(s) : 0.0f;
         }
      for (int t = 0; t < T; ++t)
         for (int j = 0; j < d_ff; ++j) {
            const float g = dhid[size_t(t) * d_ff + j];
            gb1[j] += g;
            for (int i = 0; i < d; ++i) { gW1[size_t(i) * d_ff + j] += x1_[size_t(t) * d + i] * g; dx1[size_t(t) * d + i] += g * W1[size_t(i) * d_ff + j]; }
         }
      ln_backward(dx1.data(), T, ln1_gain, xhat1_, inv1_, gln1_gain, gln1_bias, ds1.data());
      for (size_t i = 0; i < size_t(T) * d; ++i) dx[i] = ds1[i];
      for (int t = 0; t < T; ++t)
         for (int i = 0; i < d; ++i) {
            double s = 0.0;
            for (int j = 0; j < d; ++j) { s += double(ds1[size_t(t) * d + j]) * Wo[size_t(i) * d + j]; gWo[size_t(i) * d + j] += merged_[size_t(t) * d + i] * ds1[size_t(t) * d + j]; }
            dmerged[size_t(t) * d + i] = float(s);
         }
      std::vector<float> dq(size_t(T) * d, 0.0f), dk_(size_t(T) * d, 0.0f), dv(size_t(T) * d, 0.0f), dP(T), dS(T);
      const float scale = 1.0f / std::sqrt(float(dk));
      for (int h = 0; h < n_heads; ++h)
         for (int t = 0; t < T; ++t) {
            float dot = 0.0f;
            for (int u = 0; u < T; ++u) {
               float s = 0.0f;
               for (int i = 0; i < dk; ++i) s += dmerged[size_t(t) * d + h * dk + i] * v_[size_t(u) * d + h * dk + i];
               dP[u] = s; dot += s * P_[(size_t(h) * T + t) * T + u];
            }
            for (int u = 0; u < T; ++u) dS[u] = P_[(size_t(h) * T + t) * T + u] * (dP[u] - dot);
            for (int u = 0; u < T; ++u)
               for (int i = 0; i < dk; ++i) {
                  dv[size_t(u) * d + h * dk + i] += P_[(size_t(h) * T + t) * T + u] * dmerged[size_t(t) * d + h * dk + i];
                  dq[size_t(t) * d + h * dk + i] += dS[u] * k_[size_t(u) * d + h * dk + i] * scale;
                  dk_[size_t(u) * d + h * dk + i] += dS[u] * q_[size_t(t) * d + h * dk + i] * scale;
               }
         }
      for (int t = 0; t < T; ++t)
         for (int i = 0; i < d; ++i) {
            double s = 0.0;
            for (int j = 0; j < d; ++j) {
               s += double(dq[size_t(t) * d + j]) * Wq[size_t(i) * d + j] + double(dk_[size_t(t) * d + j]) * Wk[size_t(i) * d + j] + double(dv[size_t(t) * d + j]) * Wv[size_t(i) * d + j];
               gWq[size_t(i) * d + j] += x_[size_t(t) * d + i] * dq[size_t(t) * d + j];
               gWk[size_t(i) * d + j] += x_[size_t(t) * d + i] * dk_[size_t(t) * d + j];
               gWv[size_t(i) * d + j] += x_[size_t(t) * d + i] * dv[size_t(t) * d + j];
            }
            dx[size_t(t) * d + i] += float(s);
         }
   }

private:
   int T_ = 0;
   std::vector<float> x_, q_, k_, v_, merged_, P_, xhat1_, inv1_, x1_, hid_, xhat2_, inv2_;

   void ln_backward(const float* g, int T, const std::vector<float>& gain, const std::vector<float>& xhat, const std::vector<float>& inv, std::vector<float>& ggain, std::vector<float>& gbias, float* out) const
   {
      for (int t = 0; t < T; ++t) {
         double m1 = 0.0, m2 = 0.0;
         for (int i = 0; i < d; ++i) {
            const double dxh = double(g[size_t(t) * d + i]) * gain[i];
            m1 += dxh; m2 += dxh * xhat[size_t(t) * d + i];
            ggain[i] += g[size_t(t) * d + i] * xhat[size_t(t) * d + i]; gbias[i] += g[size_t(t) * d + i];
         }
         m1 /= d; m2 /= d;
         for (int i = 0; i < d; ++i) out[size_t(t) * d + i] = float((double(g[size_t(t) * d + i]) * gain[i] - m1 - xhat[size_t(t) * d + i] * m2) * inv[t]);
      }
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
   void forward(const float* a, int Ta, const float* b, int Tb, const float* fsn_in, float* a_out, float* b_out, float* fsn_out)
   {
      const float* f = fsn_in ? fsn_in : fsn.data();
      Ta_ = Ta; Tb_ = Tb; from_self_ = (fsn_in == nullptr);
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

   // Gradients of the last forward: ga: Ta x d, gb: Tb x d, gfsn: nb x d or nullptr. Writes da, db and dfsn (nb x d). If the last forward used the
   // initial tokens (fsn_in == nullptr) the gradient of the tokens goes into g_fsn and dfsn is set to zeros, as Dense-Armor returns None.
   void backward(const float* ga, const float* gb, const float* gfsn, float* da, float* db, float* dfsn)
   {
      std::vector<float> dab(size_t(Ta_ + nb) * d), dbb(size_t(Tb_ + nb) * d), dxa(dab.size()), dxb(dbb.size());
      std::copy(ga, ga + size_t(Ta_) * d, dab.begin());
      std::copy(gb, gb + size_t(Tb_) * d, dbb.begin());
      for (size_t i = 0; i < size_t(nb) * d; ++i) { const float h = gfsn ? 0.5f * gfsn[i] : 0.0f; dab[size_t(Ta_) * d + i] = h; dbb[size_t(Tb_) * d + i] = h; }
      block_a.backward(dab.data(), dxa.data());
      block_b.backward(dbb.data(), dxb.data());
      std::copy(dxa.begin(), dxa.begin() + size_t(Ta_) * d, da);
      std::copy(dxb.begin(), dxb.begin() + size_t(Tb_) * d, db);
      for (size_t i = 0; i < size_t(nb) * d; ++i) {
         const float g = dxa[size_t(Ta_) * d + i] + dxb[size_t(Tb_) * d + i];
         if (from_self_) { g_fsn[i] += g; dfsn[i] = 0.0f; } else dfsn[i] = g;
      }
   }

   std::vector<float> g_fsn = std::vector<float>(size_t(nb) * d, 0.0f);

private:
   int Ta_ = 0, Tb_ = 0;
   bool from_self_ = true;
};

} // namespace dense_ai
#endif
