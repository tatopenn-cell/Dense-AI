// Copyright Salvatore Pennacchio 2026.
// The gated feed-forward with the SiLU (SwiGLU) of Dense-Armor (dense_armor/core/deep/neural/layers/glu.py, GLUFeedForward with activation "silu", no biases):
//   y = (silu(x W) * (x V)) W2,   Eq.(6), page 2 of Shazeer 2020 ("GLU variants improve Transformer"),   silu(t) = t / (1 + exp(-t)).
// Matrices are row-major and used as x @ M, as in Dense-Armor: W and V have shape (d_model, d_ff), W2 has shape (d_ff, d_model).
// forward() takes one row; backward() uses what the last forward() saw, returns dx and adds to gW, gV, gW2.
#ifndef DENSE_AI_SWIGLU_HPP
#define DENSE_AI_SWIGLU_HPP

#include <cmath>
#include <vector>

namespace dense_ai {

inline float silu(float t) { return t / (1.0f + std::exp(-t)); }
inline float silu_grad(float t)
{
   const float s = 1.0f / (1.0f + std::exp(-t));
   return s * (1.0f + t * (1.0f - s));
}

struct SwiGLU {
   int d_model, d_ff;
   std::vector<float> W, V, W2, gW, gV, gW2;

   SwiGLU(int d_model_, int d_ff_)
       : d_model(d_model_), d_ff(d_ff_), W(size_t(d_model_) * d_ff_), V(size_t(d_model_) * d_ff_), W2(size_t(d_ff_) * d_model_),
         gW(W.size(), 0.0f), gV(V.size(), 0.0f), gW2(W2.size(), 0.0f), x_(d_model_), a_(d_ff_), c_(d_ff_), act_(d_ff_), h_(d_ff_) {}

   void forward(const float* x, float* y)
   {
      for (int i = 0; i < d_model; ++i) x_[i] = x[i];
      for (int j = 0; j < d_ff; ++j) {
         double a = 0.0, c = 0.0;
         for (int i = 0; i < d_model; ++i) { a += double(x[i]) * W[size_t(i) * d_ff + j]; c += double(x[i]) * V[size_t(i) * d_ff + j]; }
         a_[j] = float(a); c_[j] = float(c); act_[j] = silu(a_[j]); h_[j] = act_[j] * c_[j];
      }
      for (int i = 0; i < d_model; ++i) {
         double s = 0.0;
         for (int j = 0; j < d_ff; ++j) s += double(h_[j]) * W2[size_t(j) * d_model + i];
         y[i] = float(s);
      }
   }

   void backward(const float* g, float* dx)
   {
      std::vector<float> dh(d_ff), d_a(d_ff), d_c(d_ff);
      for (int j = 0; j < d_ff; ++j) {
         double s = 0.0;
         for (int i = 0; i < d_model; ++i) s += double(g[i]) * W2[size_t(j) * d_model + i];
         dh[j] = float(s);
         d_c[j] = dh[j] * act_[j];
         d_a[j] = dh[j] * c_[j] * silu_grad(a_[j]);
      }
      for (int j = 0; j < d_ff; ++j)
         for (int i = 0; i < d_model; ++i) {
            gW2[size_t(j) * d_model + i] += h_[j] * g[i];
            gW[size_t(i) * d_ff + j] += x_[i] * d_a[j];
            gV[size_t(i) * d_ff + j] += x_[i] * d_c[j];
         }
      for (int i = 0; i < d_model; ++i) {
         double s = 0.0;
         for (int j = 0; j < d_ff; ++j) s += double(d_a[j]) * W[size_t(i) * d_ff + j] + double(d_c[j]) * V[size_t(i) * d_ff + j];
         dx[i] = float(s);
      }
   }

private:
   std::vector<float> x_, a_, c_, act_, h_;
};

} // namespace dense_ai
#endif
