// Copyright Salvatore Pennacchio 2026.
// The gated feed-forward with the SiLU (SwiGLU) of Dense-Armor (dense_armor/core/deep/neural/layers/glu.py, GLUFeedForward with activation "silu", no biases):
//   y = (silu(x W) * (x V)) W2,   Eq.(6), page 2 of Shazeer 2020 ("GLU variants improve Transformer"),   silu(t) = t / (1 + exp(-t)).
// Matrices are row-major and used as x @ M, as in Dense-Armor: W and V have shape (d_model, d_ff), W2 has shape (d_ff, d_model).
// forward() takes one row; backward() uses what the last forward() saw, returns dx and adds to gW, gV, gW2.
#ifndef DENSE_AI_SWIGLU_HPP
#define DENSE_AI_SWIGLU_HPP

#include <algorithm>
#include <cmath>
#include <vector>
#include "simd_dot.hpp"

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

   // The loops walk the matrices row by row (the order in which they are stored), so that the inner loops are products of contiguous arrays that a compiler
   // vectorizes; the sums of dot products use simd_dot.hpp.
   void forward(const float* x, float* y)
   {
      for (int i = 0; i < d_model; ++i) x_[i] = x[i];
      std::fill(a_.begin(), a_.end(), 0.0f);
      std::fill(c_.begin(), c_.end(), 0.0f);
      for (int i = 0; i < d_model; ++i) {
         const float xi = x[i];
         const float* w = &W[size_t(i) * d_ff];
         const float* v = &V[size_t(i) * d_ff];
         for (int j = 0; j < d_ff; ++j) { a_[j] += xi * w[j]; c_[j] += xi * v[j]; }
      }
      for (int j = 0; j < d_ff; ++j) { act_[j] = silu(a_[j]); h_[j] = act_[j] * c_[j]; }
      std::fill(y, y + d_model, 0.0f);
      for (int j = 0; j < d_ff; ++j) {
         const float hj = h_[j];
         const float* w2 = &W2[size_t(j) * d_model];
         for (int i = 0; i < d_model; ++i) y[i] += hj * w2[i];
      }
   }

   void backward(const float* g, float* dx)
   {
      std::vector<float> d_a(d_ff), d_c(d_ff);
      for (int j = 0; j < d_ff; ++j) {
         const float dh = dot(&W2[size_t(j) * d_model], g, size_t(d_model));
         d_c[j] = dh * act_[j];
         d_a[j] = dh * c_[j] * silu_grad(a_[j]);
         const float hj = h_[j];
         float* gw2 = &gW2[size_t(j) * d_model];
         for (int i = 0; i < d_model; ++i) gw2[i] += hj * g[i];
      }
      for (int i = 0; i < d_model; ++i) {
         const float xi = x_[i];
         float* gw = &gW[size_t(i) * d_ff];
         float* gv = &gV[size_t(i) * d_ff];
         for (int j = 0; j < d_ff; ++j) { gw[j] += xi * d_a[j]; gv[j] += xi * d_c[j]; }
         dx[i] = dot(&W[size_t(i) * d_ff], d_a.data(), size_t(d_ff)) + dot(&V[size_t(i) * d_ff], d_c.data(), size_t(d_ff));
      }
   }

   // The same as backward() followed by the step W -= lr gW (and V, W2): the weights are updated in the same pass that computes the gradient, so the
   // matrices are walked once and no gradient is stored. dx uses the weights as they were before the step.
   void backward_sgd(const float* g, float* dx, float lr)
   {
      std::vector<float> d_a(d_ff), d_c(d_ff);
      for (int j = 0; j < d_ff; ++j) {
         float* w2 = &W2[size_t(j) * d_model];
         const float dh = dot(w2, g, size_t(d_model));
         d_c[j] = dh * act_[j];
         d_a[j] = dh * c_[j] * silu_grad(a_[j]);
         const float s = lr * h_[j];
         for (int i = 0; i < d_model; ++i) w2[i] -= s * g[i];
      }
      for (int i = 0; i < d_model; ++i) {
         float* w = &W[size_t(i) * d_ff];
         float* v = &V[size_t(i) * d_ff];
         dx[i] = dot(w, d_a.data(), size_t(d_ff)) + dot(v, d_c.data(), size_t(d_ff));
         const float s = lr * x_[i];
         for (int j = 0; j < d_ff; ++j) { w[j] -= s * d_a[j]; v[j] -= s * d_c[j]; }
      }
   }

private:
   std::vector<float> x_, a_, c_, act_, h_;
};

} // namespace dense_ai
#endif
