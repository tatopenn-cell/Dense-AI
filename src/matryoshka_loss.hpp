// Copyright Salvatore Pennacchio 2026.
// The Matryoshka Representation Learning loss of Kusupati et al. 2022, as in Dense-Armor (dense_armor/core/deep/neural/losses/matryoshka.py):
// one embedding z of width d is trained so that its first m coordinates are a usable code for each size m in dims. There is one linear head
// per size, W(m) of shape (n_classes, m), without bias, and the loss is  sum_m c_m L(W(m) z[..., :m], y)  with L the softmax cross-entropy averaged
// over the batch (Eq.(1), page 4). forward() takes a batch of B rows (row-major, B x d) and the labels; backward() adds to the gradients of the
// heads and returns dz of the shape of z (the gradients of the heads on the first m coordinates, summed).
#ifndef DENSE_AI_MATRYOSHKA_LOSS_HPP
#define DENSE_AI_MATRYOSHKA_LOSS_HPP

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace dense_ai {

struct MatryoshkaLoss {
   std::vector<int> dims;
   int d, n_classes;
   std::vector<double> weights;
   std::vector<std::vector<float>> heads, grads; // heads[i]: n_classes x dims[i], row-major

   MatryoshkaLoss(std::vector<int> dims_, int d_, int n_classes_, std::vector<double> weights_ = {})
       : dims(std::move(dims_)), d(d_), n_classes(n_classes_), weights(std::move(weights_))
   {
      if (dims.empty()) throw std::invalid_argument("dims must have at least one size");
      for (size_t i = 1; i < dims.size(); ++i)
         if (dims[i] <= dims[i - 1]) throw std::invalid_argument("dims must be strictly increasing");
      if (dims.back() > d) throw std::invalid_argument("dims.back() exceeds d");
      if (n_classes < 2) throw std::invalid_argument("n_classes must be at least 2");
      if (weights.empty()) weights.assign(dims.size(), 1.0);
      if (weights.size() != dims.size()) throw std::invalid_argument("weights has another length");
      for (double w : weights) if (w < 0.0) throw std::invalid_argument("weights must be non-negative");
      for (int m : dims) { heads.emplace_back(size_t(n_classes) * m, 0.0f); grads.emplace_back(size_t(n_classes) * m, 0.0f); }
   }

   // the logits of the head of size dims[i] for one row
   void logits(const float* z, size_t i, float* out) const
   {
      const int m = dims[i];
      for (int c = 0; c < n_classes; ++c) {
         double s = 0.0;
         for (int k = 0; k < m; ++k) s += double(heads[i][size_t(c) * m + k]) * z[k];
         out[c] = float(s);
      }
   }

   double forward(const float* z, const int* y, int B)
   {
      z_ = z; y_ = y; B_ = B;
      double total = 0.0;
      probs_.assign(dims.size(), std::vector<float>(size_t(B) * n_classes));
      for (size_t i = 0; i < dims.size(); ++i) {
         double L = 0.0;
         for (int b = 0; b < B; ++b) {
            float* p = &probs_[i][size_t(b) * n_classes];
            logits(z + size_t(b) * d, i, p);
            float mx = *std::max_element(p, p + n_classes);
            double sum = 0.0;
            for (int c = 0; c < n_classes; ++c) { p[c] = std::exp(p[c] - mx); sum += p[c]; }
            for (int c = 0; c < n_classes; ++c) p[c] = float(p[c] / sum);
            L += -std::log(double(p[y[b]]));
         }
         total += weights[i] * (L / B);
      }
      return total;
   }

   void backward(float* dz)
   {
      std::fill(dz, dz + size_t(B_) * d, 0.0f);
      for (size_t i = 0; i < dims.size(); ++i) {
         const int m = dims[i];
         for (int b = 0; b < B_; ++b) {
            const float* p = &probs_[i][size_t(b) * n_classes];
            for (int c = 0; c < n_classes; ++c) {
               const float dl = float(weights[i] * (double(p[c]) - (c == y_[b] ? 1.0 : 0.0)) / B_);
               for (int k = 0; k < m; ++k) {
                  grads[i][size_t(c) * m + k] += dl * z_[size_t(b) * d + k];
                  dz[size_t(b) * d + k] += dl * heads[i][size_t(c) * m + k];
               }
            }
         }
      }
   }

private:
   const float* z_ = nullptr;
   const int* y_ = nullptr;
   int B_ = 0;
   std::vector<std::vector<float>> probs_;
};

} // namespace dense_ai
#endif
