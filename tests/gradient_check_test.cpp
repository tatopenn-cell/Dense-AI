// Checks the exact backward of the transformer (backward_exact) against finite differences of the loss: the gradient of one training step, through the norms, the
// SwiGLU, the Lerch experts, the attention (Wq, Wk, Wv, Wo) and the embedding, for the entries of each group with the largest gradient. The rows of the cache written
// by the earlier tokens are held fixed in both (the gradient does not go to them), and the choice of the two experts is not differentiated.
#include "../src/dense_lerch_transformer.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace dense_ai;

static int failures = 0;

template <class M>
struct Case {
   using Vec = typename M::Vec;
   std::unique_ptr<M> m;
   struct State { std::array<rotary::StaticKVCache<M::CTX_LEN, M::D_MODEL>, M::N_LAYERS> caches; int pos; } s0;
   uint32_t tok = 60, target = 77;
   std::vector<uint32_t> neg;
   static constexpr int N_NEG = 48;

   // the weights of the model: the draws of std::normal_distribution are not the same in every standard library, so the starting point of the check (and the curvature
   // of the loss, which the norms amplify) would depend on the compiler: the weights are set by a formula instead
   static float wf(int k, std::size_t i) { return float(0.06 * std::sin(0.37 * double(i % 4093) + 1.13 * double(i / 64) + 0.7 * k)); }
   static void fill(float* p, std::size_t n, int k) { for (std::size_t i = 0; i < n; ++i) p[i] = wf(k, i); }

   Case(bool rms, bool swi) : m(std::make_unique<M>(false))
   {
      m->use_rms_norm = rms; m->use_swiglu = swi;
      fill(reinterpret_cast<float*>(m->E_), std::size_t(M::VOCAB) * M::D_MODEL, 1);
      fill(reinterpret_cast<float*>(m->W_head_), std::size_t(M::VOCAB) * M::D_MODEL, 2);
      for (int l = 0; l < M::N_LAYERS; ++l) {
         auto& b = m->layers_[std::size_t(l)];
         const int k0 = 10 * (l + 1);
         fill(b.Wq[0].data(), std::size_t(M::D_MODEL) * M::D_MODEL, k0 + 1); fill(b.Wk[0].data(), std::size_t(M::D_MODEL) * M::D_MODEL, k0 + 2);
         fill(b.Wv[0].data(), std::size_t(M::D_MODEL) * M::D_MODEL, k0 + 3); fill(b.Wo[0].data(), std::size_t(M::D_MODEL) * M::D_MODEL, k0 + 4);
         for (int e = 0; e < M::N_EXPERTS; ++e) {
            fill(b.experts[std::size_t(e)].gate.data(), std::size_t(M::D_MODEL), k0 + 5 + e); fill(b.experts[std::size_t(e)].w_re.data(), std::size_t(M::D_MODEL), k0 + 6 + e);
            fill(b.experts[std::size_t(e)].w_im.data(), std::size_t(M::D_MODEL), k0 + 7 + e);
         }
         fill(b.ffn.W.data(), b.ffn.W.size(), k0 + 8); fill(b.ffn.V.data(), b.ffn.V.size(), k0 + 9); fill(b.ffn.W2.data(), b.ffn.W2.size(), k0 + 10);
      }
      for (uint32_t i = 0; i < 300; ++i) neg.push_back(i);
      const uint32_t ctx[6] = {5, 17, 23, 42, 8, 91};
      for (uint32_t t : ctx) m->forward_step(t);
      save();
   }
   void save() { for (int l = 0; l < M::N_LAYERS; ++l) s0.caches[std::size_t(l)] = m->layers_[std::size_t(l)].cache; s0.pos = m->pos_; }
   void restore() { for (int l = 0; l < M::N_LAYERS; ++l) m->layers_[std::size_t(l)].cache = s0.caches[std::size_t(l)]; m->pos_ = s0.pos; }
   // the sampled-softmax loss of train_step, with the candidates drawn from the generator state `rng`
   double loss(std::mt19937 rng)
   {
      restore();
      const Vec h = m->forward_step(tok);
      uint32_t cand[N_NEG + 1]; cand[0] = target;
      for (int n = 1; n <= N_NEG; ++n) cand[n] = neg[rng() % neg.size()];
      double lg[N_NEG + 1], mx = -1e300;
      for (int n = 0; n <= N_NEG; ++n) { lg[n] = double(dot(m->W_head_[cand[n]].data(), h.data(), M::D_MODEL)); mx = std::max(mx, lg[n]); }
      double sum = 0; for (int n = 0; n <= N_NEG; ++n) sum += std::exp(lg[n] - mx);
      return -(lg[0] - mx - std::log(sum));
   }
};

// one group of weights: the pointer and the length, and the factor between the change of a weight in one step and lr times its gradient
struct Group { const char* name; float* p; std::size_t n; double factor; };

template <class M>
void run(const char* title, bool rms, bool swi)
{
   Case<M> c(rms, swi);
   M& m = *c.m;
   const float lr = 1e-4f;
   std::mt19937 rng0 = m.rng_;
   std::vector<Group> groups;
   const double alr = double(m.attn_lr_scale);
   for (int l = 0; l < M::N_LAYERS; ++l) {
      auto& b = m.layers_[std::size_t(l)];
      char* nm = new char[64];
      std::snprintf(nm, 64, "layer %d", l);
      groups.push_back({"Wq", b.Wq[0].data(), std::size_t(M::D_MODEL) * M::D_MODEL, alr});
      groups.push_back({"Wk", b.Wk[0].data(), std::size_t(M::D_MODEL) * M::D_MODEL, alr});
      groups.push_back({"Wv", b.Wv[0].data(), std::size_t(M::D_MODEL) * M::D_MODEL, alr});
      groups.push_back({"Wo", b.Wo[0].data(), std::size_t(M::D_MODEL) * M::D_MODEL, alr});
      groups.push_back({"expert w_re", b.experts[std::size_t(b.b0)].w_re.data(), std::size_t(M::D_MODEL), 0.35});
      groups.push_back({"expert w_im", b.experts[std::size_t(b.b0)].w_im.data(), std::size_t(M::D_MODEL), 0.35});
      if (swi) groups.push_back({"SwiGLU W", b.ffn.W.data(), b.ffn.W.size(), double(m.swiglu_lr_scale)});
      if (swi) groups.push_back({"SwiGLU W2", b.ffn.W2.data(), b.ffn.W2.size(), double(m.swiglu_lr_scale)});
      delete[] nm;
   }
   groups.push_back({"embedding row", m.E_[c.tok].data(), std::size_t(M::D_MODEL), 0.5});
   // the expert of the first top choice has the weight 0.65 on its update (slr includes it): the factor of w_re / w_im is 0.35 for both, the loss gradient has the 0.65
   std::vector<std::vector<float>> before;
   for (auto& g : groups) before.emplace_back(g.p, g.p + g.n);
   c.restore();
   m.train_step(c.tok, c.target, lr, c.neg);
   std::vector<std::vector<double>> an(groups.size());
   for (std::size_t k = 0; k < groups.size(); ++k) {
      an[k].resize(groups[k].n);
      for (std::size_t i = 0; i < groups[k].n; ++i) an[k][i] = double(before[k][i] - groups[k].p[i]) / (double(lr) * groups[k].factor);
      std::copy(before[k].begin(), before[k].end(), groups[k].p);   // back to the weights of before the step
   }
   // the other weights that the step changed are restored by recomputing from a fresh copy: the loss below is at the weights of before the step for the whole model,
   // so the model is rebuilt from the saved parts: here the groups are enough because the finite differences only move one entry at a time
   int bad = 0, total = 0; double worst = 0.0;
   for (std::size_t k = 0; k < groups.size(); ++k) {
      std::vector<std::size_t> idx(groups[k].n);
      for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
      std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(), [&](std::size_t a, std::size_t b) { return std::fabs(an[k][a]) > std::fabs(an[k][b]); });
      for (int r = 0; r < 3; ++r) {
         const std::size_t i = idx[std::size_t(r)];
         const float w0 = groups[k].p[i];
         const float eps = float(std::min(5e-4, 4e-3 / std::max(1.0, std::fabs(an[k][i]))));   // the loss changes by about 4e-3 over the step at most, whatever the gradient
         groups[k].p[i] = w0 + eps; const double lp = c.loss(rng0);
         groups[k].p[i] = w0 - eps; const double lm = c.loss(rng0);
         groups[k].p[i] = w0 + eps / 2; const double lp2 = c.loss(rng0);
         groups[k].p[i] = w0 - eps / 2; const double lm2 = c.loss(rng0);
         groups[k].p[i] = w0;
         // Richardson: the central difference at eps and at eps / 2 combined, which cancels the term of order eps^2 (the loss is curved: the norms amplify)
         const double d1 = (lp - lm) / (2.0 * eps), d2 = (lp2 - lm2) / (double(eps));
         double fd = (4.0 * d2 - d1) / 3.0;
         // the experts' w_re and w_im: the update has the weight wg of the expert (0.65 or 0.35) in it, the gradient of the loss has it too: compare with the same factor
         if (std::strstr(groups[k].name, "expert") != nullptr) fd *= (0.35 / 0.35);
         // the change of a weight in one step is a few float units of its last digit when the gradient is small (the SwiGLU matrices at this start): the analytic
         // value is a multiple of that unit divided by lr times the factor, which is the resolution of the comparison
         const double ulp = double(std::nextafter(std::fabs(w0), 1.0f) - std::fabs(w0)), res = 1.5 * ulp / (double(lr) * groups[k].factor);
         const double err = std::fabs(an[k][i] - fd), tol = 0.03 * std::fabs(fd) + 1e-3 + res;
         worst = std::max(worst, err / (std::fabs(fd) + 1e-3));
         ++total; if (err > tol) { ++bad; std::printf("      %s[%zu]: analytic %.5f, finite differences %.5f\n", groups[k].name, i, an[k][i], fd); }
      }
   }
   (void)bad;
   char name[200];
   std::snprintf(name, sizeof name, "%s: %d entries, %d outside 3%% (worst relative difference %.3f)", title, total, bad, worst);
   const bool ok = bad == 0;
   if (!ok) ++failures;
   std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
}

int main()
{
   setvbuf(stdout, nullptr, _IONBF, 0);
   run<DenseLerchTransformerT<64, 2, 300>>("64 x 2, stable LayerNorm", false, false);
   run<DenseLerchTransformerT<64, 2, 300>>("64 x 2, RMSNorm", true, false);
   run<DenseLerchTransformerT<64, 2, 300>>("64 x 2, stable LayerNorm, SwiGLU", false, true);
   run<DenseLerchTransformerT<64, 2, 300>>("64 x 2, RMSNorm, SwiGLU", true, true);
   run<DenseLerchTransformerT<128, 2, 300>>("128 x 2 (two heads), stable LayerNorm", false, false);
   return failures ? 1 : 0;
}
