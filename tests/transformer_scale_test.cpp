// Checks the transformer of any width and depth (DenseLerchTransformerT), the weight tying, the count of the parameters and the weights file (version 3 and
// the older one): after a save and a load a model gives the same outputs, with tau, w_im and the SwiGLU matrices included.
#include "../src/hogwild_trainer.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>

using namespace dense_ai;

namespace {
int failures = 0;
void check(bool ok, const char* what) { if (!ok) ++failures; std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); }
const int CYC = 48, NTOK = 400;
std::vector<uint32_t> cycle() { std::vector<uint32_t> s(CYC); for (int i = 0; i < CYC; ++i) s[i] = uint32_t((i * 37 + 11) % NTOK); return s; }
std::vector<uint32_t> negatives() { std::vector<uint32_t> n; for (int i = 0; i < NTOK; ++i) n.push_back(uint32_t(i)); return n; }
template <class M> double train(M& m, int steps, float lr, double* first = nullptr)
{
   const auto seq = cycle(), neg = negatives();
   double f = 0, l = 0; int nf = 0, nl = 0;
   for (int s = 0; s < steps; ++s) {
      const double L = m.train_step(seq[s % CYC], seq[(s + 1) % CYC], lr, neg);
      if (s < 300) { f += L; ++nf; } if (s >= steps - 300) { l += L; ++nl; }
   }
   if (first) *first = f / nf;
   return l / nl;
}
template <class M> bool same_outputs(M& a, M& b, int n = 12)
{
   a.reset_kv(); b.reset_kv();
   const auto seq = cycle();
   for (int s = 0; s < n; ++s) {
      const auto x = a.forward_step(seq[s % CYC]), y = b.forward_step(seq[s % CYC]);
      for (int i = 0; i < M::D_MODEL; ++i) if (x[i] != y[i]) return false;
   }
   return true;
}
long long file_size(const char* p) { std::ifstream f(p, std::ios::binary | std::ios::ate); return f ? (long long)f.tellg() : -1; }
} // namespace

int main()
{
   setvbuf(stdout, nullptr, _IONBF, 0);
   {
      using M = DenseLerchTransformerT<64, 4, 1000>;
      auto a_ = std::make_unique<M>(false); M& a = *a_;
      auto b_ = std::make_unique<M>(true); M& b = *b_;
      check(a.param_count() == 2u * 1000 * 64 + 4u * (4 * 64 * 64 + 8 * (3 * 64 + 1)), "param_count of 64 x 4, 1000 tokens, two tables: 199712");
      check(b.param_count() == 1u * 1000 * 64 + 4u * (4 * 64 * 64 + 8 * (3 * 64 + 1)), "param_count with the tied table: 135712");
      b.use_swiglu = true;
      check(b.param_count() == 135712u + 4u * 3 * 64 * 128, "param_count with SwiGLU adds 98304");
      check(b.W_head_ == b.E_ && a.W_head_ != a.E_ && b.H_own_.empty(), "tied: the head is the embedding, with a single storage");
      using W = DenseLerchTransformerT<128, 2, 500>;
      auto w_ = std::make_unique<W>(true); W& w = *w_;
      check(w.param_count() == 500u * 128 + 2u * (4 * 128 * 128 + 8 * (3 * 128 + 1)), "param_count of 128 x 2, 500 tokens, tied: 201232");
   }
   {
      using M = DenseLerchTransformerT<64, 2, 500>;
      auto a_ = std::make_unique<M>(false); M& a = *a_;
      a.use_swiglu = true;
      const double tau0 = a.layers_[0].experts[0].tau;
      double first = 0;
      const double last = train(a, 600, 0.03f, &first);
      check(std::isfinite(last) && a.layers_[0].experts[0].tau != tau0, "the training changes tau (so that it has to be saved)");
      a.save_weights("dai_test_a.bin");
      auto b_ = std::make_unique<M>(false); M& b = *b_;
      check(b.load_weights("dai_test_a.bin") && b.use_swiglu, "load_weights reads the file of version 3 and takes the flags (SwiGLU) from it");
      check(b.layers_[0].experts[0].tau == a.layers_[0].experts[0].tau && b.layers_[1].experts[3].w_im == a.layers_[1].experts[3].w_im && b.layers_[1].ffn.W2 == a.layers_[1].ffn.W2,
            "tau, w_im and the SwiGLU matrices come back identical");
      a.refresh_jets();   // the jets of a model follow tau every 128 steps; a loaded model builds them from the saved tau
      check(same_outputs(a, b), "the same outputs over 12 steps, to the last bit, after the load");
      auto t_ = std::make_unique<M>(true); M& t = *t_;
      check(!t.load_weights("dai_test_a.bin"), "a tied model refuses the file of an untied one");
      std::remove("dai_test_a.bin");
      auto c_ = std::make_unique<M>(true); M& c = *c_;
      auto d_ = std::make_unique<M>(true); M& d = *d_;
      train(c, 300, 0.03f);
      c.save_weights("dai_test_c.bin");
      auto u_ = std::make_unique<M>(false); M& u = *u_;
      u.save_weights("dai_test_u.bin");
      check(file_size("dai_test_u.bin") - file_size("dai_test_c.bin") == (long long)500 * 64 * 4, "a tied file is shorter by one table (500 rows x 64 x 4 bytes)");
      c.refresh_jets();
      check(d.load_weights("dai_test_c.bin") && same_outputs(c, d), "the tied model: the same outputs after a load");
      std::remove("dai_test_c.bin"); std::remove("dai_test_u.bin");
   }
   {
      using M = DenseLerchTransformerT<64, 4, 500>;
      auto a_ = std::make_unique<M>(false); M& a = *a_;
      train(a, 200, 0.03f);
      {   // the older file: the embedding, the head, the projections and gate, w_re of every expert, without header
         std::ofstream f("dai_test_legacy.bin", std::ios::binary);
         f.write(reinterpret_cast<const char*>(a.E_), std::streamsize(500) * sizeof(M::Vec));
         f.write(reinterpret_cast<const char*>(a.W_head_), std::streamsize(500) * sizeof(M::Vec));
         for (auto& b : a.layers_) {
            f.write(reinterpret_cast<const char*>(&b.Wq), sizeof(b.Wq)); f.write(reinterpret_cast<const char*>(&b.Wk), sizeof(b.Wk));
            f.write(reinterpret_cast<const char*>(&b.Wv), sizeof(b.Wv)); f.write(reinterpret_cast<const char*>(&b.Wo), sizeof(b.Wo));
            for (auto& ex : b.experts) { f.write(reinterpret_cast<const char*>(&ex.gate), sizeof(M::Vec)); f.write(reinterpret_cast<const char*>(&ex.w_re), sizeof(M::Vec)); }
         }
      }
      auto b_ = std::make_unique<M>(false); M& b = *b_;
      check(b.load_weights("dai_test_legacy.bin"), "the older file (no header) is still read by the model of 64 coordinates and 4 layers");
      // the older file has no tau: the jets are those of the initial tau, so compare the tables and the projections
      bool eq = true;
      for (int v = 0; v < 500; ++v) for (int i = 0; i < 64; ++i) if (a.E_[v][i] != b.E_[v][i] || a.W_head_[v][i] != b.W_head_[v][i]) eq = false;
      check(eq && a.layers_[3].Wo[5] == b.layers_[3].Wo[5] && a.layers_[2].experts[1].gate == b.layers_[2].experts[1].gate, "the older file: tables, projections and gates come back identical");
      std::remove("dai_test_legacy.bin");
   }
   {
      using M = DenseLerchTransformerT<128, 3, 500>;
      auto m_ = std::make_unique<M>(true); M& m = *m_;
      double first = 0;
      const double last = train(m, 3000, 0.02f, &first);
      char name[160];
      std::snprintf(name, sizeof name, "128 x 3 tied learns the cycle: loss %.3f -> %.3f", first, last);
      check(std::isfinite(last) && last < 0.4 * first, name);
      using S = DenseLerchTransformerT<128, 3, 500>;
      auto s_ = std::make_unique<S>(true); S& s = *s_;
      s.use_swiglu = true;
      double f2 = 0;
      const double l2 = train(s, 3000, 0.02f, &f2);
      std::snprintf(name, sizeof name, "128 x 3 tied with SwiGLU learns the cycle: loss %.3f -> %.3f", f2, l2);
      check(std::isfinite(l2) && l2 < 0.5 * f2, name);
   }
   {
      using M = DenseLerchTransformerT<64, 4, 500>;
      auto p_ = std::make_unique<M>(false); M& p = *p_;
      HogwildTrainerT<M> tr(p, 2);
      const auto seq = cycle(); std::vector<std::vector<uint32_t>> st(2, seq);
      const auto res = tr.train(st, 600, 0.05f, negatives(), 128, 0);
      check(!res.diverged, "HogwildTrainerT<M> on a model of another size, default rule sqrt(k), lr 0.05: no divergence");
   }
   {
      // SwiGLU::backward_sgd is the same as backward followed by the step W -= lr gW, in one pass
      SwiGLU a(48, 96), b(48, 96);
      for (size_t i = 0; i < a.W.size(); ++i) { a.W[i] = b.W[i] = float(0.2 * std::sin(0.01 * i + 1.0)); a.V[i] = b.V[i] = float(0.2 * std::cos(0.013 * i)); }
      for (size_t i = 0; i < a.W2.size(); ++i) a.W2[i] = b.W2[i] = float(0.15 * std::sin(0.017 * i + 0.5));
      std::vector<float> x(48), g(48), da(48), db(48), y(48);
      for (int i = 0; i < 48; ++i) { x[i] = float(std::sin(0.3 * i)); g[i] = float(std::cos(0.7 * i)); }
      a.forward(x.data(), y.data()); b.forward(x.data(), y.data());
      a.backward(g.data(), da.data());
      const float lr = 0.01f;
      for (size_t i = 0; i < a.W.size(); ++i) { a.W[i] -= lr * a.gW[i]; a.V[i] -= lr * a.gV[i]; }
      for (size_t i = 0; i < a.W2.size(); ++i) a.W2[i] -= lr * a.gW2[i];
      b.backward_sgd(g.data(), db.data(), lr);
      double w = 0.0;
      for (int i = 0; i < 48; ++i) w = std::max(w, double(std::fabs(da[i] - db[i])));
      for (size_t i = 0; i < a.W.size(); ++i) w = std::max({w, double(std::fabs(a.W[i] - b.W[i])), double(std::fabs(a.V[i] - b.V[i]))});
      for (size_t i = 0; i < a.W2.size(); ++i) w = std::max(w, double(std::fabs(a.W2[i] - b.W2[i])));
      char name[120];
      std::snprintf(name, sizeof name, "SwiGLU backward_sgd equals backward plus the step: worst difference %.1e (limit 1e-6)", w);
      check(w < 1e-6, name);
   }
   return failures ? 1 : 0;
}
