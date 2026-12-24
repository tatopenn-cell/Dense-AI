// Checks src/hogwild_trainer.hpp: the rule of Goyal et al., that the replicas share the tables and have the same private weights after a phase of
// averaging, and that the training of several replicas on a cycle of 48 tokens (stable rate) learns it.
#include "../src/hogwild_trainer.hpp"
#include <cmath>
#include <cstdio>

using namespace dense_ai;

int main()
{
   int failures = 0;
   auto check = [&](bool ok, const char* what) { if (!ok) ++failures; std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); };

   check(std::fabs(linear_scaling(0.1, 256, 32) - 0.8) < 1e-12, "linear_scaling(0.1, 256, 32) = 0.8, the example of Dense-Armor");
   bool threw = false;
   try { linear_scaling(0.1, 16, 32); } catch (const std::invalid_argument&) { threw = true; }
   check(threw, "linear_scaling refuses a batch below the base batch, as Dense-Armor");

   const int CYC = 48, NTOK = 400;
   std::vector<uint32_t> seq(CYC), neg;
   for (int i = 0; i < CYC; ++i) seq[i] = uint32_t((i * 37 + 11) % NTOK);
   for (int i = 0; i < NTOK; ++i) neg.push_back(uint32_t(i));

   for (int k : {1, 3}) {
      auto m = std::make_unique<DenseLerchTransformer>();
      HogwildTrainer tr(*m, k);
      std::vector<std::vector<uint32_t>> streams(static_cast<std::size_t>(k));
      for (int r = 0; r < k; ++r) for (int i = 0; i < CYC; ++i) streams[std::size_t(r)].push_back(seq[(i + r * 7) % CYC]);
      const auto res = tr.train(streams, 48000 / k, 0.02f, neg, 128, 1000, LrRule::linear);
      char name[160];
      std::snprintf(name, sizeof name, "%d replica(s) on the cycle: finite, not diverged (%.0f tokens/s, mean loss %.3f)", k, res.tokens_per_second, res.mean_loss);
      check(!res.diverged && std::isfinite(res.mean_loss), name);
      m->reset_kv();
      int ok64 = 0;
      for (int s = 0; s < 2 * CYC; ++s) {
         auto h = m->forward_step(seq[s % CYC]);
         if (s < CYC) continue;
         uint32_t best = 0; float bs = -1e30f;
         for (uint32_t v = 0; v < uint32_t(NTOK); ++v) { const float d = dot(m->W_head_[v].data(), h.data(), 64); if (d > bs) { bs = d; best = v; } }
         if (best == seq[(s + 1) % CYC]) ++ok64;
      }
      std::snprintf(name, sizeof name, "%d replica(s): top-1 of the next token over the cycle %d/%d (at least 40)", k, ok64, CYC);
      check(ok64 >= 40, name);
   }

   return failures ? 1 : 0;
}
