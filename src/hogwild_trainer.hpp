// Copyright Salvatore Pennacchio 2026.
// Data-parallel training of the transformer on several streams of tokens, in the manner of Hogwild (lock-free updates of the shared rows):
//   - the embedding and the head (the two tables of 200020 rows, 51 MB each) are shared by all the replicas and updated without locks: the rows that
//     two streams touch at the same moment are few, and a lost update of one row is not a failure of the training;
//   - the other weights (projections, experts, SwiGLU) are private to each replica and are averaged over the replicas every `sync_every` steps;
//   - the learning rate of the averaged weights follows sqrt(k) by default, or the linear scaling rule of Goyal et al. 2017 (Section 2.1, page 2: when the minibatch is multiplied by k, multiply the
//     learning rate by k) with its linear warmup (Section 2.2, page 3), as dense_armor/core/deep/neural/training/data_parallel.py. The averaged weights get
//     the scaled rate; the rows of the shared tables, which every replica updates on its own and which are summed, keep the rate of one replica
//     (train_step(..., shared_scale = 1 / scale)).
// The updates of the shared rows are plain float writes from several threads, so formally a data race; on the usual hardware a float is written whole.
#ifndef DENSE_AI_HOGWILD_TRAINER_HPP
#define DENSE_AI_HOGWILD_TRAINER_HPP

#include "dense_lerch_transformer.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace dense_ai {

// The rule of Goyal et al. 2017, as in Dense-Armor (training/data_parallel.py): lr * batch / base_batch.
inline double linear_scaling(double lr, int batch, int base_batch)
{
   if (lr <= 0.0) throw std::invalid_argument("lr must be positive");
   if (base_batch <= 0) throw std::invalid_argument("base_batch must be positive");
   if (batch < base_batch) throw std::invalid_argument("batch is below base_batch: the rule scales up, not down");
   return lr * double(batch) / double(base_batch);
}

// Cosine annealing: 1 at the start, 0.1 at the end (a decay to 10 percent of the initial rate): 0.1 + 0.9 (1 + cos(pi t / T)) / 2.
inline double cosine_decay(double t, double total, double floor_fraction = 0.1)
{
   if (total <= 0.0) return 1.0;
   const double x = std::min(1.0, std::max(0.0, t / total));
   return floor_fraction + (1.0 - floor_fraction) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * x));
}

// How the learning rate of the averaged weights grows with the number of replicas k: none (lr), sqrt (lr sqrt(k), the default) or linear (lr k, Goyal et al.:
// it diverged with 4 and 8 replicas at a base rate of 0.05, and worked at 0.02).
enum class LrRule { none, sqrt_k, linear };

template <class Model>
class HogwildTrainerT {
public:
   struct Result { double mean_loss = 0.0; double seconds = 0.0; double tokens_per_second = 0.0; long long tokens = 0; bool diverged = false; long long clipped = 0; };

   // primary: the model that keeps the tables and the final weights; k: the number of replicas (the primary is one of them)
   HogwildTrainerT(Model& primary, int k)
   {
      if (k < 1) throw std::invalid_argument("at least one replica");
      replicas_.push_back(&primary);
      for (int r = 1; r < k; ++r) { owned_.push_back(std::make_unique<Model>(primary, 1000u + unsigned(r))); replicas_.push_back(owned_.back().get()); }
      cursor_.assign(std::size_t(k), 0);
   }

   int replicas() const { return int(replicas_.size()); }

   // streams[r] is the stream of replica r (each of at least two tokens); every replica makes `steps` steps (one token each), in phases of sync_every steps,
   // after which the private weights are averaged. warmup_steps: the steps over which the rate grows from lr to k lr (0: no warmup).
   Result train(const std::vector<std::vector<uint32_t>>& streams, int steps, float lr, const std::vector<uint32_t>& neg_table, int sync_every = 256,
                int warmup_steps = 0, LrRule rule = LrRule::sqrt_k, bool cosine = false, float clip_norm = 0.0f, float contraction = 0.0f, float weight_decay = 0.0f)
   {
      const int k = replicas();
      if (int(streams.size()) != k) throw std::invalid_argument("one stream per replica");
      for (const auto& s : streams) if (s.size() < 2) throw std::invalid_argument("a stream needs two tokens");
      Result res;
      for (auto* m : replicas_) { m->clip_norm = clip_norm; m->contraction = contraction; m->weight_decay = weight_decay; m->clipped = 0; }
      std::vector<double> loss(std::size_t(k), 0.0);
      const auto t0 = std::chrono::steady_clock::now();
      int done = 0;
      while (done < steps) {
         const int phase = std::min(sync_every, steps - done);
         // the scale of the rate at the beginning of the phase: 1 at the first step, k after the warmup
         double scale = 1.0;
         if (rule != LrRule::none && k > 1) {
            const double target = rule == LrRule::linear ? linear_scaling(1.0, k, 1) : std::sqrt(double(k));
            scale = warmup_steps > 0 ? 1.0 + (target - 1.0) * std::min(1.0, double(done) / double(warmup_steps)) : target;
         }
         // cosine annealing: the rate falls from lr to 10 percent of lr over the steps (the shared rows follow it too)
         const double decay = cosine ? cosine_decay(double(done), double(steps)) : 1.0;
         const float lr_dense = float(lr * scale * decay), shared = float(1.0 / scale);
         std::vector<std::thread> pool;
         for (int r = 1; r < k; ++r) pool.emplace_back([&, r] { run(r, streams[std::size_t(r)], phase, lr_dense, neg_table, shared, loss[std::size_t(r)]); });
         run(0, streams[0], phase, lr_dense, neg_table, shared, loss[0]);
         for (auto& th : pool) th.join();
         if (failed_.load()) { res.diverged = true; break; }
         if (k > 1) average();
         done += phase;
      }
      res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      for (auto* m : replicas_) res.clipped += m->clipped;
      for (double l : loss) res.mean_loss += l;
      res.tokens = (long long)done * k;
      res.mean_loss = res.tokens > 0 ? res.mean_loss / double(res.tokens) : 0.0;
      res.tokens_per_second = double(res.tokens) / res.seconds;
      return res;
   }

private:
   std::vector<Model*> replicas_;
   std::vector<std::unique_ptr<Model>> owned_;
   std::vector<std::size_t> cursor_;
   std::atomic<bool> failed_{false};

   void run(int r, const std::vector<uint32_t>& s, int n, float lr, const std::vector<uint32_t>& neg, float shared, double& loss_sum)
   {
      auto& m = *replicas_[std::size_t(r)];
      double acc = 0.0;
      std::size_t& c = cursor_[std::size_t(r)];
      try {
         for (int i = 0; i < n; ++i) {
            const double l = m.train_step(s[c % s.size()], s[(c + 1) % s.size()], lr, neg, shared);
            if (!std::isfinite(l)) { failed_ = true; break; }
            acc += l;
            ++c;
         }
      } catch (const std::exception&) { failed_ = true; }   // a NaN reaches the spline of the experts as an exception: the run has diverged
      loss_sum += acc;
   }

   // the mean of the private weights over the replicas, written back into every replica
   void average()
   {
      const int k = replicas();
      std::vector<std::vector<float*>> ptrs;
      std::vector<std::vector<std::size_t>> lens;
      std::vector<std::vector<double*>> taus;
      ptrs.resize(std::size_t(k)); lens.resize(std::size_t(k)); taus.resize(std::size_t(k));
      for (int r = 0; r < k; ++r)
         replicas_[std::size_t(r)]->for_each_param([&](float* p, std::size_t n) { ptrs[std::size_t(r)].push_back(p); lens[std::size_t(r)].push_back(n); },
                                                   [&](double* t) { taus[std::size_t(r)].push_back(t); });
      for (std::size_t a = 0; a < ptrs[0].size(); ++a)
         for (std::size_t i = 0; i < lens[0][a]; ++i) {
            double s = 0.0;
            for (int r = 0; r < k; ++r) s += ptrs[std::size_t(r)][a][i];
            const float mean = float(s / k);
            for (int r = 0; r < k; ++r) ptrs[std::size_t(r)][a][i] = mean;
         }
      for (std::size_t a = 0; a < taus[0].size(); ++a) {
         double s = 0.0;
         for (int r = 0; r < k; ++r) s += *taus[std::size_t(r)][a];
         for (int r = 0; r < k; ++r) *taus[std::size_t(r)][a] = s / k;
      }
      for (auto* m : replicas_) m->refresh_jets();
   }
};

using HogwildTrainer = HogwildTrainerT<DenseLerchTransformer>;

} // namespace dense_ai
#endif
