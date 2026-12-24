# Dense-AI

**L1-Cache Sparse Mixture-of-Experts on the Lerch transcendent $\Phi(z, s, a)$ (C++17, zero external dependencies in core).**

Replaces large weight tables with spectral modes sampled near $|z| = 0.96$ along the Riemann critical line $s = \frac{1}{2} + i\tau_e$ via Mellin–Barnes integration, using Top-2 phase routing, compensated `float32` normalization, and contractive online updates.


![Spectral Orbits](docs/lerch_moe_bench.png)
---

## Mathematical Architecture

### 1. Critical-Line Lerch Spectral Basis & Cubic B-Spline Field

Rather than storing dense feed-forward weight matrices, each expert $e \in \{0, \dots, E-1\}$ evaluates the Lerch transcendent along circular orbits $|z| = 0.96$ on the critical line:

$$
\Phi(z, s, a) = \sum_{k=0}^{\infty} \frac{z^k}{(a+k)^s}, \qquad s_e = \frac{1}{2} + i\tau_e
$$

- **Boundary Mode Projection:** Contour samples are projected onto $K$ complex Fourier harmonics and evaluated in $\mathcal{O}(K)$ via Horner/Clenshaw recurrence on unit phasors $u = x / \sqrt{x^2 + y^2}$.
- **Learnable Critical Frequencies ($\tau_e$):** Pre-sampled across $\tau \in [10, 42]$ and interpolated in $\mathcal{O}(1)$ via `boost::math::interpolators::cardinal_cubic_b_spline`, providing analytical $\frac{\partial \Phi}{\partial \tau}$ gradients during streaming updates.

### 2. Compensated `float32` LayerNorm (`TwoSum`)

Deep stacked blocks in `float32` suffer from catastrophic cancellation in variance estimation. Dense-AI applies shift-and-centering ($x - x_0$) paired with exact error-free `TwoSum` accumulation (Ogita–Rump–Oishi / Shewchuk):

$$
\mathrm{TwoSum}(a, b) \to (s, e) \quad \text{such that} \quad a + b = s + e \text{ exactly in IEEE-754 } \texttt{float32}
$$

### 3. Padua–Leja Bivariate Thinking Stack & Sentence-Boundary Q&A

To fuse heterogeneous lexical relevance ($x_1$) and spectral Lerch resonance ($x_2$) without Runge oscillation, candidate responses are scored across a 4-layer stack of **Padua points** at **Leja heights** $z_h \in \{1, -1, 0, -0.5776\}$:

$$
\mathrm{Pad}_n = \left\{ \left(\cos\frac{j\pi}{n},\, \cos\frac{k\pi}{n+1}\right) : 0 \le j \le n,\; 0 \le k \le n+1,\; j + k \text{ odd} \right\}
$$

---

## Measured Benchmarks (1 CPU Core, Single-Pass Stream)

| Engine Configuration | Vocabulary | Active Footprint | Throughput (1 Core CPU) | Latency / Token |
| :--- | :---: | :---: | :---: | :---: |
| **Char-Level L1 Lerch-MoE** | 33 chars | `26.54 KB` | `680,272 tok/s` | `1.47 µs` |
| **Coupled L1 Complex Lerch Engine** | `200,020` (`o200k_base`) | **`6.46 KB`** | **`2,120,001 tok/s`** | **`471.70 ns`** |
| **Pure Uncoupled L1 Lerch Engine** | `200,020` (`o200k_base`) | **`2.88 KB`** | **`4,584,296 tok/s`** | **`218.14 ns`** |
| **4-Layer Deep (`TwoSum` LN + RoPE + Boost B-Spline)** | `200,020` (`o200k_base`) | L2/L3 resident | `26,894 tok/s` | `37.18 µs` |

---

## Repository Structure

- `src/lerch_phi_native.hpp` — Native C++17 Mellin–Barnes evaluator for $\Phi(z, s, a)$.
- `src/lerch_table_fast.hpp` — Standard-library-only sampler of $\Phi$ on a whole circle $|z| = r$ with one FFT (`direct_circle`), and $\zeta(\tfrac{1}{2} + it)$ by Euler–Maclaurin (`zeta_half_line`).
- `src/rotary_decoder_primitives.hpp` — Standard-library-only primitives of the rotary decoder of Dense-Armor: `rms_norm` (RMSNorm), `rotary_cs` / `apply_rotary_heads` (rotary angles) and `step_static` (causal step against a key/value cache of fixed shape `StaticKVCache`); checked against Dense-Armor in `tests/rotary_decoder_primitives_test.cpp`.
- `src/swiglu.hpp` — The gated feed-forward with the SiLU (SwiGLU, Shazeer 2020) of Dense-Armor, forward and backward.
- `src/matryoshka_loss.hpp` — The Matryoshka Representation Learning loss (Kusupati et al. 2022): one linear head per prefix size of the embedding, forward and backward.
- `src/attention_bottleneck.hpp` — The attention bottleneck fusion layer (Nagrani et al. 2021) of Dense-Armor, forward and backward: two streams exchange information through a few shared tokens.
- `src/simd_dot.hpp` — Dot product with eight independent accumulators (it compiles to vector instructions: SSE2 by default, AVX2 with `-mavx2 -mfma`) and `parallel_for` on `std::thread`; used by the transformer, and by `best_token`, which scores the whole vocabulary on several threads (10.5 ms scalar, 5.4 ms with one thread, 2.5 ms with 8 on the machine of the tests: the weights are 51 MB, so the memory bandwidth is the limit).
- `src/hogwild_trainer.hpp` — Data-parallel training on several streams: the replicas share the embedding and the head (lock-free updates, Hogwild style), keep their other weights private and average them every `sync_every` steps; the learning rate of the averaged weights follows `LrRule::sqrt_k` (the default), `linear` (Goyal et al. 2017, with warmup) or `none`. On the tests (8 logical cores, a cycle of 48 tokens) 4 to 8 replicas give 3.4 to 3.7 times the tokens per second of one; the linear rule is stable only while `k * lr` stays in the stable range of the model (base rate 0.02 up to 8 replicas; at 0.05 it diverged with 4 and 8, which is why the default is `sqrt_k`).
- `src/dense_ai_portable.hpp` — Portability of the headers (`M_PI` is not standard C++).
- `src/boost_lerch_spline.hpp` — $\mathcal{O}(1)$ `cardinal_cubic_b_spline` field and analytical $\partial_\tau \Phi$ jets over $s = \frac{1}{2} + i\tau$.
- `src/dense_lerch_transformer.hpp` — Causal RoPE decoder with `TwoSum` compensated `LayerNorm` and Top-2 Lerch-MoE, of any width and depth: `DenseLerchTransformerT<D, layers, tokens>` (`D` a multiple of 64, the attention has `D / 64` heads); `DenseLerchTransformer` is the one of 64 coordinates, 4 layers and 200020 tokens (25,674,272 trainable parameters; 12,872,992 with `DenseLerchTransformer(true)`, which ties the head to the embedding). `param_count()` gives the count. The training step (`train_step`) uses the exact gradient of the token through the norms, the SwiGLU, the Lerch experts (their input too: the polynomial of the modes in the phase of the pair is differentiated) and the attention (`Wq`, `Wk`, `Wv`, `Wo`; the cache rows of the earlier tokens are constants): `tests/gradient_check_test.cpp` compares it with finite differences (within 3.4% on 5 variants, two heads included); `exact_backward = false` gives the old truncated one, which made `Wo` grow without limit on a real text. Options of the training: `clip_norm` (norm clipping of the signal that goes back), `contraction` (limit of the largest singular value of `Wo` and `Wv`), `weight_decay` (a decay of the embedding and head rows that a step touches; off: at 0.5 and 5 it made the held-out text worse and, at 5, left some experts unused), and in the trainer `cosine` (decay to 10 percent of the rate). `save_weights` writes a file with a header that holds everything the training changes (`w_im`, `tau`, SwiGLU too); `load_weights` also reads the older files. Three options, off by default (the stored weights are trained without them): `use_rms_norm`, `use_swiglu` (a SwiGLU feed-forward after the MoE of every layer, learning rate `swiglu_lr_scale` times the one of `train_step`) and `matryoshka` (the nested loss on the head: the first 16 and 32 coordinates of the 64 are a usable code too).
- `src/dense_sentence_qa.hpp` — Sentence-boundary segmentation, Padua–Leja thinking scorer, and grounded PDF/book Q&A engine.
- `src/dense_daemon.cpp` — Persistent C++17 streaming daemon with `.bin` checkpoint serialization.
- `wasm/` — Browser WebAssembly runtime with WebAudio synthesis and interactive chat UI.

## Tests and build

- `tests/rotary_decoder_primitives_test.cpp` and `tests/dense_armor_layers_test.cpp` compare the primitives with the values of Dense-Armor (`g++ -std=c++17 -O2 tests/<file>.cpp && ./a.out`).
- `tests/gradient_check_test.cpp` checks the exact backward of the transformer against finite differences.
- `tests/hogwild_test.cpp` and `tests/transformer_scale_test.cpp` check the replicas, the tied tables, the parameter count and the weights files (they need Boost.Math headers).
- `tests/wasm_smoke_test.js <folder>` loads a WebAssembly build (`dense_ai.js`, `dense_ai.wasm`, `dense_ai_pretrained.bin`), trains one chunk and generates text.
- `.github/workflows/build_wasm.yml` builds `wasm/dense_ai_wasm.cpp` with Emscripten, runs the tests above and only then replaces `docs/dense_ai.js` and `docs/dense_ai.wasm`.
