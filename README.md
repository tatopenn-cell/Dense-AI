# Dense-AI

**L1-Cache Sparse Mixture-of-Experts compressed onto the unit boundary of the Lerch transcendent \(\Phi(z, s, a)\) (C++17, zero external dependencies).**

`Dense-AI` replaces multi-gigabyte static expert weight matrices with analytical spectral modes sampled near the unit boundary (\(ert{}zert{} = 0.96\)) along the critical line \(s = rac{1}{2} + i	au_e\) via Mellin-Barnes contour integration (`src/lerch_phi_native.hpp`, `src/lerch_mellin_barnes.hpp`), combined with Top-2 phase-resonance routing and contractive Kaczmarz online updates for zero-marginal-energy edge learning.

![Lerch-MoE Spectral Orbits and Online Learning Curve](docs/lerch_moe_bench.png)

## Architecture

- **`src/lerch_phi_native.hpp` & `src/lerch_mellin_barnes.hpp`:** Header-only C++17 evaluation of \(\Phi(z, s, a)\) on \(\mathbb{C}^3\) (Boost Software License 1.0).
- **`src/lerch_moe.hpp`:** 8-expert Sparse Top-2 `LerchMoE` (~26.5 KB total memory footprint, fits entirely inside CPU L1 cache) with recurrent dual-timescale complex context state \((z_{	ext{fast}}, z_{	ext{slow}})\), bigram phase coupling, and contractive online adaptation.
- **`examples/book_stream_benchmark.cpp`:** Streaming character-level online training and Top-5 (T = 0.65) autoregressive generation benchmark.

## Measured Results (1 CPU Core, Single-Pass Online Stream)

```text
Clean Prose Stream: 155155 chars | Footprint: 26.539 KB
Online Training Time (whole book, 1 CPU core): 236.656 ms (1.525 us/char)
Cross-Entropy Loss: start=2.868 -> end=2.514 | True Top-1 Acc: 28.767%
Generated (Top-5 T=0.65): "alice was beginning to get inund tionaaanfcrg tho ert cnd traanitedert ano  nd tarf tie tinn tion tionatheu"
```

## Quick Start

```bash
g++ -O3 -march=native -ffast-math -std=c++17 examples/book_stream_benchmark.cpp -o dense_ai_bench
./dense_ai_bench
```

## License

Distributed under the Boost Software License, Version 1.0.
