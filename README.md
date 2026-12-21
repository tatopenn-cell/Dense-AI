# Dense-AI

**L1-Cache Sparse Mixture-of-Experts on the Lerch transcendent Φ(z, s, a) (C++17, zero external dependencies).**

Replaces large weight tables with spectral modes sampled near \(\vert{}z\vert{} = 0.96\) along \(s = \frac{1}{2} + i\tau_e\) via Mellin-Barnes integration, using Top-2 phase routing and contractive online updates.

![Spectral Orbits](docs/lerch_moe_bench.png)

## Benchmark (1 CPU Core, Single-Pass Stream)

```text
Clean Prose Stream: 155155 chars | Footprint: 26.539 KB
Online Training Time (whole book, 1 CPU core): 228.027 ms (1.470 us/char)
Cross-Entropy Loss: start=2.868 -> end=2.514 | True Top-1 Acc: 28.767%
Generated (Top-5 T=0.65): "alice was beginning to get inund tionaaanfcrg tho ert cnd traanitedert ano  nd tarf tie tinn tion tionatheu"
```
