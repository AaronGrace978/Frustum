# Frustum 0.15 • Predictive expert reads

During single-token Qwen decode, Frustum applies the next layer's router early to overlap likely drive reads with computation. A wrong prediction can take bandwidth away from real demand. The optional gate learns when to hold back. It does not change expert selection, precision or the required weights.

## Try it

Set these variables in PowerShell before launching Qwen3-Next, Qwen4 or the local server.

    $env:FRUSTUM_NEXT_PREFETCH = '1'
    $env:FRUSTUM_PREFETCH_GATE = '1'

Set the second variable to 0 for the existing default. Setting the first to 0 disables both. The RAM admission option FRUSTUM_ADAPTIVE is independent. No change to DeepSeek prediction.

Each destination layer and top-k rank tracks up to eight recent predictions for experts missing from the compute, RAM, in-flight and optional FP8 tiers. The first four observations are exploratory. Later guesses are skipped when misses minus hits exceeds 1.645 times the square root of the sample count. This corresponds to a one-sided Wilson upper bound below half. Adjacent decisions are correlated, so this is a heuristic. Skipped guesses still get scored against the actual router. A rank can recover without issuing trial reads. History is in memory only.

With the optional FP8 tier, Frustum also avoids queuing full-precision copies for experts already available in FP8. If a copy is evicted before use, normal demand loading still applies.

## Run a hardware comparison

    python bench_v013.py --engine qwen-next --model PATH --prefetch --runs 3 --tokens 48

Use qwen4 for the other backend. Add --dry-run to preview. Three repetitions rotate default prefetch, disabled prefetch and gated prefetch through all positions in nine fresh processes. The comparison holds RAM policy at LRU and disables packed routing, FP8, warm start and MTP. The OS cache is not purged. Reports under bench_runs include token agreement, median decode times and speculative read counters. Treat a token mismatch, changing memory budgets or short completions as reasons to inspect the raw runs. Benchmark files contain text.

Qwen CLI evidence and authenticated GET /frustum/stats expose speculative and prefetch_gate counters. The latter counts predictions evaluated, allowed and skipped, including skipped_hits that later required demand access. The speculative ledger counts actual requests, distinguishing adopted, cancelled and wasted reads. Reader bytes measure application traffic, not physical drive bytes.

## CPU evidence

[Raw results](v15_logs/prefetch_cpu.json) from three seeds, 64 forced single-token inputs per untrained Qwen3-Next model, eight layers, three of 64 experts selected per layer, seven compute-cache slots on CPU, no RAM tier and two I/O threads. Each configuration starts with a fresh engine. All logits were exactly equal across modes within each seed.

| Across three seeds | Off | Default | Gated |
|---|---:|---:|---:|
| Demand misses | 4608 | 4608 | 4608 |
| Useful early reads | 0 | 2207 | 2111 |
| Wasted early reads | 0 | 1824 | 1654 |
| Cancelled before starting | 0 | 1 | 4 |
| Reader bytes | 116463552 | 161290176 | 157112256 |

Gating prevented 170 wasted reads while giving up 96 useful early reads. Disabling prediction read the fewest bytes. Whether early reads repay their cost depends on how much work overlaps on real hardware. Keep defaults until measured. Cancellation counts can vary with thread scheduling.

With the optional Transformers 5.27 and safetensors dependencies installed, run:

    python prefetch_smoke.py --seed 0
    python prefetch_smoke.py --seed 1
    python prefetch_smoke.py --seed 2
    python -m unittest test_prefetch

The short reference tests with gating enabled suppressed no guesses. Both Qwen backends passed their FP32 and BF16 checks. FP32 top-token agreement with Transformers was 100%. BF16 agreement was 76.7% for Qwen3-Next and 91.1% for Qwen4. Those tests use a relative error tolerance, not exact BF16 agreement. No full-checkpoint or GPU speed claim follows from these fixtures.
