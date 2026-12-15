# Frustum 0.13 | Measuring how many SSD reads you can avoid

A 16 GB GPU and 32 GB of system memory can hold fewer distinct experts than their combined capacity suggests. An expert can have a copy in both places. Evicting the only copy of a different expert can force another trip to the drive.

## Experiment on your machine

Install the wheel or run `pip install .` after installing the appropriate PyTorch build. Try the bundled DeepSeek routing profile without weights or CUDA.

    frustum-replay --trace decode_profile_results.json --gpu 96 --host 128
    frustum-replay --trace decode_profile_results.json --gpu 128 --host 256
    frustum-replay --synthetic 0 --gpu 128 --host 256

Slots count equal-size routed experts after reserving shared and dense weights. The two bundled profile files cover the same short routing sequence. These are simulations with chosen budgets, not new hardware runs. GPU replacement is LRU here.

| Source | GPU / RAM slots | Requests | Pooled minimum | RAM LRU | RAM LFU | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Saved profile, 2 passes | 96 / 128 | 480 | 361 | 480 | 434 | 417 |
| Same profile | 128 / 256 | 480 | 361 | **361** | 389 | 373 |
| Same profile | 256 / 512 | 480 | 361 | 361 | 361 | 361 |
| Synthetic seed 0, 64 passes | 128 / 256 | 8192 | 2232 | 5551 | 3341 | 3191 |

Columns after requests count demand reads including cold misses. The first row contains 361 distinct keys. Coverage cuts repeat reads from 119 to 56. In the second row LRU already reaches the floor and coverage adds 12 reads. Keep the default unless representative traces and timed runs show a benefit. Synthetic routing has a deliberately popular subset plus a long tail. It cannot predict the behavior of a particular checkpoint.

## Method

- The optional RAM policy ranks each expert by its exponentially decayed pass count. Multiply by 0.5 when a GPU copy exists, including a new arrival about to be uploaded. The factor is a heuristic. Break ties by evicting the most recently used entry to account for cyclic layer order. Current-layer protection still applies.
- A heap stores lower bounds on these scores. Promotion starts a new discounted entry. Loss of the GPU copy and further demand can only increase its normalized score, so stale entries need refreshing only when they reach the minimum. Periodic rebuilds bound stale metadata. No device-to-host weight transfers are added.
- The offline floor uses Belady's farthest-next-use rule with one pooled cache, cold start, equal slots and mandatory insertion. This relaxes duplicate storage and layer protection. Only the floor sees future requests. The gap includes losses due to tier constraints as well as prediction errors.
- Replay excludes prefill, speculation, spill, changing memory pressure and timing. It uses sorted expert IDs within layers. The tool assumes the same-size routed experts of the DeepSeek trace format. It omits shared experts. Recent evidence with pinned shared weights supplies GPU policy and final budgets automatically. Use explicit slot counts for older evidence.

## Validate before deployment

Capture a representative DeepSeek prompt using PowerShell. Evidence contains the prompt, response and token IDs. Keep it private.

    $env:FRUSTUM_COVERAGE = '0'
    frustum-chat --prompt "Explain how a heat pump works." --max-new-tokens 96 --temperature 0 --trace-routing --evidence baseline.json
    frustum-replay --trace baseline.json
    $env:FRUSTUM_COVERAGE = '1'
    frustum-chat --prompt "Explain how a heat pump works." --max-new-tokens 96 --temperature 0 --trace-routing --evidence candidate.json
    $env:FRUSTUM_COVERAGE = '0'

Use fresh evidence filenames. Alternate configurations over multiple runs. Compare token IDs, first-token time, median decode seconds/token, physical bytes read and peak memory. The switch affects shared expert caches configured with RAM LRU, including Qwen. It leaves GPU policy, precision and routing intact. With no RAM tier it cannot help.

## Installation and data retention

The 0.13 wheel includes the I/O ledger, OS cache, spill, Qwen runtime and replay modules. Qwen can probe available RAM without importing the optional GGUF backend. Entry points include `frustum-chat`, `frustum-inspect`, `frustum-qwen-next`, `frustum-qwen4` and `frustum-replay`.

Qwen runtime snapshot save/restore is disabled by default. Set `FRUSTUM_SAVED_CHATS=6` to resume the prior behavior. Snapshot files include recoverable token IDs and model state. Hot-expert statistics are written only when requested with `FRUSTUM_SAVE_HOT=1` or a positive `FRUSTUM_WARM_GIB` unless explicitly disabled. Existing state under `FRUSTUM_STATE_DIR` (default `~/.frustum`) remains on disk. These controls do not govern app history, logs or explicit evidence files.

CPU checks from the checkout:

    python -m unittest selftest selftest_v07 test_coverage_policy
    python runtime_selftest.py

The tests compare the offline floor to exhaustive eviction, heap selection to a full scan, and both GPU replacement policies to a threaded CPU fixture that checks expert bytes, reads and uploads. GPU speed and full-checkpoint correctness still need independent validation.

## Paired hardware benchmark

Run one of these commands from a checkout with your own model path. Use `--dry-run` to see the process count before committing GPU time.

    python bench_v013.py --engine deepseek --model PATH --runs 4 --tokens 48
    python bench_v013.py --engine qwen-next --model PATH --runs 4 --tokens 48
    python bench_v013.py --engine qwen4 --model PATH --runs 4 --tokens 48

DeepSeek compares default and coverage. Qwen compares default, coverage, packed routes and both. Each run starts in a fresh process. Four repetitions rotate each Qwen configuration through every position. OS file caches are not purged. The Qwen benchmark uses the same lighthouse prompt as v0.12. These commands can take a long time on an external SSD.

Inspect `bench_runs/<timestamp>/report.json`. The report includes median first-token time after loading, seconds per decode token, demand reads, expert reader bytes and peak reserved VRAM. Reader bytes include speculative work and can differ from device traffic. Positive paired reduction means faster decode. The tool suppresses percentages on different or empty token sequences and exits unsuccessfully. Check the budget warnings and per-run values before interpreting small differences. Keep raw evidence private.

### Packed Qwen routing

`FRUSTUM_PACKED_ROUTES=1` reuses the selected expert IDs that already crossed to the CPU for cache lookup. A single token needs only the rank of each selected expert. On longer inputs a single flat index tensor maps rows and mixture coefficients into expert order. This removes a dynamic-size `torch.where` per active expert. It preserves the order used by the current cache. Changing the cache itself can change floating-point summation order. Both experiments default off pending GPU measurements.

### Reference checks

Tiny random checkpoints on CPU, seed 0, torch 2.15.0+cpu and Transformers 5.27.0. Each forward comparison covers 90 positions. Reads cover the entire test, including Qwen4's extra rollback and draft checks. Counts are demand misses from the cache, not measured physical SSD reads.

| Model | Type | Default reads | Both enabled | Top-token agreement with Transformers, both configurations |
|---|---|---:|---:|---:|
| Qwen3-Next | FP32 | 152 | 118 | 100% |
| Qwen3-Next | BF16 | 164 | 120 | 76.7% |
| Qwen4 | FP32 | 1676 | 1097 | 100% |
| Qwen4 | BF16 | 1777 | 1069 | 91.1% |

The BF16 tests compare error against a float32 evaluation of the same rounded weights and allow 20% above the reference's own error. Passing that check does not establish token equivalence. These small random models do not measure production quality or latency.

To reproduce, run each parity script with both switches at 0 and again at 1. They enable saved state in a temporary directory to check restore behavior.

    python qwen_next_parity.py
    python qwen_next_parity.py --dtype bf16
    python qwen4_parity.py
    python qwen4_parity.py --dtype bf16
    python -m unittest test_v013
