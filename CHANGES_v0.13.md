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
