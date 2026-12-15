# Frustum 0.14 • Local chat API and adaptive RAM caching

## Connect a desktop client

Use a local Qwen3-Next-80B-A3B-Instruct or Qwen4-35B-A3B checkpoint, the matching tokenizer and a CUDA build of PyTorch. From a checkout with your Python environment activated, run in PowerShell:

    python -m pip install .
    $env:FRUSTUM_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
    $env:FRUSTUM_ADAPTIVE = '1'
    frustum-serve --engine qwen-next --model 'G:\Models\Qwen3-Next-80B-A3B-Instruct'

For Qwen4, substitute `--engine qwen4 --model 'G:\Models\Qwen4-35B-A3B'`. Omit the adaptive setting to keep the default LRU policy. You can set `--port`, `--host-gib` and `--context`. The server caps prompt plus completion at 2,048 tokens or the smaller configured limit. Model weights and the NVIDIA runtime are separate downloads.

The client needs the same key. For two separate shells, load the same random secret from your password manager in both. For a quick test, start the server in a child terminal that inherits the environment, or run the example from a client configured with the same secret.

| Client setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8765/v1` |
| API key | The local value of `FRUSTUM_API_KEY` |
| Model | `qwen-next` or `qwen4`, matching the server |
| Timeout | Allow several minutes for large prompts and slow drives |

Example with the optional `openai` Python package. The explicit base URL sends requests to this machine.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1",
                api_key=os.environ["FRUSTUM_API_KEY"], timeout=600, max_retries=0)
name = client.models.list().data[0].id
with client.chat.completions.create(
    model=name, messages=[{"role": "user", "content": "What makes a good test?"}],
    max_tokens=64, temperature=0, stream=True,
) as stream:
    for chunk in stream:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Inspect cache behavior between requests with PowerShell:

    $headers = @{Authorization = "Bearer $env:FRUSTUM_API_KEY"}
    Invoke-RestMethod http://127.0.0.1:8765/frustum/stats -Headers $headers | ConvertTo-Json -Depth 6

### Scope and privacy

- The listener binds only to IPv4 loopback. It requires a bearer key for model discovery, chat and stats. This single-user preview uses Python's standard HTTP server. Keep it off public networks. It has no TLS, rate limiting, tenant isolation or production service guarantees.
- `GET /v1/models` and `POST /v1/chat/completions` implement a text-only subset. Use system, user and assistant strings. Supported options include stream, temperature, top_p, seed and either max_tokens or max_completion_tokens. Defaults are greedy decoding and 128 output tokens. Tools, multimodal inputs, structured outputs and the Responses API are unsupported.
- One generation at a time. Overlap returns HTTP 429. Send conversation history on each request. The service resets recurrent and attention state after each request. It does not call snapshot saving or log prompts. The in-memory expert cache and aggregate statistics persist until shutdown. Client software may keep its own history.
- The authenticated `GET /frustum/stats` endpoint returns aggregate cache counters while idle. Reader bytes include speculative reads and can differ from physical SSD traffic.

## How adaptive caching works

`FRUSTUM_ADAPTIVE=1` takes precedence over `FRUSTUM_COVERAGE` for shared caches using default RAM LRU. It starts with LRU. A second policy tracks only keys, sizes and eviction metadata. Both use the current GPU contents and observed demand order. Every four passes, at the start of the next pass, Frustum changes policies if the alternative missed at least 5% fewer bytes across at least 32 eligible GPU misses. A pass can be a prompt or a decode step. The thresholds are experimental.

After each window both policies start again from the real RAM contents. Switching keeps existing weight buffers and recency order. A RAM budget reduction restarts the comparison. The alternative never initiates reads or uploads. It costs CPU time and metadata. Its estimates exclude speculative I/O, timing and changes to future execution order. Cache-dependent Qwen accumulation order can affect rounding. Compare tokens before relying on speed measurements.

### Measurements and reproduction

    frustum-replay --synthetic 0 --gpu 128 --host 256
    python bench_v013.py --engine qwen-next --model PATH --adaptive --runs 3 --tokens 48

Replay reports all policies. Hardware comparisons rotate LRU, coverage and adaptive in fresh processes. Three repetitions launch nine processes. Substitute `deepseek` or `qwen4` as appropriate. Add `--dry-run` to preview the schedule. Check `bench_runs/<timestamp>/report.json` for matching tokens, changed budgets, switches, first-token latency and paired decode times. Raw benchmark output contains model inputs and replies.

| CPU workload | Default demand reads | Adaptive demand reads |
|---|---:|---:|
| Synthetic seed 0, 64 passes, 128 GPU / 256 RAM slots | 5551 | 3225 |
| Tiny Qwen3-Next FP32 | 152 | 128 |
| Tiny Qwen3-Next BF16 | 164 | 140 |
| Tiny Qwen4 FP32 | 1676 | 1085 |
| Tiny Qwen4 BF16 | 1777 | 1066 |

The synthetic workload had one switch. Fixed coverage scored 3191 reads there. The bundled two-pass DeepSeek trace ends before an adaptive decision can be made. The Qwen rows compare the v0.13 default tests with adaptive enabled, packed routes off, seed 0, torch 2.15.0+cpu and Transformers 5.27.0. They count the entire test including extra Qwen4 rollback and draft checks. Top-token agreement with Transformers remained 100% for FP32 and 76.7% / 91.1% for BF16 respectively. BF16 passes a relative-error check, not exact parity. Full checkpoints, GPU throughput and commercial workloads remain unverified.

### Developer checks

    python -m unittest selftest selftest_v07 test_coverage_policy test_v013 test_adaptive test_serve
    python runtime_selftest.py
    python sdk_smoke.py

The optional SDK smoke test additionally uses openai, transformers and safetensors. It builds a tiny random CPU checkpoint in a temporary directory, binds an ephemeral loopback port and checks discovery, single-response chat, streaming and state cleanup. It does not download model weights.
