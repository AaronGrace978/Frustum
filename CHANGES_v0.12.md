# Frustum_loader v0.12: Qwen4 35B, chunked linear attention, sampling, MTP drafts, saved state

Base: `acbce5c` (v0.11). Target machine: RTX 5060 Ti 16 GB, 32 GB RAM, checkpoints on a Samsung T7.

## New backend: Qwen4-35B-A3B (`qwen4_chat.py`)

Plain-PyTorch port of transformers 5.27 `modeling_qwen4_moe` (text only; no model source imported
or executed). New architecture pieces it implements:

- Hyper-connections: the residual stream is 4 copies of the hidden state; a gated residual mixes
  them into each block's input and adds the block output back per stream. No final norm: the last
  mixer feeds the output head.
- PLE: hashed 2- and 3-gram ids (16 heads, reset after EOS) index a 38 GB n-gram table stored as
  128 row shards. The table stays on the drive; each token reads 16 rows of 256 bytes.
- Gated DeltaNet with separate qkv/z/b/a projections and a sigmoid output gate.
- QSA indexer: it keeps 2,048 tokens as whole groups of 4 plus the unfinished tail. Below 2,048
  tokens that is every earlier token, so the engine uses plain causal attention and caps context at
  2,048 (exact, not an approximation).
- Fused experts: each layer stores its 256 experts in one 3-D tensor. Every expert is a contiguous
  slice, registered as its own catalog range, so the tiered cache streams 6 MiB experts unchanged.
- MTP head: optional speculative decoding (below).

`qwen4_parity.py` checks it against transformers 5.27 on a tiny random model whose checkpoint has
the real layout (fused experts, sharded n-gram table, `mtp.*` names).

## Shared runtime for the Qwen backends (`frustum_runtime.py`)

1. Chunked Gated DeltaNet for prompts: 64-token blocks of matrix products instead of one Python
   step per token (`gated_delta`). Decode keeps the per-step rule. Agrees with the per-step rule to
   1.5e-15 in float64 (`runtime_selftest.py`).
2. Next-layer expert prefetch in decode (`FRUSTUM_NEXT_PREFETCH`, default on): the next layer's
   router on this layer's MoE input guesses the next layer's experts; their reads start early as
   speculative reads (wrong guesses are cancelled or counted as waste by the existing ledger).
3. FP8 expert tier (`FRUSTUM_EXPERT_FP8=1`, default off): experts kept on the GPU as e4m3 with one
   scale per output row, dequantised per use; about twice as many experts per GiB of VRAM. Changes
   outputs slightly (2.6% relative weight error per tensor), hence opt-in.
4. Sampling: temperature, top-k, top-p (`Sampler`); temperature 0 is greedy. Used by every backend
   through ActivatePrime 0.1.8.
5. Hot-expert warm start (`FRUSTUM_WARM_GIB`, opt-in, default 0): per-model usage counts saved in
   `~/.frustum/<model>/hot_experts.json`; loading reads the hottest experts into the tiers first.
6. Saved conversations (`FRUSTUM_SAVED_CHATS`, default 6): after each reply the engine state is saved;
   a later prompt that extends it (after Stop, a model switch or a restart) restores it instead of
   re-reading the whole conversation. About 70 MB per saved chat (the linear-attention states).
7. Qwen4 MTP drafts (`FRUSTUM_QWEN4_MTP=1`): the checkpoint's multi-token-prediction block drafts the
   token after next; the model checks [token, draft] in one pass and keeps the draft only when its
   own sampled token equals it, so output follows the model's distribution exactly. A rejected draft
   is undone with `rollback()` (recurrent, conv and n-gram conv state saved before the last token,
   KV truncated).

## Compatibility fixes

- `qwen_next_chat.py` reads `layer_types` and `rope_parameters` when present (transformers 5 configs).
- `qwen_next_parity.py` saves through `save_pretrained` under transformers 5 (which keeps experts fused
  in memory) so the test checkpoint has the original per-expert layout.

## Verification

- `qwen4_parity.py` f32: logits 5.9e-6 relative to the reference over 90 positions (prefill 70 chunked,
  3 decode steps, saved and restored conversation, 17-token append); MTP draft logits 4.4e-6 against
  transformers' `MtpModel` at all 89 positions; rollback 6.6e-7; greedy decoding with MTP drafts gives
  identical tokens, also with an oracle draft that is right on every other step (12 drafts accepted).
- `qwen4_parity.py --dtype bf16`: engine error vs float32 0.444, reference 0.435; MTP 0.332 vs 0.324.
- `qwen_next_parity.py` f32 1.8e-4 (1.0e-4 with the per-step rule forced: the remaining gap is the tiny
  random model amplifying float32 rounding over 90 tokens); bf16 engine 0.775 vs reference 0.823.
- `runtime_selftest.py`: chunked vs per-step 1.5e-15 (float64), sampler, FP8 rounding 2.6%.

## Measured on the target machine

Qwen3-Next-80B-A3B (163 GB BF16 on the T7), greedy, 253-token prompt, 24 reply tokens, one fresh
process per run, two interleaved rounds (`bench_v012.py`, `v12_logs/run_ab.sh`). The Qwen4 download
was writing to the same drive during these runs, so absolute times are pessimistic; the rounds are
interleaved so each configuration saw the same conditions.

| Configuration | First token (s), r1 / r2 | Decode (s/token), r1 / r2 | Mean decode |
|---|---|---|---|
| v0.11 (`acbce5c`) | 78.97 / 76.22 | 2.100 / 1.916 | 2.01 |
| v0.12, prefetch off | 73.68 / 72.31 | 1.864 / 1.892 | 1.88 |
| v0.12 defaults (prefetch on) | 72.24 / 72.42 | 1.682 / 1.645 | **1.66** |
| v0.12 + FP8 expert tier | 73.65 / 72.49 | 2.008 / 1.946 | 1.98 |
| v0.12 + warm start (682 experts, 6.3 s) | 71.50 | 1.671 | 1.67 |

- All nine runs produced the same 24 token ids, FP8 included.
- Defaults: decode 17% faster than v0.11 (2.01 -> 1.66 s/token, 0.50 -> 0.60 tok/s), first token 7%
  sooner. Next-layer prefetch is most of the decode gain.
- Chunked prefill: the first token is bound by drive reads (about 13,700 expert reads, ~80 GiB, in
  72 s), so removing the per-token Python loop saves only ~5 s here. It matters more for long
  follow-ups whose experts are already cached.
- FP8 and warm start did not pay off on this machine and stay opt-in.
- Saved conversations are not in this table: they replace a full re-prefill (~72 s here) after Stop
  or a model switch with loading ~70 MB of state.
- Qwen4 MTP speedup: not measured yet. Parity shows it is exact.

Qwen4 35B, first live run (ActivatePrime 0.1.8, checkpoint on the T7, sampling T 0.8 / top-p 0.9, MTP off;
`v12_logs/qwen4_first_live_run.txt`): dense 4.3 GiB GPU, experts 6.5 GiB GPU + 15.5 GiB RAM.

| Turn | New / cached tokens | First token | Reply |
|---|---|---|---|
| 1 | 24 / 0 | 32 s (incl. loading) | 20 tokens in 34.9 s, 1.17 tok/s |
| 2 | 43 / 44 | 20 s | 96 tokens in 105.5 s, 1.11 tok/s |
| 3 | 48 / 182 | 20 s | 96 tokens in 108.7 s, 1.08 tok/s |

Coherent replies; about twice Qwen3-Next's decode rate on the same machine (8 experts x 40 layers per
token against 10 x 48, and a smaller checkpoint so the GPU and RAM tiers cover more of it).
