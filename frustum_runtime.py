"""Shared engine features for the Qwen backends (qwen_next_chat, qwen4_chat), Frustum_loader v0.12.

1. gated_delta: Gated DeltaNet linear attention for many tokens at once, chunked (64 positions per
   block, a few matrix products each) instead of one Python step per token. Same maths as
   transformers' torch_chunk_gated_delta_rule; single tokens (decode) keep the exact per-step rule.
2. Next-layer expert prefetch (decode): the next layer's router applied to this layer's MoE input
   guesses the next layer's experts; their drive reads start while this layer computes. Uses the
   cache's speculative reads, so a wrong guess is cancelled or counted as waste. FRUSTUM_NEXT_PREFETCH.
3. FP8 expert tier (opt-in, FRUSTUM_EXPERT_FP8=1): experts kept on the GPU as float8 e4m3 with one
   scale per output row, dequantised per use. About twice as many experts fit in the same VRAM.
   Off by default: on Qwen3-Next from the T7 it did not cut drive reads enough to pay for the
   quantise/dequantise work (1.98 vs 1.66 s/token), and it is not bit-identical.
4. Sampler: temperature, top-k, top-p; temperature 0 is greedy (argmax).
5. Hot-expert warm start: usage counts are saved per model; loading reads the hottest experts into
   the GPU and RAM tiers before the first prompt. Opt-in, FRUSTUM_WARM_GIB (default 0): measured on
   Qwen3-Next it cost 6.3 s of loading to save about 1 s of first-token time.
6. Saved conversations: the engine state (token ids, KV, conv and recurrent state) is saved after a
   reply and restored when a later prompt extends it, e.g. after Stop or a model switch.
   FRUSTUM_SAVED_CHATS (default 0, positive values enable). State lives in FRUSTUM_STATE_DIR (default ~/.frustum).
"""
from collections import Counter, OrderedDict, deque
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

GIB = 2**30
FP8 = getattr(torch, 'float8_e4m3fn', None)


def flag(name, default):
    value = os.environ.get(name)
    return default if value in (None, '') else value.strip().lower() not in ('0', 'false', 'off', 'no')


def state_dir():
    return Path(os.environ.get('FRUSTUM_STATE_DIR') or Path.home() / '.frustum')


# ---- 1. Gated DeltaNet ----
def gated_delta(q, k, v, log_decay, beta, state, chunk=64, keep_before_last=False):
    """q, k (T, H, dk) and v (T, H, dv) float32, already l2-normalised (q also scaled by dk**-0.5);
    log_decay, beta (T, H) float32; state (H, dk, dv) float32 or None.
    Returns out (T, H, dv), the final state, and (keep_before_last) the state before the last token."""
    T, H, dk = k.shape
    if state is None:
        state = q.new_zeros(H, dk, v.shape[-1])
    if T == 1 or keep_before_last or T < 8:
        return _recurrent(q, k, v, log_decay.exp(), beta, state, keep_before_last)
    out, state = _chunked(q, k, v, log_decay, beta, state, chunk)
    return out, state, None


def _recurrent(q, k, v, decay, beta, state, keep_before_last):
    out = torch.empty(v.shape, device=v.device, dtype=torch.float32)
    before = None
    for t in range(q.shape[0]):
        if keep_before_last and t == q.shape[0] - 1:
            before = state
        state = state * decay[t][:, None, None]
        remembered = torch.einsum('hk,hkv->hv', k[t], state)
        delta = (v[t] - remembered) * beta[t][:, None]
        state = state + k[t][:, :, None] * delta[:, None, :]
        out[t] = torch.einsum('hk,hkv->hv', q[t], state)
    return out, state, before


def _chunked(q, k, v, g, beta, state, chunk):
    T = q.shape[0]
    q, k, v = (x.transpose(0, 1) for x in (q, k, v))  # (H, T, d)
    g, beta = g.t(), beta.t()                          # (H, T)
    pad = (-T) % chunk
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))
    H, n = q.shape[0], q.shape[1] // chunk
    v_beta, k_beta = v * beta[..., None], k * beta[..., None]
    q, k, k_beta, v_beta = (x.reshape(H, n, chunk, -1) for x in (q, k, k_beta, v_beta))
    cum = g.reshape(H, n, chunk).cumsum(-1)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    pair = (cum[..., :, None] - cum[..., None, :]).masked_fill(upper, float('-inf')).exp()
    system = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    new_v = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(system, k_beta * cum.exp()[..., None], upper=False, unitriangular=True)
    q = q * cum.exp()[..., None]
    k = k * (cum[..., -1:] - cum).exp()[..., None]
    block_decay = cum[..., -1].exp()[..., None, None]
    out = torch.empty_like(new_v)
    for i in range(n):
        fresh = new_v[:, i] - k_cum[:, i] @ state
        out[:, i] = q[:, i] @ state + intra[:, i] @ fresh
        state = state * block_decay[:, i] + k[:, i].transpose(-1, -2) @ fresh
    return out.reshape(H, n * chunk, -1)[:, :T].transpose(0, 1), state


# ---- 4. sampling ----
class Sampler:
    def __init__(self, temperature=0.0, top_p=1.0, top_k=0, seed=None):
        self.temperature, self.top_p, self.top_k = float(temperature), float(top_p), int(top_k)
        self.generator = None
        if seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(int(seed))

    @classmethod
    def from_request(cls, options):
        options = options or {}
        return cls(options.get('temperature', 0.0), options.get('top_p', 1.0), options.get('top_k', 0),
                   options.get('seed'))

    def __call__(self, logits):
        if self.temperature <= 0:
            return int(logits.argmax())
        logits = logits.float().flatten().cpu() / self.temperature
        if 0 < self.top_k < logits.numel():
            logits[logits < logits.topk(self.top_k).values[-1]] = float('-inf')
        probs = logits.softmax(-1)
        if self.top_p < 1:
            ordered, index = probs.sort(descending=True)
            drop = ordered.cumsum(-1) - ordered > self.top_p  # keep the smallest set reaching top_p
            probs[index[drop]] = 0
        return int(torch.multinomial(probs, 1, generator=self.generator))


class PrefetchGate:
    """Learn precision for each (destination layer, router rank) on cold keys.

    Keep scoring skipped predictions against actual routing. This lets a
    previously poor rank recover without trial reads or extra GPU work.
    """
    window = 8
    warmup = 4

    def __init__(self):
        self.history = {}
        self.pending = None
        self.counts = Counter()

    def select(self, layer, guesses, store, fp8):
        candidates = []
        selected = []
        for rank, expert in enumerate(guesses):
            key = (layer, expert)
            if store.resident(key) or (fp8 is not None and key in fp8):
                continue
            history = self.history.get((layer, rank), ())
            # A one-sided Wilson upper bound below 1/2 is equivalent to
            # misses - hits > z * sqrt(n). Treat this as a heuristic:
            # neighboring token decisions are correlated.
            n = len(history)
            allow = n < self.warmup or n - 2 * sum(history) <= 1.645 * n ** 0.5
            if allow:
                selected.append(key)
            candidates.append((key, rank, allow))
        self.pending = layer, candidates
        return selected

    def observe(self, layer, keys):
        pending, self.pending = self.pending, None
        if pending is None or pending[0] != layer:
            return
        actual = set(keys)
        for key, rank, allowed in pending[1]:
            hit = key in actual
            index = layer, rank
            if index not in self.history:
                self.history[index] = deque(maxlen=self.window)
            self.history[index].append(hit)
            self.counts['allowed' if allowed else 'skipped'] += 1
            if hit:
                self.counts['allowed_hits' if allowed else 'skipped_hits'] += 1

    def stats(self):
        return {k: self.counts[k] for k in ('allowed', 'allowed_hits', 'skipped', 'skipped_hits')}


# ---- 2, 3, 5, 6: expert runtime and saved state, mixed into the engines ----
class ExpertRuntime:
    """Needs: self.store, self.catalog, self.device, self.n_layers, self.top_k, self.tokens, reset(),
    router_weight(layer), STATE_FIELDS (names of state dicts), MODEL_ID."""
    STATE_FIELDS = ('kv', 'conv', 'state')

    def setup_runtime(self, one_expert, expert_bytes):
        self.usage = Counter()
        self.packed_routes = flag('FRUSTUM_PACKED_ROUTES', False)
        self.next_prefetch = flag('FRUSTUM_NEXT_PREFETCH', True)
        self.prefetch_gate = (PrefetchGate() if self.next_prefetch and
                              flag('FRUSTUM_PREFETCH_GATE', False) else None)
        self.fp8 = None
        self.fp8_hits = self.fp8_misses = 0
        if flag('FRUSTUM_EXPERT_FP8', False) and FP8 is not None and self.device.type == 'cuda':
            staging = 4 * self.top_k * one_expert  # bf16 working set in the cache's own GPU tier
            self.fp8 = OrderedDict()
            self.fp8_budget, self.fp8_used = max(0, expert_bytes - staging), 0
            self.store.gpu.budget = staging
        self.saved_limit = int(os.environ.get('FRUSTUM_SAVED_CHATS', '0') or 0)

    # -- experts --
    def router_weight(self, layer):
        return None

    def expert_weights(self, key):
        if self.fp8 is not None:
            hit = self.fp8.get(key)
            if hit is not None:
                self.fp8.move_to_end(key)
                self.fp8_hits += 1
                return [(w.to(torch.bfloat16) * s[:, None]).to(dtype) for w, s, dtype in hit]
            self.fp8_misses += 1
        entry = self.store.get(key)
        shaped = getattr(entry, 'shaped', None)
        if shaped is None:
            tensors = self.catalog.tensors
            shaped = entry.shaped = [raw.view(self.DTYPES[tensors[n].dtype]).reshape(tensors[n].shape)
                                     for raw, n in zip(entry.tensors, self.store.plan[key])]
        if self.fp8 is not None:
            self._fp8_admit(key, shaped)
        return shaped

    def _fp8_admit(self, key, shaped):
        packed, size = [], 0
        for w in shaped:
            scale = (w.float().abs().amax(-1).clamp_min(1e-12) / 448.0).to(torch.bfloat16)
            q = (w.float() / scale.float()[:, None]).clamp(-448, 448).to(FP8)
            packed.append((q, scale, w.dtype))
            size += q.numel() + scale.numel() * 2
        if size > self.fp8_budget:
            return
        while self.fp8_used + size > self.fp8_budget and self.fp8:
            _, old = self.fp8.popitem(last=False)
            self.fp8_used -= sum(q.numel() + s.numel() * 2 for q, s, _ in old)
        self.fp8[key] = packed
        self.fp8_used += size

    def route(self, x, layer, router, apply):
        """Softmax top-k routing over streamed experts; apply(rows, weights) runs one expert.
        Returns the weighted sum in float32."""
        probs = F.softmax(F.linear(x, router), dim=-1, dtype=torch.float)
        weights, chosen = probs.topk(self.top_k, dim=-1)
        if self.norm_topk:
            weights = weights / weights.sum(-1, keepdim=True)
        weights = weights.to(x.dtype)
        selected = chosen.flatten().tolist()
        keys = [(layer, e) for e in sorted(set(selected))]
        store = self.store
        store.begin_layer(keys)
        # An FP8 hit bypasses store.get, so a queued full-precision copy
        # would have no consumer. A later eviction still falls back to get.
        store.prefetch(keys if self.fp8 is None else [k for k in keys if k not in self.fp8])
        if self.next_prefetch and x.shape[0] == 1:
            store.discard_pending(keep=keys)  # last layer's wrong guesses
            if self.prefetch_gate is not None:
                self.prefetch_gate.observe(layer, keys)
            following = self.router_weight(layer + 1)
            if following is not None:
                guess = F.linear(x, following).topk(self.top_k, dim=-1).indices.flatten().tolist()
                if self.prefetch_gate is None:
                    predicted = [(layer + 1, e) for e in guess
                                 if self.fp8 is None or (layer + 1, e) not in self.fp8]
                else:
                    predicted = self.prefetch_gate.select(layer + 1, guess, store, self.fp8)
                store.prefetch(predicted, speculative=True)
        keys.sort(key=lambda key: 0 if (self.fp8 and key in self.fp8) or key in store.cache else
                  1 if key in store.ram else 2)
        result = torch.zeros_like(x, dtype=torch.float32)
        if self.packed_routes and x.shape[0] == 1:
            # topk gives distinct columns. Each active expert has exactly
            # one row, so no dynamic-size GPU nonzero or scatter is needed.
            ranks = {expert: rank for rank, expert in enumerate(selected)}
            for key in keys:
                self.usage[key] += 1
                out = apply(x, self.expert_weights(key)) * weights[0, ranks[key[1]]]
                result.add_(out.float())
            return result
        if self.packed_routes:
            # selected is already on the CPU for cache lookup. Bucket its
            # flat positions in row-major order, preserving torch.where
            # order within each expert and cache order between experts.
            groups = {key[1]: [] for key in keys}
            for offset, expert in enumerate(selected):
                groups[expert].append(offset)
            lengths = [len(groups[key[1]]) for key in keys]
            flat = [pos for key in keys for pos in groups[key[1]]]
            indices = torch.tensor(flat, device=x.device, dtype=torch.long)
            all_rows = indices.div(self.top_k, rounding_mode='floor')
            coefficients = weights.flatten().index_select(0, indices).unsqueeze(1)
            for key, rows, coeff in zip(keys, all_rows.split(lengths), coefficients.split(lengths)):
                self.usage[key] += len(rows)
                out = apply(x[rows], self.expert_weights(key)) * coeff
                result.index_add_(0, rows, out.float())
            return result
        for key in keys:
            rows, rank = torch.where(chosen == key[1])
            self.usage[key] += len(rows)
            out = apply(x[rows], self.expert_weights(key)) * weights[rows, rank, None]
            result.index_add_(0, rows, out.float())
        return result

    def runtime_stats(self):
        totals = self.store.ledger.totals() if hasattr(self.store, 'ledger') else {}
        return dict(packed_routes=self.packed_routes, fp8=self.fp8 is not None, fp8_hits=self.fp8_hits, fp8_misses=self.fp8_misses,
                    fp8_experts=len(self.fp8) if self.fp8 is not None else 0, next_prefetch=self.next_prefetch,
                    prefetch_gate=self.prefetch_gate.stats() if self.prefetch_gate is not None else None,
                    speculative={k: v for k, v in totals.items() if k.startswith('speculative')})

    # -- 5. hot experts --
    def _model_dir(self):
        path = state_dir() / self.MODEL_ID
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_hot(self):
        if not self.usage or not flag('FRUSTUM_SAVE_HOT', bool(float(os.environ.get('FRUSTUM_WARM_GIB') or 0))):
            return
        path = self._model_dir() / 'hot_experts.json'
        try:
            old = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError):
            old = {}
        merged = Counter({name: count * 0.5 for name, count in old.items()})  # older use counts half
        for (layer, e), count in self.usage.items():
            merged[f'{layer}:{e}'] += count
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(merged.most_common(20000))))
        os.replace(tmp, path)
        self.usage.clear()

    def warm(self, limit_bytes=None, status=None):
        """Read the hottest recorded experts into the tiers; returns how many."""
        if limit_bytes is None:
            limit_bytes = float(os.environ.get('FRUSTUM_WARM_GIB', '0') or 0) * GIB
        path = state_dir() / self.MODEL_ID / 'hot_experts.json'
        if limit_bytes <= 0 or not path.exists():
            return 0
        try:
            ranked = json.loads(path.read_text())
        except (OSError, ValueError):
            return 0
        capacity = min(limit_bytes, self.store.gpu.budget + self.store.host.budget +
                       (self.fp8_budget * 2 if self.fp8 is not None else 0))
        keys, total = [], 0
        for name in sorted(ranked, key=ranked.get, reverse=True):
            layer, e = (int(part) for part in name.split(':'))
            key = (layer, e)
            if key not in self.store.plan:
                continue
            total += self.store.size(key)
            if total > capacity:
                break
            keys.append(key)
        if not keys:
            return 0
        if status:
            status(f'Warming {len(keys)} hot experts ({total / GIB:.1f} GiB)…')
        self.store.prefetch(keys)
        for key in reversed(keys):  # coldest first, so the hottest end up most recently used
            self.expert_weights(key)
        return len(keys)

    # -- 6. saved conversations --
    def snapshot(self):
        moved = {}
        for field in self.STATE_FIELDS:
            value = getattr(self, field)
            moved[field] = {str(k): (tuple(t.cpu() for t in v) if isinstance(v, tuple) else v.cpu())
                            for k, v in value.items()}
        return dict(version=1, tokens=list(self.tokens), state=moved)

    def load_snapshot(self, snap):
        self.reset()
        for field in self.STATE_FIELDS:
            target = getattr(self, field)
            for k, v in snap['state'].get(field, {}).items():
                target[int(k) if k.lstrip('-').isdigit() else k] = (
                    tuple(t.to(self.device) for t in v) if isinstance(v, (tuple, list)) else v.to(self.device))
        self.tokens = list(snap['tokens'])

    def save_conversation(self):
        if self.saved_limit <= 0 or not self.tokens:
            return None
        folder = self._model_dir() / 'chats'
        folder.mkdir(exist_ok=True)
        digest = hashlib.sha1(json.dumps(self.tokens).encode()).hexdigest()[:16]
        path = folder / f'{digest}.pt'
        tmp = path.with_suffix('.tmp')
        torch.save(self.snapshot(), tmp)
        os.replace(tmp, path)
        (folder / f'{digest}.json').write_text(json.dumps(self.tokens))
        saved = sorted(folder.glob('*.pt'), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in saved[self.saved_limit:]:
            old.unlink(missing_ok=True)
            old.with_suffix('.json').unlink(missing_ok=True)
        return path

    def restore_conversation(self, ids):
        """Load the longest saved state whose tokens are a strict prefix of ids, if it beats what the
        engine already holds. Returns the number of tokens restored (0 if none)."""
        if self.saved_limit <= 0:
            return 0
        held = len(self.tokens) if self.tokens == ids[:len(self.tokens)] else 0
        folder = state_dir() / self.MODEL_ID / 'chats'
        best, best_len = None, held
        for index in folder.glob('*.json') if folder.exists() else ():
            try:
                tokens = json.loads(index.read_text())
            except (OSError, ValueError):
                continue
            if best_len < len(tokens) < len(ids) and ids[:len(tokens)] == tokens:
                best, best_len = index.with_suffix('.pt'), len(tokens)
        if best is None or not best.exists():
            return 0
        self.load_snapshot(torch.load(best, weights_only=True))
        os.utime(best)
        return len(self.tokens)

    # -- generation --
    def generate(self, ids, limit, sampler, eos, on_token=None, progress=None):
        """Feed ids (new tokens after self.tokens) and decode up to limit tokens.
        Returns (tokens, seconds to first token)."""
        out, first = [], None
        began = time.perf_counter()
        for i in range(limit):
            logits = self.forward(ids, progress=progress if i == 0 else None)
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite model logits.')
            token = sampler(logits)
            if first is None:
                first = time.perf_counter() - began
            if token in eos:
                break
            out.append(token)
            ids = [token]
            if on_token:
                on_token(out)
        return out, first
