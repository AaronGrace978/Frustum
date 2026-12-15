"""Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration, text only) on one GPU with Frustum's tiered expert streaming.

Placement
- Dense weights (attention, linear attention, hyper-connections, PLE projections, routers, shared
  experts, output head; about 4.3 GiB in BF16) are read once and stay on the GPU.
- Routed experts (40 layers x 256 experts, 8 per token, 6 MiB each in BF16) stream through
  expert_cache.TieredExpertCache: GPU tier, host-RAM tier, then the drive. The checkpoint stores
  each layer's experts fused in one 3-D tensor; every expert is a contiguous slice of it, so each
  slice is registered as its own catalog range and the cache streams it like any other tensor.
- The token embedding and the PLE n-gram table (about 38 GiB, 128 checkpoint shards) stay on the
  drive: each new token reads one 4 KiB embedding row and 16 n-gram rows of 256 bytes.
- The vision tower, the MTP head and the QSA indexer weights are not loaded.

Architecture (a plain-PyTorch reimplementation of transformers 5.27 modeling_qwen4_moe; no model
source is imported or executed):
- The residual stream is hc_count (4) parallel copies of the hidden state ("hyper-connections").
  Before attention and before the MoE, a gated residual mixes the 4 normalised streams into one
  block input; the block output is added back to every stream with a learned weight per stream.
  The final mixer (no combine) produces the hidden state the output head reads; there is no
  separate final norm.
- Every fourth layer is gated full attention (16 query heads, 2 KV heads, head_dim 256, rotary on
  the first 64 dims, output scaled by sigmoid(gate)). The other 30 are Gated DeltaNet linear
  attention (separate qkv/z/b/a projections, causal depthwise conv, fixed-size recurrent state);
  its output norm is gated by sigmoid (output_gate_type), not silu.
- QSA: full-attention layers use an indexer that keeps indexer_budget (2048) tokens, chosen as
  whole groups of 4 plus the unfinished tail group. Up to 2048 tokens of context that selects every
  earlier token, so attention here is plain causal attention and the indexer is skipped; the
  engine refuses to go past that length.
- M-RoPE: for text the three position grids are equal, so it is ordinary partial RoPE.
- PLE (layer 1 here): hashed 2- and 3-gram ids (16 heads; the id streams reset after EOS) index the
  n-gram table; the embedding is projected to a value and one key per stream, gated by each
  stream's normalised state, then a dilated (3) depthwise conv of width 4 adds local context.
- MoE: softmax router, top 8, renormalised, plus a shared expert scaled by sigmoid(gate).

The engine keeps its state between calls, so a follow-up turn whose token ids extend the previous
ones only processes the new tokens. qwen4_parity.py checks this file against the transformers reference.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from expert_cache import TieredExpertCache
from frustum_loader import Catalog, TensorRange
from frustum_runtime import ExpertRuntime, flag, gated_delta
from qwen_next_chat import available_ram, budgets, prompt_suffix  # noqa: F401 - re-exported for the worker

GIB = 2**30
DTYPES = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32}
EOS = (248046, 248044)  # <|im_end|>, <|endoftext|>


def qwen4_prompt(messages, effort='off'):
    """The Qwen4 chat template for plain user/assistant/system turns (no tools, no media).
    effort 'off' prefills an empty <think></think>, so short replies are not spent on reasoning."""
    out = f'<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n'
    for m in messages:
        role = 'system' if m['role'] == 'developer' else m['role']
        if role == 'assistant':
            out += '<|im_start|>assistant\n<think></think>' + m['content'].strip() + '<|im_end|>\n'
        else:
            out += f"<|im_start|>{role}\n{m['content']}<|im_end|>\n"
    return out + '<|im_start|>assistant\n<think>' + ('</think>' if effort == 'off' else '')


def tokenizer_path(folder):
    folder = Path(folder)
    compat = folder / 'tokenizer-compat' / 'tokenizer.json'
    return compat if compat.exists() else folder / 'tokenizer.json'


class Qwen4(ExpertRuntime):
    DTYPES = DTYPES
    STATE_FIELDS = ('kv', 'conv', 'state', 'ple_conv', 'mtp_kv', 'mtp_pending')

    def __init__(self, folder, gpu_bytes, host_bytes=0, *, io_threads=4, cap_bytes=None, device='cuda', mtp=None):
        """gpu_bytes: GPU bytes for dense weights plus the routed-expert tier.
        mtp: use the checkpoint's multi-token-prediction head to draft a token per step
        (default FRUSTUM_QWEN4_MTP)."""
        self.MODEL_ID = Path(folder).name
        self.catalog = catalog = Catalog(folder)
        top = catalog.config
        cfg = self.cfg = top.get('text_config', top)
        if cfg.get('model_type') != 'qwen4_moe_text':
            raise ValueError('Expected a Qwen4 MoE checkpoint (text model_type qwen4_moe_text)')
        tensors = catalog.tensors
        self.prefix = P = next((p for p in ('model.language_model.', 'model.') if p + 'embed_tokens.weight' in tensors), None)
        if P is None:
            raise ValueError('No embed_tokens.weight in the checkpoint')
        self.device = torch.device(device)
        self.n_layers = cfg['num_hidden_layers']
        self.layer_types = cfg['layer_types'][:self.n_layers]
        self.eps = cfg['rms_norm_eps']
        self.hidden, self.hc = cfg['hidden_size'], cfg['hc_count']
        self.heads, self.kv_heads, self.head_dim = cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg['head_dim']
        self.nk, self.nv = cfg['linear_num_key_heads'], cfg['linear_num_value_heads']
        self.dk, self.dv = cfg['linear_key_head_dim'], cfg['linear_value_head_dim']
        self.kernel = cfg['linear_conv_kernel_dim']
        self.top_k, self.n_experts = cfg['num_experts_per_tok'], cfg['num_experts']
        self.norm_topk = cfg.get('norm_topk_prob', True)
        self.gate_act = torch.sigmoid if (cfg.get('output_gate_type') or cfg['hidden_act']) == 'sigmoid' else F.silu
        # Plain causal attention is exact only while the QSA indexer would keep every token.
        self.max_context = cfg.get('indexer_budget', 2048)
        rope = cfg.get('rope_parameters') or {}
        if rope.get('rope_type', 'default') != 'default':
            raise ValueError('Only default (M-)RoPE is supported')
        theta = rope.get('rope_theta', cfg.get('rope_theta'))
        rotary = int(self.head_dim * rope.get('partial_rotary_factor', cfg.get('partial_rotary_factor', 1.0)))
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, rotary, 2, dtype=torch.int64).float().to(self.device) / rotary))
        eos = cfg.get('eos_token_id')
        self.ple_eos = eos[0] if isinstance(eos, list) else eos
        self.ngram, self.heads_per_ngram = cfg.get('ngram_size', 3), cfg.get('heads_per_ngram', 8)
        self.ple_layers = sorted(i - 1 for i in (cfg.get('ple_layer_ids') or []))
        self.ple_state = (cfg.get('ple_conv_kernel_size', 4) - 1) * self.ngram

        self.embed = tensors[P + 'embed_tokens.weight']
        if self.embed.dtype not in DTYPES:
            raise ValueError('Unsupported embedding dtype ' + self.embed.dtype)
        self.use_mtp = (flag('FRUSTUM_QWEN4_MTP', False) if mtp is None else mtp) and 'mtp.fc_hidden.weight' in tensors
        # Decoder blocks: the 40 main layers, then (index n_layers) the MTP block.
        self.blocks = [f'{P}layers.{i}.' for i in range(self.n_layers)] + (['mtp.layers.0.'] if self.use_mtp else [])
        skip = ('.mlp.experts.', '.ngram_embedding.', '.self_attn.indexer.')
        dense = [name for name in tensors if (name.startswith(P) or name == 'lm_head.weight'
                                              or (self.use_mtp and name.startswith('mtp.')))
                 and name != self.embed.name and not any(s in name for s in skip) and tensors[name].dtype in DTYPES]
        dense_bytes = sum(tensors[name].size for name in dense)
        expert_bytes = gpu_bytes - dense_bytes

        # One catalog range per expert slice of the fused gate_up_proj (E, 2I, H) and down_proj (E, H, I).
        slices = {}
        for block in self.blocks:
            p = block + 'mlp.experts.'
            for part in ('gate_up_proj', 'down_proj'):
                whole = tensors[p + part]
                if whole.shape[0] != self.n_experts or whole.size % self.n_experts:
                    raise ValueError('Unexpected fused expert layout: ' + whole.name)
                step = whole.size // self.n_experts
                for e in range(self.n_experts):
                    item = TensorRange(f'{p}{e}.{part}', whole.path, whole.offset + e * step, step, whole.dtype,
                                       tuple(whole.shape[1:]))
                    slices[item.name] = item
        tensors.update(slices)
        one_expert = tensors[f'{P}layers.0.mlp.experts.0.gate_up_proj'].size + tensors[f'{P}layers.0.mlp.experts.0.down_proj'].size
        if expert_bytes < 2 * self.top_k * one_expert:
            raise ValueError(f'GPU budget {gpu_bytes / GIB:.1f} GiB leaves too little room for experts '
                             f'after {dense_bytes / GIB:.1f} GiB of dense weights')
        self.store = TieredExpertCache(torch, catalog, self.device, expert_bytes, host_bytes, io_threads=io_threads,
                                       gpu_policy='lru', host_policy='lru', cap_bytes=cap_bytes,
                                       ram_probe=available_ram if host_bytes else None, ram_floor_bytes=3 * GIB)
        self.reader = self.store.reader
        for layer, block in enumerate(self.blocks):
            for e in range(self.n_experts):
                p = f'{block}mlp.experts.{e}.'
                self.store.plan[(layer, e)] = [p + 'gate_up_proj', p + 'down_proj']
        self.dense_bytes, self.expert_bytes, self.host_bytes = dense_bytes, expert_bytes, host_bytes
        self.rows_pool = ThreadPoolExecutor(8, thread_name_prefix='frustum-rows')
        self.w = {}
        with ThreadPoolExecutor(max(1, io_threads)) as pool:
            for name, data in zip(dense, pool.map(lambda n: self.reader.read(tensors[n]), dense)):
                self.w[name] = self._tensor(data, tensors[name])

        # PLE n-gram tables: hashing constants from the checkpoint, rows left on the drive.
        self.ple = {}
        for layer in self.ple_layers:
            q = f'{P}layers.{layer}.ple.ple_embedding.'
            names = [n for n in tensors if n.startswith(q + 'ngram_embedding.')]
            if q + 'ngram_embedding.weight' in tensors:
                names = [q + 'ngram_embedding.weight']
            else:
                names.sort(key=lambda n: int(n.split('.shard_')[1].split('.')[0]))
            shards = [tensors[n] for n in names]
            rows, dim = shards[0].shape
            if any(s.shape != (rows, dim) or s.dtype != shards[0].dtype for s in shards) or shards[0].dtype not in DTYPES:
                raise ValueError('Unexpected n-gram embedding shards')
            info = dict(mult=self._ints(q + 'layer_multipliers'), sizes=self._ints(q + 'ngram_heads_vocab_sizes'),
                        offsets=self._ints(q + 'ngram_heads_offsets'), shards=shards, rows=rows, dim=dim,
                        row_bytes=shards[0].size // rows)
            if len(info['mult']) != self.ngram or len(info['sizes']) != (self.ngram - 1) * self.heads_per_ngram:
                raise ValueError('n-gram constants do not match the config')
            if int(info['offsets'][-1] + info['sizes'][-1]) > rows * len(shards):
                raise ValueError('n-gram table is smaller than its hashed vocabulary')
            self.ple[layer] = info
        self.setup_runtime(one_expert, expert_bytes)
        self.reset()

    def router_weight(self, layer):
        return self.w.get(f'{self.prefix}layers.{layer}.mlp.gate.weight') if layer < self.n_layers else None

    def _tensor(self, data, item):
        raw = torch.frombuffer(data, dtype=torch.uint8).to(self.device)
        return raw.view(DTYPES[item.dtype]).reshape(item.shape)

    def _ints(self, name):
        item = self.catalog.tensors[name]
        if item.dtype != 'I64':
            raise ValueError('Expected I64 for ' + name)
        return torch.frombuffer(bytearray(self.reader.read(item)), dtype=torch.int64).reshape(item.shape).clone()

    # ---- state ----
    def reset(self):
        self.tokens = []
        self.kv = {}           # full-attention layer -> (keys, values), each (positions, kv_heads, head_dim)
        self.conv = {}         # linear layer -> last kernel-1 conv inputs (kernel-1, conv_dim)
        self.state = {}        # linear layer -> recurrent state (nv, dk, dv) float32
        self.ple_conv = {}     # PLE layer -> last (kernel-1)*dilation conv inputs
        self.mtp_kv = {}       # MTP attention cache; entry i holds position i + 1
        self.mtp_pending = {}  # 'h': main-model hyper states the MTP block has not consumed yet
        self.undo = None       # state before the last token of a checkpointed forward

    def close(self):
        self.rows_pool.shutdown()
        self.store.close()

    def metrics(self):
        stats = {**self.store.stats(), **self.runtime_stats()}
        if getattr(self, 'drafts', 0):
            stats.update(mtp_drafts=self.drafts, mtp_accepted=self.accepted)
        return stats

    # ---- building blocks ----
    def norm(self, x, weight, group=None):
        """RMSNorm times (1 + weight); with group, normalised separately over each group of features."""
        x32 = x.float()
        if group:
            x32 = x32.unflatten(-1, (-1, group))
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        if group:
            out = out.flatten(-2)
        return (out * (1.0 + weight.float())).to(x.dtype)

    def gated_norm(self, x, gate, weight):
        x32 = x.float()
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        out = weight * out.to(x.dtype)
        return (out * self.gate_act(gate.float())).to(x.dtype)

    def rope(self, x, pos):
        freqs = pos[:, None].float() * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), -1)
        cos, sin = emb.cos().to(x.dtype)[:, None], emb.sin().to(x.dtype)[:, None]
        d = emb.shape[-1]
        rot, rest = x[..., :d], x[..., d:]
        half = d // 2
        rotated = torch.cat((-rot[..., half:], rot[..., :half]), -1)
        return torch.cat((rot * cos + rotated * sin, rest), -1)

    def hyper(self, x, p, combine=True):
        """Gated residual: mix the hc normalised streams into one block input (and per-stream weights)."""
        w, hc, H = self.w, self.hc, self.hidden
        normed = self.norm(x, w[p + 'hc_norm.weight'], H)
        mix = F.silu(F.linear(normed, w[p + 'input_mix_weight_down.weight']) / hc)
        mix = torch.sigmoid(F.linear(mix, w[p + 'input_mix_weight_up.weight'])).unflatten(-1, (hc, H))
        mixed = (mix * normed.unflatten(-1, (hc, H))).mean(-2)
        if not combine:
            return mixed
        return mixed, 2 * torch.sigmoid(F.linear(normed, w[p + 'block_inject_weight.weight']) / hc)

    @staticmethod
    def inject(x, out, weights):
        return x + (out[:, None, :] * weights[:, :, None]).flatten(-2)

    def attention(self, x, p, layer, pos, cache=None, offset=0):
        """Gated causal attention; cache entry i holds position i + offset."""
        cache = self.kv if cache is None else cache
        w, T, H, D = self.w, x.shape[0], self.heads, self.head_dim
        q, gate = F.linear(x, w[p + 'q_proj.weight']).view(T, H, 2 * D).chunk(2, -1)
        gate = gate.reshape(T, H * D)
        q = self.rope(self.norm(q, w[p + 'q_norm.weight']), pos)
        k = self.rope(self.norm(F.linear(x, w[p + 'k_proj.weight']).view(T, self.kv_heads, D), w[p + 'k_norm.weight']), pos)
        v = F.linear(x, w[p + 'v_proj.weight']).view(T, self.kv_heads, D)
        if layer in cache:
            k, v = torch.cat((cache[layer][0], k)), torch.cat((cache[layer][1], v))
        cache[layer] = (k, v)
        groups = H // self.kv_heads
        keys = k.repeat_interleave(groups, 1).transpose(0, 1).float()     # (H, S, D)
        values = v.repeat_interleave(groups, 1).transpose(0, 1)           # (H, S, D)
        scores = q.transpose(0, 1).float() @ keys.transpose(1, 2) * D ** -0.5
        visible = torch.arange(k.shape[0], device=x.device)[None] + offset <= pos[:, None]
        probs = scores.masked_fill(~visible, -torch.inf).softmax(-1).to(x.dtype)
        out = (probs @ values).transpose(0, 1).reshape(T, H * D)
        return F.linear(out * torch.sigmoid(gate), w[p + 'o_proj.weight'])

    def linear_attention(self, x, p, layer):
        w, T = self.w, x.shape[0]
        nk, nv, dk, dv = self.nk, self.nv, self.dk, self.dv
        r = nv // nk
        mixed = F.linear(x, w[p + 'in_proj_qkv.weight'])  # (T, conv_dim): q, k, v
        z = F.linear(x, w[p + 'in_proj_z.weight']).view(T, nv, dv)
        b = F.linear(x, w[p + 'in_proj_b.weight'])
        a = F.linear(x, w[p + 'in_proj_a.weight'])

        history = self.conv.get(layer)
        if history is None:
            history = mixed.new_zeros(self.kernel - 1, mixed.shape[1])
        seq = torch.cat((history, mixed))
        self.conv[layer] = seq[-(self.kernel - 1):]
        weight = w[p + 'conv1d.weight']  # (conv_dim, 1, kernel)
        mixed = F.silu(F.conv1d(seq.t()[None], weight, groups=weight.shape[0])[0].t())

        q, k, v = torch.split(mixed, (nk * dk, nk * dk, nv * dv), -1)
        q = q.reshape(T, nk, dk).repeat_interleave(r, 1)
        k = k.reshape(T, nk, dk).repeat_interleave(r, 1)
        v = v.reshape(T, nv, dv).float()
        beta = b.sigmoid().float()
        g = -w[p + 'A_log'].float().exp() * F.softplus(a.float() + w[p + 'dt_bias'])  # log decay
        q, k = q.float(), k.float()
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * dk ** -0.5
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        undo = self.undo
        out, state, before = gated_delta(q, k, v, g, beta, self.state.get(layer), keep_before_last=undo is not None)
        if undo is not None:
            undo['conv'][layer] = seq[-self.kernel:-1]
            undo['state'][layer] = before
        self.state[layer] = state

        out = self.gated_norm(out.to(x.dtype).reshape(-1, dv), z.reshape(-1, dv), w[p + 'norm.weight'])
        return F.linear(out.reshape(T, nv * dv), w[p + 'out_proj.weight'])

    def mlp(self, x, gate, up, down):
        return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)

    @staticmethod
    def fused_expert(x, weights):
        gate_up, down = weights
        gate, up = F.linear(x, gate_up).chunk(2, -1)
        return F.linear(F.silu(gate) * up, down)

    def moe(self, x, layer, p):
        w = self.w
        result = self.route(x, layer, w[p + 'gate.weight'], self.fused_expert)
        shared = self.mlp(x, w[p + 'shared_expert.gate_proj.weight'], w[p + 'shared_expert.up_proj.weight'],
                          w[p + 'shared_expert.down_proj.weight'])
        shared = torch.sigmoid(F.linear(x, w[p + 'shared_expert_gate.weight'])) * shared
        return (result + shared.float()).to(x.dtype)

    def block(self, x, layer, p, pos, cache=None, offset=0):
        """One decoder block on the hyper-connection streams (attention, then MoE)."""
        h, weights = self.hyper(x, p + 'attn_hyper_connection.')
        if layer < self.n_layers and self.layer_types[layer] == 'linear_attention':
            out = self.linear_attention(h, p + 'linear_attn.', layer)
        else:  # 'full_attention' in the checkpoint, 'indexed_attention' in transformers' config
            out = self.attention(h, p + 'self_attn.', layer, pos, cache, offset)
        x = self.inject(x, out, weights)
        h, weights = self.hyper(x, p + 'mlp_hyper_connection.')
        return self.inject(x, self.moe(h, layer, p + 'mlp.'), weights)

    def read_rows(self, items, dtype, width):
        rows = list(self.rows_pool.map(lambda item: torch.frombuffer(self.reader.read(item), dtype=torch.uint8), items))
        return torch.stack(rows).to(self.device).view(DTYPES[dtype]).reshape(len(items), width)

    def embed_rows(self, ids):
        row = self.embed.size // self.embed.shape[0]
        items = [TensorRange(self.embed.name, self.embed.path, self.embed.offset + i * row, row, self.embed.dtype,
                             (self.embed.shape[1],)) for i in ids]
        return self.read_rows(items, self.embed.dtype, self.embed.shape[1])

    # ---- PLE ----
    def ngram_ids(self, layer, history, count):
        """Hashed n-gram ids (count, heads) for the last count tokens of history (all tokens so far)."""
        info, eos, n = self.ple[layer], self.ple_eos, self.ngram
        h = torch.tensor([eos] * (n - 1) + list(history), dtype=torch.long)
        pos = torch.arange(len(h))
        eos_at = torch.where(h == eos, pos, -1)
        previous = torch.cat((torch.tensor([-1]), torch.cummax(eos_at, 0).values[:-1]))
        in_segment = pos - (previous + 1)  # a segment starts after each EOS
        shifted = []
        for s in range(n):
            source = pos - s
            valid = (in_segment >= s) & (source >= 0)
            shifted.append(torch.where(valid, h[source.clamp_min(0)], eos))
        blocks, mult, hpn = [], info['mult'], self.heads_per_ngram
        for gram in range(2, n + 1):
            mixed = shifted[0] * mult[0]
            for k in range(1, gram):
                mixed = torch.bitwise_xor(mixed, shifted[k] * mult[k])
            a = (gram - 2) * hpn
            blocks.append(torch.remainder(mixed[:, None], info['sizes'][a:a + hpn][None]) + info['offsets'][a:a + hpn][None])
        return torch.cat(blocks, -1)[-count:]

    def ple_layer(self, x, layer, ids):
        info, w, hc, H, T = self.ple[layer], self.w, self.hc, self.hidden, x.shape[0]
        p = f'{self.prefix}layers.{layer}.ple.'
        rows, size = info['rows'], info['row_bytes']
        items = []
        for g in ids.flatten().tolist():
            shard = info['shards'][g // rows]
            items.append(TensorRange(shard.name, shard.path, shard.offset + (g % rows) * size, size, shard.dtype,
                                     (info['dim'],)))
        emb = self.read_rows(items, info['shards'][0].dtype, info['dim']).reshape(T, -1)
        key = self.norm(F.linear(emb, w[p + 'key_proj.weight']), w[p + 'norm_key.weight'], H).unflatten(-1, (hc, H))
        value = F.linear(emb, w[p + 'value_proj.weight'])
        query = self.norm(x, w[p + 'norm_query.weight'], H).unflatten(-1, (hc, H))
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value[:, None, :]).flatten(-2)
        normed = self.norm(gated, w[p + 'norm_conv.weight'], H)
        history = self.ple_conv.get(layer)
        if history is None:
            history = normed.new_zeros(self.ple_state, normed.shape[1])
        seq = torch.cat((history, normed))
        self.ple_conv[layer] = seq[-self.ple_state:]
        if self.undo is not None:
            self.undo['ple_conv'][layer] = seq[-self.ple_state - 1:-1]
        weight = w[p + 'conv1d.weight']  # (C, 1, kernel), dilation ngram_size
        conv = F.silu(F.conv1d(seq.t()[None], weight, groups=weight.shape[0], dilation=self.ngram)[0].t())
        return x + gated + conv

    def forward(self, ids, progress=None, all_positions=False, checkpoint=False):
        """Feed new token ids after the ones already processed; return the last position's logits
        (every position's with all_positions=True). checkpoint=True keeps what rollback() needs to
        drop the last of these tokens again (speculative decoding)."""
        if not ids:
            raise ValueError('No tokens to process')
        start = len(self.tokens)
        if start + len(ids) > self.max_context:
            raise ValueError(f'Qwen4 context is limited to {self.max_context} tokens here')
        pos = torch.arange(start, start + len(ids), device=self.device)
        history = self.tokens + list(ids)
        hashed = {layer: self.ngram_ids(layer, history, len(ids)) for layer in self.ple}
        x = self.embed_rows(ids).repeat(1, self.hc)
        self.undo = dict(conv={}, state={}, ple_conv={}) if checkpoint else None
        self.store.new_pass()
        try:
            for layer in range(self.n_layers):
                p = self.blocks[layer]
                if layer in self.ple:
                    x = self.ple_layer(x, layer, hashed[layer])
                x = self.block(x, layer, p, pos)
                if progress:
                    progress(layer + 1, self.n_layers)
        except BaseException:
            self.store.discard_pending()
            self.reset()  # partial updates to the recurrent state cannot be undone
            raise
        self.tokens.extend(ids)
        if self.use_mtp:  # the MTP block reads the streams before the final mixer
            old = self.mtp_pending.get('h')
            self.mtp_pending['h'] = x if old is None else torch.cat((old, x))
        x = x if all_positions else x[-1:]
        h = self.hyper(x, self.prefix + 'hyper_connection_mixer.', combine=False)
        logits = F.linear(h, self.w['lm_head.weight']).float()
        return logits if all_positions else logits.flatten()

    def rollback(self):
        """Forget the last token of the previous checkpointed forward."""
        undo, self.undo = self.undo, None
        if undo is None:
            raise RuntimeError('rollback() needs forward(..., checkpoint=True)')
        for field in ('conv', 'state', 'ple_conv'):
            getattr(self, field).update(undo[field])
        self.kv = {layer: (k[:-1], v[:-1]) for layer, (k, v) in self.kv.items()}
        self.tokens.pop()
        if 'h' in self.mtp_pending:
            self.mtp_pending['h'] = self.mtp_pending['h'][:-1]

    # ---- MTP draft head ----
    def mtp_draft(self, next_token, all_positions=False):
        """Run the MTP block over the hyper states it has not seen, each paired with the token that
        followed it (the last one with next_token, not yet fed to the model). Returns the draft
        logits for the token after next_token."""
        h = self.mtp_pending.pop('h')
        m = h.shape[0]
        following = self.tokens[len(self.tokens) - m + 1:] + [next_token]
        pos = torch.arange(len(self.tokens) - m + 1, len(self.tokens) + 1, device=self.device)
        w, hc, H = self.w, self.hc, self.hidden
        e = F.linear(self.norm(self.embed_rows(following), w['mtp.pre_fc_norm_embedding.weight']), w['mtp.fc_embedding.weight'])
        x = self.norm(h, w['mtp.pre_fc_norm_hidden.weight'], H).unflatten(-1, (hc, H))
        x = (F.linear(x, w['mtp.fc_hidden.weight']) + e[:, None, :]).flatten(-2)
        x = self.block(x, self.n_layers, 'mtp.layers.0.', pos, cache=self.mtp_kv, offset=1)
        x = x if all_positions else x[-1:]
        logits = F.linear(self.hyper(x, 'mtp.hyper_connection_mixer.', combine=False), w['lm_head.weight']).float()
        return logits if all_positions else logits.flatten()

    def generate(self, ids, limit, sampler, eos, on_token=None, progress=None):
        """Decode with one MTP draft per step when enabled: the model checks [token, draft] in one
        pass; a draft is kept only if the sampled token equals it, so the output follows the
        model's own distribution. Returns (tokens, seconds to first token)."""
        if not self.use_mtp:
            return super().generate(ids, limit, sampler, eos, on_token, progress)
        began = time.perf_counter()
        logits = self.forward(ids, progress=progress)
        token = sampler(logits)
        first = time.perf_counter() - began
        out = []
        self.drafts = self.accepted = 0
        while token not in eos:
            out.append(token)
            if on_token:
                on_token(out)
            if len(out) >= limit:
                break
            draft = int(self.mtp_draft(token).argmax())
            if draft in eos or len(self.tokens) + 2 > self.max_context:
                token = sampler(self.forward([token]))
                continue
            self.drafts += 1
            both = self.forward([token, draft], all_positions=True, checkpoint=True)
            if not torch.isfinite(both).all():
                raise RuntimeError('Nonfinite model logits.')
            token = sampler(both[0])
            if token == draft:
                self.accepted += 1
                self.undo = None
                out.append(token)
                if on_token:
                    on_token(out)
                if len(out) >= limit:
                    break
                token = sampler(both[1])
            else:
                self.rollback()
        return out, first

@torch.inference_mode()
def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--model', type=Path, default=Path(os.environ.get('FRUSTUM_MODELS', 'G:/Models')) / 'Qwen4-35B-A3B')
    parser.add_argument('--prompt', default='Do you like Dino Buddies? Reply in one short sentence.')
    parser.add_argument('--max-new-tokens', type=int, default=24)
    parser.add_argument('--host-gib', default=os.environ.get('FRUSTUM_QWEN4_HOST_GIB', 'auto'))
    parser.add_argument('--evidence', type=Path)
    args = parser.parse_args()
    if args.evidence and args.evidence.exists():
        parser.error('Use a fresh evidence path')
    free, total = torch.cuda.mem_get_info()
    cap, weights, host = budgets(free, total, args.host_gib)
    torch.cuda.set_per_process_memory_fraction(min(cap / total, 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    loaded = time.perf_counter()
    model = Qwen4(args.model, weights, host, cap_bytes=cap)
    print(f'Loaded dense weights ({model.dense_bytes / GIB:.2f} GiB) in {time.perf_counter() - loaded:.1f} s; '
          f'experts {model.expert_bytes / GIB:.1f} GiB GPU + {host / GIB:.1f} GiB RAM', flush=True)
    tok = Tokenizer.from_file(str(tokenizer_path(args.model)))
    ids = tok.encode(qwen4_prompt([dict(role='user', content=args.prompt)]), add_special_tokens=False).ids
    output, timings = [], []
    for i in range(args.max_new_tokens):
        start = time.perf_counter()
        logits = model.forward(ids, progress=(lambda d, n: print(f'Prefill layer {d}/{n}', flush=True) if d % 10 == 0 else None) if i == 0 else None)
        if not torch.isfinite(logits).all():
            raise RuntimeError('Nonfinite logits')
        token = logits.argmax().item()
        timings.append(time.perf_counter() - start)
        if token in EOS:
            break
        ids = [token]
        output.append(token)
        print(f'Token {i + 1} ({timings[-1]:.2f} s): {tok.decode(output)!r}', flush=True)
    stats = model.metrics()
    evidence = dict(prompt=args.prompt, reply=tok.decode(output), token_ids=output,
                    first_token_seconds=timings[0], decode_seconds=timings[1:],
                    gpu_hits=stats['gpu_hits'], host_hits=stats['host_hits'], disk_reads=stats['disk_reads'],
                    speculative=stats['speculative'], prefetch_gate=stats['prefetch_gate'],
                    payload_bytes_read=stats['payload_bytes_read'], dense_GiB=model.dense_bytes / GIB,
                    expert_gpu_GiB=model.expert_bytes / GIB, host_GiB=host / GIB,
                    peak_reserved_GiB=torch.cuda.max_memory_reserved() / GIB)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    if args.evidence:
        with args.evidence.open('x', encoding='utf-8') as handle:
            json.dump(evidence, handle, ensure_ascii=False, indent=2)
    model.close()


if __name__ == '__main__':
    main()
