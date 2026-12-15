"""Check qwen4_chat.Qwen4 against the transformers reference on a tiny random Qwen4 MoE.

Builds a small Qwen4MoeForCausalLM with random weights (every parameter perturbed, so the
(1 + weight) norms, gated norms, hyper-connections and PLE are exercised), saves it as a two-file
safetensors checkpoint with the experts fused and the n-gram table split into shards like the real
checkpoint, loads it through Frustum's Catalog and tiered expert cache (a GPU tier too small for all
experts plus a RAM tier), and compares logits position by position:
  prefill of 70 tokens (chunked linear attention), then 3 single-token decode steps, a saved and
  restored conversation, then one 17-token append, against one full-sequence forward of the
  reference. The token ids include EOS, so the n-gram segment reset is checked too.
v0.12 also checks the MTP draft head against transformers' MtpModel at every position, that
rollback() after a two-token checkpointed pass matches a one-token pass, and that greedy decoding
with MTP drafts gives exactly the tokens of plain greedy decoding.

Needs transformers >= 5.27 (Qwen4 MoE). Point QWEN_PARITY_TRANSFORMERS at a folder that holds it
(e.g. a pip --target install) if it is not installed in this environment:

    python qwen4_parity.py
    python qwen4_parity.py --dtype bf16
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('FRUSTUM_WARM_GIB', '0')

extra = os.environ.get('QWEN_PARITY_TRANSFORMERS')
if extra:
    sys.path.insert(0, extra)

import torch  # noqa: E402

from frustum_runtime import Sampler  # noqa: E402
from qwen4_chat import Qwen4, prompt_suffix  # noqa: E402

EOS_ID = 7
SHARDS = 4


def tiny_config(Config):
    return Config(vocab_size=160, hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=32, rope_parameters=dict(rope_type='default', rope_theta=10000.0, partial_rotary_factor=0.25,
                                                    mrope_section=[2, 1, 1], mrope_interleaved=True),
                  linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
                  linear_num_key_heads=2, linear_num_value_heads=4, num_experts=8, num_experts_per_tok=3,
                  moe_intermediate_size=32, shared_expert_intermediate_size=32, norm_topk_prob=True,
                  layer_types=['linear_attention'] * 3 + ['full_attention'] + ['linear_attention'] * 3 + ['full_attention'],
                  rms_norm_eps=1e-6, tie_word_embeddings=False, max_position_embeddings=256,
                  eos_token_id=EOS_ID, hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=32,
                  ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=50,
                  make_ngram_vocab_size_divisible_by=8, split_ngram_parts=SHARDS, indexer_n_heads=2,
                  indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=128, indexer_compress_ratio=4,
                  output_gate_type='sigmoid', num_mtp_layers=1)


def mtp_checkpoint_name(name):
    """MtpModel parameter name -> the Qwen4 checkpoint's mtp.* name."""
    for old, new in (('layers.0.e_proj.', 'fc_embedding.'), ('layers.0.h_proj.', 'fc_hidden.'),
                     ('layers.0.enorm.', 'pre_fc_norm_embedding.'), ('layers.0.hnorm.', 'pre_fc_norm_hidden.'),
                     ('layers.0.hyper_connection_mixer.', 'hyper_connection_mixer.'),
                     ('layers.0.mtp_block.', 'layers.0.')):
        if name.startswith(old):
            return 'mtp.' + new + name[len(old):]
    raise KeyError(name)


def save_checkpoint(model, mtp, config, folder, dtype):
    from safetensors.torch import save_file
    state = {}
    items = list(model.state_dict().items())
    items += [(mtp_checkpoint_name(k), v) for k, v in mtp.state_dict().items()
              if not k.startswith(('embed_tokens.', 'shared_head.', 'rotary_emb.'))]
    for k, v in items:
        v = v.detach().contiguous()
        if v.is_floating_point():
            v = v.to(dtype)
        if k.endswith('ngram_embedding.weight'):  # the real checkpoint splits this table by rows
            if v.shape[0] % SHARDS:
                raise SystemExit('Pick a tiny config whose n-gram table splits evenly')
            for i, part in enumerate(v.chunk(SHARDS)):
                state[k.replace('ngram_embedding.weight', f'ngram_embedding.shard_{i}.weight')] = part.contiguous()
            continue
        state[k] = v
    names = sorted(state)
    shards = {'model-00001-of-00002.safetensors': names[::2], 'model-00002-of-00002.safetensors': names[1::2]}
    weight_map = {}
    for filename, keys in shards.items():
        save_file({k: state[k] for k in keys}, str(folder / filename), metadata={'format': 'pt'})
        weight_map.update({k: filename for k in keys})
    total = sum(v.numel() * v.element_size() for v in state.values())
    (folder / 'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=total),
                                                                         weight_map=weight_map)))
    cfg = config.to_dict()
    cfg['model_type'] = 'qwen4_moe_text'
    (folder / 'config.json').write_text(json.dumps(cfg))
    return state


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--dtype', choices=('f32', 'bf16'), default='f32')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
    from transformers.modeling_layers import MtpModel
    dtype = dict(f32=torch.float32, bf16=torch.bfloat16)[args.dtype]
    torch.manual_seed(args.seed)
    config = tiny_config(Qwen4MoeTextConfig)
    config._attn_implementation = 'eager'
    ref = Qwen4MoeForCausalLM(config).eval()
    mtp = MtpModel(ref, 1).eval()
    for name, param in list(ref.named_parameters()) + [(n, p) for n, p in mtp.named_parameters()
                                                         if not n.startswith(('embed_tokens.', 'shared_head.'))]:
        if name.endswith('A_log') or name.endswith('dt_bias'):
            param.add_(torch.randn_like(param) * 0.1)
        elif name.endswith('linear_attn.norm.weight'):
            param.copy_(1 + torch.randn_like(param) * 0.1)
        elif 'norm' in name.rsplit('.', 2)[-2]:
            param.copy_(torch.randn_like(param) * 0.1)
        else:
            param.copy_(torch.randn_like(param) * 0.15)
    ref, mtp = ref.to(dtype), mtp.to(dtype)
    mtp.tie_with_main_model(ref)
    ids = torch.randint(0, config.vocab_size, (90,)).tolist()
    ids[3] = ids[9] = ids[75] = EOS_ID  # n-gram streams restart after EOS
    streams = {}
    hook = ref.model.layers[-1].register_forward_hook(lambda m, i, o: streams.__setitem__('h', o[0] if isinstance(o, tuple) else o))
    expected = ref(torch.tensor([ids]), use_cache=False).logits[0].float()
    hook.remove()
    # MTP reference: hidden state at p with token p + 1, at position p + 1, drafts token p + 2.
    drafted = mtp.forward_layer(0, streams['h'][:, :-1], torch.arange(1, len(ids))[None], None,
                                input_ids=torch.tensor([ids[1:]]))
    expected_mtp = mtp._project_to_logits(drafted)[0].float()
    exact, exact_mtp = expected, expected_mtp
    if dtype != torch.float32:  # the same (rounded) weights in float32: what both bf16 engines approximate
        ref, mtp = ref.float(), mtp.float()
        mtp.tie_with_main_model(ref)
        hook = ref.model.layers[-1].register_forward_hook(lambda m, i, o: streams.__setitem__('h', o[0] if isinstance(o, tuple) else o))
        exact = ref(torch.tensor([ids]), use_cache=False).logits[0]
        hook.remove()
        exact_mtp = mtp._project_to_logits(mtp.forward_layer(0, streams['h'][:, :-1], torch.arange(1, len(ids))[None], None,
                                                             input_ids=torch.tensor([ids[1:]])))[0]
        mtp = mtp.to(dtype)
    ref = ref.to(dtype)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'model'
        folder.mkdir()
        os.environ['FRUSTUM_STATE_DIR'] = str(Path(tmp) / 'state')
        os.environ['FRUSTUM_SAVED_CHATS'] = '1'  # exercise opt-in restore in the temporary directory
        state = save_checkpoint(ref, mtp, config, folder, dtype)
        dense = sum(v.numel() * v.element_size() for k, v in state.items()
                    if '.mlp.experts.' not in k and k != 'model.embed_tokens.weight' and '.ngram_embedding.' not in k
                    and '.indexer.' not in k and v.is_floating_point())
        one = 3 * config.hidden_size * config.moe_intermediate_size * torch.finfo(dtype).bits // 8
        # 7 experts fit on the GPU (of 72), 40 in RAM: evictions, host hits and drive reads all happen.
        engine = Qwen4(folder, dense + 7 * one, 40 * one, device=device, mtp=True)
        try:
            got = [engine.forward(ids[:70], all_positions=True)]
            for i in range(70, 73):
                got.append(engine.forward([ids[i]], all_positions=True))
            engine.save_conversation()
            engine.reset()
            assert engine.restore_conversation(ids) == 73, 'saved conversation not restored'
            suffix, reused = prompt_suffix(engine, ids)
            assert reused == 73 and suffix == ids[73:], (reused, suffix)
            got.append(engine.forward(suffix, all_positions=True))
            got = torch.cat(got).cpu()
            got_mtp = engine.mtp_draft(0, all_positions=True)[:-1].cpu()  # last row has no reference
            # rollback: [a, b] then rollback must equal feeding [a] alone.
            engine.reset()
            engine.forward(ids[:40])
            engine.forward(ids[40:42], checkpoint=True)
            engine.rollback()
            after_rollback = engine.forward([ids[41]]).cpu()
            engine.reset()
            plain = engine.forward(ids[:42]).cpu()
            rollback_diff = (after_rollback - plain).abs().max().item() / plain.abs().max().item()
            # greedy with MTP drafts == plain greedy
            greedy = Sampler()
            engine.reset()
            with_mtp, _ = engine.generate(ids[:30], 24, greedy, eos=())
            drafts, accepted = engine.drafts, engine.accepted
            engine.use_mtp = False
            engine.reset()
            without, _ = engine.generate(ids[:30], 24, greedy, eos=())
            # Accept path: an oracle draft (the right answer, every other step) must not change the output.
            full = ids[:30] + without
            real_draft = engine.mtp_draft

            def oracle(token, all_positions=False):
                logits = real_draft(token, all_positions)
                position = len(engine.tokens) + 1
                if position < len(full) and position % 2:
                    logits = torch.full_like(logits, -1e4)
                    logits[full[position]] = 0
                return logits
            engine.mtp_draft = oracle
            engine.use_mtp = True
            engine.reset()
            with_oracle, _ = engine.generate(ids[:30], 24, greedy, eos=())
            oracle_accepted = engine.accepted
            stats = engine.metrics()
        finally:
            engine.close()
        assert prompt_suffix(engine, [ids[0] + 1] + ids[1:])[1] == 0 and engine.tokens == []

    scale = exact.abs().max().item()
    worst = (got - expected).abs().max().item() / scale
    agree = (got.argmax(-1) == expected.argmax(-1)).float().mean().item()
    mtp_worst = (got_mtp - expected_mtp).abs().max().item() / expected_mtp.abs().max().item()
    mtp_agree = (got_mtp.argmax(-1) == expected_mtp.argmax(-1)).float().mean().item()
    report = dict(dtype=args.dtype, positions=len(ids), max_rel_diff_vs_reference=worst, argmax_agreement=agree,
                  mtp_max_rel_diff=mtp_worst, mtp_argmax_agreement=mtp_agree, rollback_rel_diff=rollback_diff,
                  mtp_greedy_identical=with_mtp == without, mtp_drafts=drafts, mtp_accepted=accepted,
                  oracle_identical=with_oracle == without, oracle_accepted=oracle_accepted,
                  gpu_hits=stats['gpu_hits'], host_hits=stats['host_hits'], disk_reads=stats['disk_reads'],
                  speculative=stats['speculative'], prefetch_gate=stats['prefetch_gate'],
                  evictions=stats['evictions'])
    ok_mtp = with_mtp == without and drafts > 0 and with_oracle == without and oracle_accepted > 0
    if dtype == torch.float32:
        ok = worst <= 2e-4 and agree == 1 and mtp_worst <= 2e-4 and mtp_agree == 1 and rollback_diff <= 1e-5 and ok_mtp
    else:
        mine = (got - exact).abs().max().item() / scale
        theirs = (expected - exact).abs().max().item() / scale
        report.update(engine_err_vs_f32=mine, reference_err_vs_f32=theirs)
        scale_mtp = exact_mtp.abs().max().item()
        mtp_mine = (got_mtp - exact_mtp).abs().max().item() / scale_mtp
        mtp_theirs = (expected_mtp - exact_mtp).abs().max().item() / scale_mtp
        report.update(mtp_engine_err_vs_f32=mtp_mine, mtp_reference_err_vs_f32=mtp_theirs)
        ok = (mine <= 1.2 * theirs + 1e-3 and mtp_mine <= 1.2 * mtp_theirs + 1e-3 and rollback_diff <= 2e-2
              and with_oracle == without)
    print(json.dumps(report, indent=2))
    if not ok:
        raise SystemExit('PARITY FAILED')
    print('PARITY OK')


if __name__ == '__main__':
    main()
