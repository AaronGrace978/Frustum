"""Optional CPU experiment using an untrained, sparse Qwen3-Next checkpoint."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

from qwen_next_chat import QwenNext
from qwen_next_parity import tiny_config, save_checkpoint


@torch.inference_mode()
def main():
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--experts', type=int, choices=(8, 32, 64), default=64)
    args = parser.parse_args()
    if not 1 <= args.steps <= 256:
        parser.error('Use 1–256 steps.')
    torch.manual_seed(args.seed)
    cfg = tiny_config(Qwen3NextConfig)
    cfg.num_experts = args.experts
    ref = Qwen3NextForCausalLM(cfg).eval()
    for name, param in ref.named_parameters():
        if name.endswith(('A_log', 'dt_bias', 'norm.weight')):
            param.add_(torch.randn_like(param) * 0.1)
        else:
            param.copy_(torch.randn_like(param) * 0.15)
    tokens = torch.randint(cfg.vocab_size, (args.steps,)).tolist()
    report = dict(seed=args.seed, experts=args.experts, steps=args.steps)
    expected = None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        state = save_checkpoint(ref, cfg, path, torch.float32)
        dense = sum(v.numel() * v.element_size() for k, v in state.items()
                    if '.mlp.experts.' not in k and k != 'model.embed_tokens.weight')
        one = 3 * cfg.hidden_size * cfg.moe_intermediate_size * 4
        for name in ('off', 'default', 'gated'):
            with patch.dict(os.environ, FRUSTUM_NEXT_PREFETCH='0' if name == 'off' else '1',
                            FRUSTUM_PREFETCH_GATE='1' if name == 'gated' else '0',
                            FRUSTUM_PACKED_ROUTES='0', FRUSTUM_ADAPTIVE='0', FRUSTUM_COVERAGE='0'):
                engine = QwenNext(path, dense + 7 * one, 0, device='cpu', io_threads=2)
                try:
                    logits = torch.stack([engine.forward([token]) for token in tokens])
                finally:
                    engine.close()  # let any discarded background reads finish
                stats = engine.metrics()
                if expected is None:
                    expected = logits
                torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                report[name] = {k: stats[k] for k in
                                ('disk_reads', 'payload_bytes_read', 'speculative', 'prefetch_gate')}
    report['identical_logits'] = True
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
