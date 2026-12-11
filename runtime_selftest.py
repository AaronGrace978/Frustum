"""Unit checks for frustum_runtime (v0.12): chunked vs per-step Gated DeltaNet, sampler, FP8 rounding.

    python runtime_selftest.py
"""
import torch
import torch.nn.functional as F

import frustum_runtime as rt


def delta_rule():
    torch.manual_seed(0)
    worst = 0.0
    for T in (9, 63, 64, 65, 150):
        H, dk, dv = 4, 16, 24
        q = F.normalize(torch.randn(T, H, dk, dtype=torch.float64), dim=-1) * dk ** -0.5
        k = F.normalize(torch.randn(T, H, dk, dtype=torch.float64), dim=-1)
        v = torch.randn(T, H, dv, dtype=torch.float64)
        g = -torch.rand(T, H, dtype=torch.float64) * 2
        beta = torch.rand(T, H, dtype=torch.float64)
        state = torch.randn(H, dk, dv, dtype=torch.float64)
        out1, s1, _ = rt._recurrent(q, k, v, g.exp(), beta, state, False)
        out2, s2 = rt._chunked(q, k, v, g, beta, state, 64)
        worst = max(worst, (out1 - out2.float()).abs().max().item(), (s1 - s2).abs().max().item())
    assert worst < 1e-6, worst  # out1 is float32; states agree to float64 rounding
    return worst


def sampler():
    logits = torch.tensor([0.0, 5.0, 4.0, -3.0])
    assert rt.Sampler()(logits) == 1
    draws = [rt.Sampler(1.0, top_k=2, seed=s)(logits) for s in range(200)]
    assert set(draws) <= {1, 2} and draws.count(1) > draws.count(2)
    draws = [rt.Sampler(1.0, top_p=0.5, seed=s)(logits) for s in range(50)]
    assert set(draws) == {1}
    return 'ok'


def fp8():
    if rt.FP8 is None:
        return 'unavailable'
    w = torch.randn(64, 256, dtype=torch.bfloat16) * 0.02
    scale = (w.float().abs().amax(-1) / 448).to(torch.bfloat16)
    q = (w.float() / scale.float()[:, None]).to(rt.FP8)
    back = q.to(torch.bfloat16) * scale[:, None]
    rel = ((back.float() - w.float()).norm() / w.float().norm()).item()
    assert rel < 0.05, rel
    return rel


if __name__ == '__main__':
    print('gated delta chunked vs per-step, max abs diff:', delta_rule())
    print('sampler:', sampler())
    print('fp8 relative weight error:', fp8())
    print('RUNTIME SELFTEST OK')
