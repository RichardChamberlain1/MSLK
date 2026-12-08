# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""AITER fmha rejection and routing tests.

Correctness is covered by the generic fmha test suite (test_forward.py,
test_backward.py) which exercises aiterF/aiterB via ALL_FW_OPS/ALL_BW_OPS.
"""

import pytest
import torch
from mslk.attention import fmha
from mslk.attention.fmha import rocm_aiter as aiter_fmha


def _aiter_available() -> bool:
    try:
        from mslk.aiter.common import is_aiter_available

        return is_aiter_available()
    except Exception:
        return False


def _is_gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", "").startswith("gfx950")


skip_no_aiter_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and _is_gfx950() and _aiter_available()),
    reason="requires AITER on gfx950",
)


@skip_no_aiter_gfx950
class TestAiterFmhaNotSupported:
    """Verify not_supported_reasons gates correctly."""

    def test_fw_rejects_dropout(self):
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(query=q, key=q, value=q, p=0.1)
        reasons = aiter_fmha.FwOp.not_supported_reasons(inp)
        assert any("dropout" in r.lower() for r in reasons)

    def test_fw_rejects_causal_cross_attn(self):
        q = torch.randn(1, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(
            query=q,
            key=k,
            value=v,
            attn_bias=fmha.LowerTriangularMask(),
        )
        reasons = aiter_fmha.FwOp.not_supported_reasons(inp)
        assert any("top-left" in r or "Lq != Lkv" in r for r in reasons), reasons

    def test_fw_rejects_packed_varlen(self):
        q = torch.randn(1, 64, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(
            query=q,
            key=q,
            value=q,
            attn_bias=fmha.attn_bias.BlockDiagonalCausalMask.from_seqlens([32, 32]),
        )
        reasons = aiter_fmha.FwOp.not_supported_reasons(inp)
        assert any("bias type" in r.lower() for r in reasons), reasons

    @pytest.mark.parametrize("backend", ["aiter", "mslk"])
    def test_dispatch_follows_routing(self, backend):
        from mslk.aiter.common import is_aiter_enabled
        from mslk.aiter.routing import force_backend

        if backend == "aiter" and not is_aiter_enabled("fmha"):
            pytest.skip("AITER fmha is switched off")
        from mslk.attention.fmha.dispatch import (
            _dispatch_bw,
            _dispatch_fw_priority_list,
        )

        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(query=q, key=q, value=q)
        with force_backend("fmha", backend):
            fw = _dispatch_fw_priority_list(inp, needs_gradient=True)
            bw = _dispatch_bw(inp, varlen_lse_packed=None)
        if backend == "aiter":
            assert fw[0] is aiter_fmha.FwOp and bw is aiter_fmha.BwOp
        else:
            assert aiter_fmha.FwOp not in fw and bw is not aiter_fmha.BwOp

    def test_dispatch_skips_tensor_bias(self):
        from mslk.aiter.routing import force_backend
        from mslk.attention.fmha.attn_bias import LowerTriangularMaskWithTensorBias
        from mslk.attention.fmha.dispatch import _dispatch_fw_priority_list

        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        bias = LowerTriangularMaskWithTensorBias(
            torch.zeros(1, 4, 32, 32, device="cuda", dtype=torch.bfloat16)
        )
        inp = fmha.Inputs(query=q, key=q, value=q, attn_bias=bias)
        with force_backend("fmha", "aiter"):
            assert aiter_fmha.FwOp not in _dispatch_fw_priority_list(inp, True)

    def test_dispatch_skips_mqa(self):
        from mslk.aiter.routing import force_backend
        from mslk.attention.fmha.dispatch import (
            _dispatch_bw,
            _dispatch_fw_priority_list,
        )

        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 1, 64, device="cuda", dtype=torch.bfloat16)
        k = k.expand(1, 32, 4, 64)
        inp = fmha.Inputs(query=q, key=k, value=k)
        with force_backend("fmha", "aiter"):
            assert aiter_fmha.FwOp not in _dispatch_fw_priority_list(inp, True)
            assert _dispatch_bw(inp, varlen_lse_packed=None) is not aiter_fmha.BwOp

    def test_bw_rejects_dropout(self):
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        inp = fmha.Inputs(query=q, key=q, value=q, p=0.1)
        reasons = aiter_fmha.BwOp.not_supported_reasons(inp)
        assert any("dropout" in r.lower() for r in reasons)


def test_seqlen_q_bucket():
    from mslk.attention.fmha.routing.fmha import seqlen_q_p2

    assert [seqlen_q_p2(n) for n in (1, 16, 17, 32, 33, 224, 2200)] == [
        16,
        16,
        32,
        32,
        64,
        256,
        4096,
    ]


def test_batch_heads_bucket():
    from mslk.attention.fmha.routing.fmha import batch_heads_max

    assert [
        batch_heads_max(n) for n in (1, 64, 65, 96, 97, 700, 769, 1200, 1537, 9000)
    ] == [64, 64, 96, 96, 128, 768, 1024, 1536, 2048, 12288]


def test_causal_routes_only_within_tuned_lengths(monkeypatch):
    import mslk.aiter.common as common
    import mslk.aiter.routing as routing
    from mslk.attention.fmha.routing import fmha as fmha_routing

    monkeypatch.setattr(common, "is_aiter_available", lambda: True)
    monkeypatch.setattr(common, "is_aiter_enabled", lambda op: True)
    monkeypatch.setattr(routing, "choose_backend", lambda *a, **k: "aiter")

    def use(causal, seqlen, seqlen_kv):
        return fmha_routing.should_use_aiter(
            direction="fwd",
            head_dim=128,
            dtype=torch.bfloat16,
            causal=causal,
            batch_heads=64,
            seqlen=seqlen,
            seqlen_kv=seqlen_kv,
            device=torch.device("cpu"),
        )

    assert use(True, 4096, 4096) and use(True, 3000, 4096)
    assert not use(True, 4096, 100) and not use(True, 100, 4096)
    assert use(False, 4096, 100)
