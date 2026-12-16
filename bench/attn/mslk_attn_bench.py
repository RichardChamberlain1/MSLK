# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark MSLK's own attention kernels, on ROCm and CUDA alike.

Covers the attention entry points that run an MSLK kernel on both vendors:

- ``forward`` / ``backward``: ``memory_efficient_attention_forward`` and
  ``memory_efficient_attention_backward`` pinned to MSLK's kernel on each GPU,
  FlyDSL on ROCm and CUTLASS Blackwell on SM100. Without ``op=``, CUDA's
  default dispatch picks FlashAttention, which is not part of MSLK;
  ``--dispatch default`` times that default instead and prints the op it picks.
- ``decode_splitk``: one-token decode with grouped-query heads through
  ``triton_splitk.FwOp`` (Triton, same source on both).
- ``decode``: the same decode shapes through each GPU's decode kernel, the
  FlyDSL decoder on ROCm and CUTLASS Blackwell decode on SM100.
- ``decode_flysplitk``: the same shapes through FlyDSL's split-K decode
  (ROCm only; pair it with ``decode`` on SM100).
- ``merge``: ``merge_attentions`` (Triton, same source on both).
- ``mla_decode`` / ``mla_prefill``: ``mla_decode_fwd`` and ``mla_prefill_fwd``
  (Triton, same source on both).

Timing goes through ``mslk.bench.common.utils.do_bench`` with the rotating
buffer, so every call reads its inputs from HBM. Each case also reports its
relative error against an fp32 PyTorch reference.

Examples::

    python bench/attn/mslk_attn_bench.py
    python bench/attn/mslk_attn_bench.py --kernels forward,backward --seqlens 1024,4096
"""

import itertools
import math
from typing import Callable, Optional

import click
import torch
import torch.nn.functional as F
from mslk.attention import fmha
from mslk.attention.mla import mla_decode_fwd, mla_prefill_fwd
from mslk.bench.common.utils import BenchOptions, do_bench

ALL_KERNELS = (
    "forward",
    "backward",
    "decode_splitk",
    "decode",
    "decode_flysplitk",
    "merge",
    "mla_decode",
    "mla_prefill",
)

# DeepSeek-V3 MLA after weight absorption.
MLA_NUM_HEADS = 128
MLA_KV_LORA_RANK = 512
MLA_QK_HEAD_DIM = MLA_KV_LORA_RANK + 64


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float(
        (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
    )


def _report(
    name: str, shape: str, ms: float, err: float, flops: float, mem_bytes: float
) -> None:
    us = ms * 1e3
    print(
        f"{name:<12} {shape:<34} {us:>10.2f} {flops / (ms * 1e-3) / 1e12:>9.1f} "
        f"{mem_bytes / (ms * 1e-3) / 1e9:>9.1f} {err:>10.2e}"
    )


def _mslk_fmha_ops() -> tuple[type, type]:
    """MSLK's own forward/backward attention kernel on this GPU."""
    if torch.version.hip is not None:
        return fmha.flydsl.FwOp, fmha.flydsl.BwOp
    return fmha.cutlass_blackwell.FwOp, fmha.cutlass_blackwell.BwOp


def _mslk_decode_op() -> type:
    """MSLK's own one-token decode kernel on this GPU."""
    if torch.version.hip is not None:
        return fmha.flydsl_decoder.FwOp
    return fmha.cutlass_blackwell.FwOpDecode


def _sdpa_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    """fp32 attention on BMHK tensors, returned in BMHK."""
    out = F.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
        is_causal=causal,
    )
    return out.transpose(1, 2)


def _fmha_inputs(B: int, S: int, H: int, D: int, causal: bool, dtype: torch.dtype):
    q, k, v = (torch.randn(B, S, H, D, device="cuda", dtype=dtype) for _ in range(3))
    bias = fmha.attn_bias.LowerTriangularMask() if causal else None
    return q, k, v, bias


def _fmha_flops(B: int, S: int, H: int, D: int, causal: bool) -> float:
    return 4 * B * H * S * S * D * (0.5 if causal else 1.0)


def _supported(op: type, inp: fmha.Inputs) -> Optional[str]:
    if not op.is_available():
        return f"{op.NAME} unavailable"
    reasons = op.not_supported_reasons(inp)
    return "; ".join(reasons) if reasons else None


def bench_forward(B, S, H, D, causal, dtype, opts, pinned: bool = True) -> None:
    fw, _ = _mslk_fmha_ops()
    q, k, v, bias = _fmha_inputs(B, S, H, D, causal, dtype)
    shape = f"B={B} S={S} H={H} D={D}{' causal' if causal else ''}"
    inp = fmha.Inputs(query=q, key=k, value=v, attn_bias=bias)
    if pinned:
        skip = _supported(fw, inp)
        if skip:
            print(f"{'forward':<12} {shape:<34} skipped: {skip}")
            return
    else:
        fw = None
        picked = fmha.dispatch._dispatch_fw(inp, False).NAME
        print(f"dispatch     forward {shape} -> {picked}")

    def fn(q, k, v):
        return fmha.memory_efficient_attention_forward(q, k, v, bias, op=fw)

    err = _rel_err(fn(q, k, v), _sdpa_ref(q, k, v, causal))
    ms = do_bench(fn, (q, k, v), opts)
    mem = 4 * B * S * H * D * q.element_size()
    _report("forward", shape, ms, err, _fmha_flops(B, S, H, D, causal), mem)


def bench_backward(B, S, H, D, causal, dtype, opts, pinned: bool = True) -> None:
    fw, bw = _mslk_fmha_ops()
    q, k, v, bias = _fmha_inputs(B, S, H, D, causal, dtype)
    shape = f"B={B} S={S} H={H} D={D}{' causal' if causal else ''}"
    inp = fmha.Inputs(query=q, key=k, value=v, attn_bias=bias)
    if pinned:
        skip = _supported(fw, inp) or _supported(bw, inp)
        if skip:
            print(f"{'backward':<12} {shape:<34} skipped: {skip}")
            return
    else:
        fw, bw = None, None
        picked_fw = fmha.dispatch._dispatch_fw(inp, True).NAME
        picked_bw = fmha.dispatch._dispatch_bw(inp, None).NAME
        print(f"dispatch     backward {shape} -> {picked_fw} / {picked_bw}")

    out, lse = fmha.memory_efficient_attention_forward_requires_grad(
        q, k, v, bias, op=fw
    )
    grad = torch.randn_like(out)

    def fn(grad, out, lse, q, k, v):
        return fmha.memory_efficient_attention_backward(
            grad, out, lse, q, k, v, bias, op=bw
        )

    dq, dk, dv = fn(grad, out, lse, q, k, v)
    qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
    _sdpa_ref(qr, kr, vr, causal).backward(grad.float())
    err = max(_rel_err(a, b.grad) for a, b in ((dq, qr), (dk, kr), (dv, vr)))

    ms = do_bench(fn, (grad, out, lse, q, k, v), opts)
    # The usual 2.5x of the forward: five GEMMs in place of two.
    flops = 2.5 * _fmha_flops(B, S, H, D, causal)
    mem = 8 * B * S * H * D * q.element_size()
    _report("backward", shape, ms, err, flops, mem)


def bench_decode(
    name: str, op: type, B: int, Mk: int, Hq: int, Hkv: int, D: int, dtype, opts
) -> None:
    """One query token per sequence against a padded KV cache of Mk tokens.

    The inference decode layout: B sequences packed into one formal batch, keys
    padded to Mk per sequence and described by a
    BlockDiagonalCausalWithOffsetPaddedKeysMask. Grouped-query heads use the
    BMGHK layout: G = Hkv groups of Hq // Hkv query heads sharing one KV head.
    K and V are passed with a single head per group and expanded inside the
    timed call, so the rotating buffer copies the real KV cache and the kernels
    still see stride-0 (shared) heads.
    """
    shape = f"B={B} KV={Mk} Hq={Hq} Hkv={Hkv} D={D}"
    H = Hq // Hkv
    q = torch.randn(1, B, Hkv, H, D, device="cuda", dtype=dtype)
    k, v = (torch.randn(1, B * Mk, Hkv, 1, D, device="cuda", dtype=dtype) for _ in "kv")
    full = (1, B * Mk, Hkv, H, D)
    bias = fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(
        q_seqlen=[1] * B, kv_padding=Mk, kv_seqlen=[Mk] * B
    )
    skip = _supported(
        op,
        fmha.Inputs(query=q, key=k.expand(full), value=v.expand(full), attn_bias=bias),
    )
    if skip:
        print(f"{name:<12} {shape:<34} skipped: {skip}")
        return

    def fn(q, k, v):
        return fmha.memory_efficient_attention_forward(
            q, k.expand(full), v.expand(full), bias, op=op
        )

    def per_seq(t: torch.Tensor, m: int) -> torch.Tensor:
        """[1, B*m, Hkv, 1 or H, D] -> [B, m, Hq, D] in fp32."""
        return t.expand(1, B * m, Hkv, H, D).reshape(B, m, Hq, D).float()

    ref = _sdpa_ref(per_seq(q, 1), per_seq(k, Mk), per_seq(v, Mk), False)
    err = _rel_err(per_seq(fn(q, k, v), 1), ref)
    ms = do_bench(fn, (q, k, v), opts)
    flops = 4 * B * Hq * Mk * D
    mem = (2 * B * Mk * Hkv * D + 2 * B * Hq * D) * q.element_size()
    _report(name, shape, ms, err, flops, mem)


def bench_merge(num_splits: int, B: int, M: int, H: int, D: int, opts) -> None:
    attn = torch.randn(num_splits, B, M, H, D, device="cuda", dtype=torch.float32)
    lse = torch.randn(num_splits, B, H, M, device="cuda", dtype=torch.float32)

    def fn(attn, lse):
        return fmha.merge_attentions(attn, lse, write_lse=True)

    out, _ = fn(attn, lse)
    weights = torch.softmax(lse, dim=0).permute(0, 1, 3, 2).unsqueeze(-1)
    err = _rel_err(out, (weights * attn).sum(0))

    ms = do_bench(fn, (attn, lse), opts)
    shape = f"splits={num_splits} B={B} M={M} H={H} D={D}"
    mem = (attn.numel() + lse.numel()) * 4 + (B * M * H * (D + 1)) * 4
    _report("merge", shape, ms, err, 0.0, mem)


def _mla_paged_kv(batch: int, ctx_len: int):
    """Latent KV cache scattered over pages of one token (as in the tests)."""
    kv = torch.randn(batch, ctx_len, MLA_QK_HEAD_DIM, device="cuda") * 0.1
    kv = kv.to(torch.bfloat16)
    num_pages = batch * ctx_len
    block_tables = torch.randperm(num_pages, device="cuda", dtype=torch.int32).view(
        batch, ctx_len
    )
    kv_buffer = torch.empty(
        num_pages, 1, 1, MLA_QK_HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    kv_buffer[block_tables.reshape(-1).long(), 0, 0] = kv.reshape(-1, MLA_QK_HEAD_DIM)
    seqused_k = torch.full((batch,), ctx_len, device="cuda", dtype=torch.int32)
    return kv, kv_buffer, block_tables, seqused_k


def _mla_ref(
    q: torch.Tensor, kv: torch.Tensor, scale: float, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    """q: [batch, q_len, H, Dqk]; kv: [batch, ctx, Dqk]."""
    k = kv.float()
    scores = torch.einsum("bqhd,bkd->bqhk", q.float(), k) * scale
    if mask is not None:
        scores.masked_fill_(mask[None, :, None, :].logical_not(), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bqhk,bkd->bqhd", probs, k[..., :MLA_KV_LORA_RANK])


def bench_mla_decode(batch: int, ctx_len: int, opts) -> None:
    kv, kv_buffer, block_tables, seqused_k = _mla_paged_kv(batch, ctx_len)
    q = (torch.randn(batch, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, device="cuda") * 0.1).to(
        torch.bfloat16
    )
    cu_seqlens_q = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
    scale = 1.0 / math.sqrt(MLA_QK_HEAD_DIM)

    def fn(q, kv_buffer, block_tables, cu_seqlens_q, seqused_k):
        return mla_decode_fwd(q, kv_buffer, block_tables, cu_seqlens_q, seqused_k)

    args = (q, kv_buffer, block_tables, cu_seqlens_q, seqused_k)
    err = _rel_err(fn(*args), _mla_ref(q.unsqueeze(1), kv, scale, None).squeeze(1))
    ms = do_bench(fn, args, opts)
    flops = 2 * batch * MLA_NUM_HEADS * ctx_len * (MLA_QK_HEAD_DIM + MLA_KV_LORA_RANK)
    mem = kv_buffer.numel() * kv_buffer.element_size()
    _report("mla_decode", f"batch={batch} ctx={ctx_len}", ms, err, flops, mem)


def bench_mla_prefill(batch: int, ctx_len: int, q_len: int, opts) -> None:
    kv, kv_buffer, block_tables, seqused_k = _mla_paged_kv(batch, ctx_len)
    q = (
        torch.randn(batch * q_len, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, device="cuda") * 0.1
    ).to(torch.bfloat16)
    cu_seqlens_q = torch.arange(
        0, batch * q_len + 1, q_len, device="cuda", dtype=torch.int32
    )
    scale = 1.0 / math.sqrt(MLA_QK_HEAD_DIM)

    def fn(q, kv_buffer, block_tables, cu_seqlens_q, seqused_k):
        return mla_prefill_fwd(q, kv_buffer, block_tables, cu_seqlens_q, seqused_k)

    args = (q, kv_buffer, block_tables, cu_seqlens_q, seqused_k)
    # Query token i sees the context up to its own position, at the end of it.
    mask = torch.ones(q_len, ctx_len, dtype=torch.bool, device="cuda").tril(
        diagonal=ctx_len - q_len
    )
    ref = _mla_ref(q.view(batch, q_len, MLA_NUM_HEADS, -1), kv, scale, mask)
    err = _rel_err(fn(*args), ref.reshape(batch * q_len, MLA_NUM_HEADS, -1))
    ms = do_bench(fn, args, opts)
    visible = q_len * ctx_len - q_len * (q_len - 1) / 2
    flops = 2 * batch * MLA_NUM_HEADS * visible * (MLA_QK_HEAD_DIM + MLA_KV_LORA_RANK)
    mem = (kv_buffer.numel() + q.numel()) * 2 + batch * q_len * MLA_NUM_HEADS * 512 * 2
    shape = f"batch={batch} ctx={ctx_len} q_len={q_len}"
    _report("mla_prefill", shape, ms, err, flops, mem)


@click.command()
@click.option(
    "--kernels",
    default=",".join(ALL_KERNELS),
    help=f"Comma separated subset of: {', '.join(ALL_KERNELS)}.",
)
@click.option("--batch", default="1,8", help="Comma separated batch sizes (fmha).")
@click.option("--seqlens", default="1024,4096", help="Comma separated S (fmha).")
@click.option("--heads", default=16, type=int, help="Number of heads (fmha).")
@click.option("--head-dims", default="64,128", help="Comma separated D (fmha).")
@click.option("--dtype", type=click.Choice(["bf16", "f16"]), default="bf16")
@click.option(
    "--dispatch",
    type=click.Choice(["mslk", "default"]),
    default="mslk",
    help="forward/backward: pin MSLK's kernel with op= (mslk) or let the "
    "dispatcher choose (default); the chosen op is printed per shape.",
)
@click.option("--decode-batch", default="1,16,64", help="Comma separated B (decode).")
@click.option(
    "--decode-kv", default="1024,4096,16384", help="Comma separated KV length (decode)."
)
@click.option(
    "--decode-heads",
    default="32:8,64:8",
    help="Comma separated query:KV head counts (decode).",
)
@click.option("--decode-head-dim", default=128, type=int, help="D (decode).")
@click.option(
    "--cuda-graph/--no-cuda-graph", default=True, help="Time CUDA-graph replays."
)
@click.option(
    "--rotating-buffer/--no-rotating-buffer",
    default=True,
    help="Rotate input copies so every call reads HBM.",
)
def main(
    kernels: str,
    batch: str,
    seqlens: str,
    heads: int,
    head_dims: str,
    dtype: str,
    dispatch: str,
    decode_batch: str,
    decode_kv: str,
    decode_heads: str,
    decode_head_dim: int,
    cuda_graph: bool,
    rotating_buffer: bool,
) -> None:
    selected = [k.strip() for k in kernels.split(",") if k.strip()]
    unknown = set(selected) - set(ALL_KERNELS)
    if unknown:
        raise click.BadParameter(f"unknown kernels: {sorted(unknown)}")
    opts = BenchOptions(cuda_graph=cuda_graph, rotating_buffer=rotating_buffer)
    torch_dtype = {"bf16": torch.bfloat16, "f16": torch.float16}[dtype]
    fmha_cases = list(
        itertools.product(
            [int(b) for b in batch.split(",")],
            [int(s) for s in seqlens.split(",")],
            [int(d) for d in head_dims.split(",")],
            (False, True),
        )
    )

    pinned = dispatch == "mslk"
    decode_cases = list(
        itertools.product(
            [int(b) for b in decode_batch.split(",")],
            [int(m) for m in decode_kv.split(",")],
            [tuple(int(h) for h in hh.split(":")) for hh in decode_heads.split(",")],
        )
    )

    header = ("Kernel", "Shape", "us", "TFLOPS", "GB/s", "RelErr")
    print("{:<12} {:<34} {:>10} {:>9} {:>9} {:>10}".format(*header))
    benches: dict[str, Callable[[], None]] = {
        "forward": lambda: [
            bench_forward(B, S, heads, D, c, torch_dtype, opts, pinned)
            for B, S, D, c in fmha_cases
        ],
        "backward": lambda: [
            bench_backward(B, S, heads, D, c, torch_dtype, opts, pinned)
            for B, S, D, c in fmha_cases
        ],
        "decode_splitk": lambda: [
            bench_decode(
                "decode_splitk",
                fmha.triton_splitk.FwOp,
                B,
                Mk,
                Hq,
                Hkv,
                decode_head_dim,
                torch_dtype,
                opts,
            )
            for B, Mk, (Hq, Hkv) in decode_cases
        ],
        "decode": lambda: [
            bench_decode(
                "decode",
                _mslk_decode_op(),
                B,
                Mk,
                Hq,
                Hkv,
                decode_head_dim,
                torch_dtype,
                opts,
            )
            for B, Mk, (Hq, Hkv) in decode_cases
        ],
        "decode_flysplitk": lambda: [
            bench_decode(
                "decode_flysplitk",
                fmha.flydsl_splitk.FwOp,
                B,
                Mk,
                Hq,
                Hkv,
                decode_head_dim,
                torch_dtype,
                opts,
            )
            for B, Mk, (Hq, Hkv) in decode_cases
        ],
        "merge": lambda: [bench_merge(n, 4, 1024, 16, 128, opts) for n in (2, 8)],
        "mla_decode": lambda: [
            bench_mla_decode(b, ctx, opts)
            for b, ctx in itertools.product((1, 16, 64), (1024, 4096))
        ],
        "mla_prefill": lambda: [
            bench_mla_prefill(b, ctx, ql, opts)
            for b, ctx, ql in ((1, 4096, 4096), (4, 4096, 1024), (16, 2048, 256))
        ],
    }
    for name in selected:
        benches[name]()

    print(f"\nHardware: {torch.cuda.get_device_name()}")
    print("Benchmark Settings:")
    print(f"    CUDA graph: {cuda_graph}")
    print(f"    Buffer rotation: {rotating_buffer}")
    fw, bw = _mslk_fmha_ops()
    if pinned:
        print(f"    forward/backward ops: {fw.NAME} / {bw.NAME}")
    else:
        print("    forward/backward ops: dispatcher default (see dispatch lines)")
    print(f"    decode op: {_mslk_decode_op().NAME}")


if __name__ == "__main__":
    main()
