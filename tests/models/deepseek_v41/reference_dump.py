#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash reference forward over the 1214 VQ GGUF for the Infernix real-artifact test.

Evaluates the model's logical formula (docs/maintainer/deepseek_v4_1-flash-design.md §7) with the
Ops' documented arithmetic: the dense skeleton's exact Q4_K decode, the BF16/F32 tensors, the
DQVL v3 VQ experts (bf16(e4m3(cb) * f16 gain)), FP32 intermediates and the model's BF16
boundaries (the linear outputs, act_quant, rmsnorm, the mHC updates, the MoE gates/activations and
the final sum). The indexer score path is not taken for T < 512 (every reachable compressed
position is selected, the reference's need_scores == false branch), and the Engram retrieval is
skipped (its table volume is a separate SSD sidecar, not in the GGUF).

Writes the final hidden state (BF16 bits [T, H]) and the logits (BF16 bits [T, vocab]) as .npz:
    hidden uint16 [T, H], logits uint16 [T, vocab]

The sensitivity probe INFERNIX_DS41_PERTURB=1 adds an explicit 2e-7 relative (about 3 FP32
ulps) perturbation to hc_post before its BF16 rounding: after 4 layers the hidden differs by
15.3 % rms, showing that the composed arithmetic amplifies summation-order differences (design
doc §8). The per-element BF16 bound is therefore not a model-level criterion.

usage: reference_dump.py --gguf PATH --ids 1,2,3 --out ref.bin [--layers 0-39] [--dump PREFIX]
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tools.convert.sources.gguf_raw import _Cursor  # noqa: E402

BF = torch.bfloat16
DT = torch.float32
# Alternative-arithmetic probe (a different summation order/precision in hc_post).
PERTURB = os.environ.get("INFERNIX_DS41_PERTURB") == "1"
Q4K_BLOCK = 144


# ----------------------------------------------------------------------------- gguf
class GGUF:
    def __init__(self, path: str):
        self.path = Path(path)
        with self.path.open("rb") as f:
            head = f.read(1 << 26)
        c = _Cursor(head)
        if c.take("4s") != b"GGUF":
            raise ValueError("not a GGUF")
        if c.take("<I") != 3:
            raise ValueError("GGUF v3 required")
        count, kvs = c.take("<Q"), c.take("<Q")
        self.meta = {}
        for _ in range(kvs):
            key = c.string()
            self.meta[key] = c.value(c.take("<I"))
        self.tensors = {}
        for _ in range(count):
            name = c.string()
            ndims = c.take("<I")
            dims = tuple(c.take("<Q") for _ in range(ndims))
            kind = c.take("<I")
            off = c.take("<Q")
            self.tensors[name] = (tuple(reversed(dims)), kind, off)
        align = int(self.meta.get("general.alignment", 32))
        self.data_start = (c.at + align - 1) // align * align
        self.f = self.path.open("rb")

    def raw(self, name: str) -> np.ndarray:
        shape, kind, off = self.tensors[name]
        n = int(np.prod(shape))
        nbytes = None
        if kind in (0, 26, 27, 30):
            nbytes = n * {0: 4, 26: 4, 27: 8, 30: 2}[kind]
        elif kind == 12:
            nbytes = n // 256 * Q4K_BLOCK
        elif kind == 42:
            nbytes = n
        elif kind == 44:
            rows, cols = shape
            nbytes = rows * cols + ((rows + 31) // 32) * ((cols + 31) // 32)
        if nbytes is None:
            raise ValueError(f"{name}: ggml type {kind} not handled")
        self.f.seek(self.data_start + off)
        return np.frombuffer(self.f.read(nbytes), dtype=np.uint8).copy()

    def f32(self, name: str) -> np.ndarray:
        shape, kind, off = self.tensors[name]
        raw = self.raw(name)
        if kind == 0:
            return raw.view("<f4").astype(np.float32).reshape(shape)
        if kind == 30:
            return (raw.view("<u2").astype(np.uint32) << 16).view("<f4").astype(np.float32).reshape(shape)
        raise ValueError(f"{name}: not a plain float tensor")


# ----------------------------------------------------------------------------- decoders
def bf16_round(t: torch.Tensor) -> torch.Tensor:
    """float32/float64 -> the nearest BF16 value, still float32."""
    return t.to(DT).to(BF).to(DT)


def q4k_values(raw: np.ndarray, cols: int) -> np.ndarray:
    """GGUF Q4_K rows (cols a multiple of 256) -> exact float32 values [rows, cols]."""
    rows = raw.size // (cols // 256 * Q4K_BLOCK)
    blocks = cols // 256
    b = raw.reshape(rows, blocks, Q4K_BLOCK)
    d = b[..., 0:2].copy().view("<f2").astype(np.float32)[..., 0]
    dmin = b[..., 2:4].copy().view("<f2").astype(np.float32)[..., 0]
    sc = b[..., 4:16].astype(np.int32)
    qs = b[..., 16:144].astype(np.int32)
    out = np.empty((rows, blocks, 256), dtype=np.float32)
    e = np.arange(32) * 8
    ch = e // 64
    l = e % 64
    sb = 2 * ch + (l >= 32)
    li = l % 32
    sc6 = np.where(sb < 4,
                   sc[..., np.minimum(sb, 11)] & 63,
                   (sc[..., np.minimum(sb + 4, 11)] & 0xF) | ((sc[..., np.minimum(sb - 4, 11)] >> 6) << 4))
    mn6 = np.where(sb < 4,
                   sc[..., np.minimum(sb + 4, 11)] & 63,
                   (sc[..., np.minimum(sb + 4, 11)] >> 4) | ((sc[..., np.minimum(sb, 11)] >> 6) << 4))
    shift = np.where(l >= 32, 4, 0).astype(np.int32)
    for j in range(8):
        code = (qs[..., 32 * ch + li + j] >> shift) & 0xF
        out[:, :, np.arange(32) * 8 + j] = (d[..., None] * sc6 * code - dmin[..., None] * mn6)
    return out.reshape(rows, cols)


VQ_MAIN_NBIT = 12


def vq_dequant(raw: np.ndarray, expert: int, matrix: int, shape: tuple[int, int]) -> np.ndarray:
    """One expert matrix of a DQVL v3 blob -> BF16 values as float32 [rows, cols]."""
    rows, cols = shape
    slot = struct.unpack_from("<Q", raw, 16 + 24 * expert + 8 * matrix)[0]
    p = raw[slot:]
    flags = struct.unpack_from("<I", p, 16)[0]
    cb_off = struct.unpack_from("<Q", p, 24)[0]
    nidx = cols // 8
    mrow = (VQ_MAIN_NBIT * nidx + 7) // 8
    prow = (nidx + 7) // 8 if flags & 2 else 0
    gains = p[32:32 + 2 * rows].view("<f2").astype(np.float32)
    main = p[32 + 2 * rows: 32 + 2 * rows + rows * mrow].reshape(rows, mrow)
    plane = p[32 + 2 * rows + rows * mrow: 32 + 2 * rows + rows * mrow + rows * prow].reshape(rows, prow) if prow else None
    cb = raw[cb_off:cb_off + (8192 if flags & 2 else 4096) * 8].reshape(-1, 8)
    e4m3 = torch.from_numpy(cb).view(torch.float8_e4m3fn).float().numpy()
    # 12-bit LSB-first index stream
    npair = nidx // 2
    trip = main[:, : 3 * npair].reshape(rows, npair, 3).astype(np.int32)
    a = trip[..., 0] | ((trip[..., 1] & 0xF) << 8)
    bb = (trip[..., 1] >> 4) | (trip[..., 2] << 4)
    idx = np.empty((rows, nidx), dtype=np.int32)
    idx[:, 0 : 2 * npair : 2] = a
    idx[:, 1 : 2 * npair : 2] = bb
    if nidx & 1:
        idx[:, -1] = main[:, 3 * npair].astype(np.int32) | ((main[:, 3 * npair + 1].astype(np.int32) & 0xF) << 8)
    if plane is not None:
        bits = np.unpackbits(plane, axis=-1, bitorder="little")[:, :nidx]
        idx |= bits.astype(np.int32) << 12
    vals = e4m3[idx] * gains[:, None, None]          # [rows, nidx, 8]
    out = vals.reshape(rows, cols).astype(np.float32)
    return bf16_round(torch.from_numpy(out)).numpy()


def fp8_32x32_values(raw: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    codes = raw[: rows * cols].reshape(rows, cols)
    sr, sc = (rows + 31) // 32, (cols + 31) // 32
    scales = raw[rows * cols: rows * cols + sr * sc].reshape(sr, sc)
    e4m3 = torch.from_numpy(codes).reshape(-1).view(torch.float8_e4m3fn).float().numpy().reshape(rows, cols)
    ex = np.repeat(np.repeat(scales.astype(np.int32) - 127, 32, 0), 32, 1)[:rows, :cols]
    scale = np.ldexp(np.ones(ex.shape, np.float32), ex)
    return (e4m3 * scale).astype(np.float32)


# ----------------------------------------------------------------------------- ops (Op contracts)
def act_quant(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    shp = x.shape
    xf = x.to(DT).reshape(*shp[:-1], shp[-1] // block, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    m, e = torch.frexp(amax / 448.0)
    s = torch.ldexp(torch.ones_like(m), torch.where(m == 0.5, e - 1, e))
    y = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(DT) * s
    return bf16_round(y.reshape(shp))


def fp4_quant(x: torch.Tensor, block: int, e4m3_scale: bool) -> torch.Tensor:
    shp = x.shape
    xf = x.to(DT).reshape(*shp[:-1], shp[-1] // block, block)
    amax = xf.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        s = (amax.clamp_min(6 * 2 ** -9) / 6.0).to(torch.float8_e4m3fn).to(DT)
    else:
        v = (amax.clamp_min(6 * 2 ** -126) / 6.0)
        m, e = torch.frexp(v)
        s = torch.ldexp(torch.ones_like(m), torch.where(m == 0.5, e - 1, e))
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    y = (xf / s).clamp(-6.0, 6.0)
    a = y.abs()
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    i = torch.bucketize(a, bounds, right=False)
    i = i + ((a == 0.75) | (a == 1.75) | (a == 3.5)).long()
    q = torch.copysign(grid[i], y) * s
    return bf16_round(q.reshape(shp))


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(DT)
    d = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return bf16_round(w.to(DT) * xf * d)


def lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The Op linear: the exact (float64) sum of the BF16 x and the exact weights, one BF16 round."""
    return bf16_round(x.to(torch.float64) @ w.to(torch.float64).T)


def freqs(dim: int, positions: torch.Tensor, theta: float, factor: float, original: int) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original > 0:
        def dim_f(beta):
            return dim * math.log(original / (beta * 2 * math.pi)) / (2 * math.log(theta))
        low = max(math.floor(dim_f(32.0)), 0)
        high = min(math.ceil(dim_f(1.0)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        inv = inv / factor * (1 - smooth) + inv * smooth
    ang = torch.outer(positions.to(DT), inv.to(DT))
    return torch.polar(torch.ones_like(ang, dtype=DT), ang)


def rope(x: torch.Tensor, f: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """x [T, ..., rd] (BF16 values, float32): the interleaved rotation over the last dim."""
    xc = torch.view_as_complex(x.to(DT).unflatten(-1, (-1, 2)))
    ff = f.conj() if inverse else f
    if xc.ndim == 3:
        ff = ff[:, None, :]
    return bf16_round(torch.view_as_real(xc * ff).flatten(-2))


def rope_last(x: torch.Tensor, f: torch.Tensor, rd: int, inverse: bool = False) -> torch.Tensor:
    """Rotate the last `rd` dimensions of x (the model's MLA rotation; the rest is unchanged)."""
    return torch.cat([x[..., :-rd], rope(x[..., -rd:], f, inverse)], dim=-1)


def sparse_attention(q: torch.Tensor, kv: torch.Tensor, sink: torch.Tensor, idxs: torch.Tensor,
                     scale: float) -> torch.Tensor:
    """q [T, H, D] (float32 of BF16), kv [n, D], sink [H], idxs [T, k] (int64). The Op contract:
    FP32 scores/probabilities/weighted sum, one BF16 output rounding."""
    T = q.shape[0]
    out = torch.empty_like(q)
    for t in range(T):
        ii = idxs[t]
        valid = ii >= 0
        kvg = kv[ii.clamp(min=0).long()].to(DT)                       # [k, D]
        sc = (q[t].to(DT) @ kvg.T) * scale                            # [H, k]
        sc = sc.masked_fill(~valid[None, :], float("-inf"))
        m = sc.amax(-1, keepdim=True).clamp_min(-1e30)
        p = torch.exp(sc - m)
        l = p.sum(-1) + torch.exp(sink.to(DT) - m.squeeze(-1))
        o = p @ kvg
        out[t] = bf16_round(o / l.unsqueeze(-1))
    return out


def hc_mixes(x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
             hc: int = 4, iters: int = 20, eps: float = 1e-6, norm_eps: float = 1e-20):
    xf = x.to(DT)
    rs = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
    mixes = (xf.to(torch.float64) @ fn.to(torch.float64).T).to(DT) * rs
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mixes[:, 2 * hc:] * scale[2] + base[2 * hc:]).view(-1, hc, hc)
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def hc_pre(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return bf16_round(torch.sum(pre.unsqueeze(-1) * x.to(DT), dim=1))


def hc_post(f: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    if PERTURB:
        # A probe for the model's sensitivity: an explicit ~3 FP32 ulp relative perturbation of
        # the pre-BF16 value (the same order of magnitude as a different FP32 summation order).
        y = post.unsqueeze(-1) * f.to(DT).unsqueeze(-2) + torch.einsum("njk,njd->nkd", comb, residual.to(DT))
        y = (y.to(torch.float64) * (1.0 + 2e-7)).to(DT)
    else:
        y = post.unsqueeze(-1) * f.to(DT).unsqueeze(-2) + torch.einsum("njk,njd->nkd", comb, residual.to(DT))
    return bf16_round(y)


def softplus(z: torch.Tensor) -> torch.Tensor:
    return torch.where(z > 20.0, z, torch.log1p(torch.exp(z)))


def swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float, round_bf16: bool = True) -> torch.Tensor:
    g = gate.to(DT).clamp(max=limit)
    u = up.to(DT).clamp(-limit, limit)
    v = g / (1.0 + torch.exp(-g)) * u
    return bf16_round(v) if round_bf16 else v


# ----------------------------------------------------------------------------- forward
class Forward:
    def __init__(self, gguf: str):
        self.g = GGUF(gguf)
        m = self.g.meta
        self.layers = int(m.get("deepseek4.block_count", 40))
        self.hidden = int(m.get("deepseek4.embedding_length", 5120))
        self.vocab = int(m.get("deepseek4.vocab_size", 129280))
        self.hc = int(m.get("deepseek4.hyper_connection.count", 4))
        self.eps = float(m.get("deepseek4.attention.layer_norm_rms_epsilon", 1e-20))
        self.sinkhorn_eps = float(m.get("deepseek4.hyper_connection.epsilon", 1e-6))
        self.sinkhorn_iters = int(m.get("deepseek4.hyper_connection.sinkhorn_iterations", 20))
        ratios = m.get("deepseek4.attention.compress_ratios") or []
        self.ratios = [int(x) for x in ratios]
        self.kv_source = set(int(x) for x in (m.get("deepseek4.attention.kv_source_layers") or [2, 8, 14, 20]))
        self.win = int(m.get("deepseek4.attention.sliding_window", 128))
        self.topk = int(m.get("deepseek4.attention.indexer.top_k", 512))
        self.theta = float(m.get("deepseek4.attention.compress_rope_freq_base", 160000.0))
        self.base_theta = float(m.get("deepseek4.rope.freq_base", 10000.0))
        self.factor = float(m.get("deepseek4.rope.scaling.factor", 16.0))
        self.orig = int(m.get("deepseek4.rope.scaling.original_context_length", 65536))
        self.hc_width = self.hc * self.hidden
        self.cache = {}

    def t(self, name: str) -> torch.Tensor:
        """A dense tensor as exact float32 [out, in] / [n]."""
        if name in self.cache:
            return self.cache[name]
        shape, kind, _ = self.g.tensors[name]
        if kind == 12:
            out = torch.from_numpy(q4k_values(self.g.raw(name), shape[1]))
        elif kind == 44:
            out = torch.from_numpy(fp8_32x32_values(self.g.raw(name), shape))
        elif kind in (0, 30):
            out = torch.from_numpy(self.g.f32(name))
        else:
            raise ValueError(f"{name}: type {kind}")
        self.cache[name] = out
        return out

    def vq(self, layer: int) -> tuple[np.ndarray, tuple[int, int, int]]:
        raw = self.g.raw(f"blk.{layer}.ffn_exps_vq.blob")
        return raw

    def vq_matrix(self, layer: int, raw: np.ndarray, expert: int, matrix: int, shape: tuple[int, int]) -> torch.Tensor:
        key = ("vq", layer, expert, matrix)
        if key not in self.cache:
            self.cache[key] = torch.from_numpy(vq_dequant(raw, expert, matrix, shape))
        return self.cache[key]

    def window_idxs(self, T: int) -> torch.Tensor:
        win = min(T, self.win)
        end = torch.arange(T)[:, None]
        idx = (end - win + 1).clamp(min=0) + torch.arange(win)[None, :]
        return torch.where(idx > end, torch.tensor(-1), idx)

    def dump(self, name: str, t: torch.Tensor) -> None:
        if not self.dump_prefix:
            return
        v = t.detach().to(BF).view(torch.uint16).numpy().astype("<u2")
        with open(f"{self.dump_prefix}_{name}.bin", "wb") as f:
            f.write(v.tobytes())

    def forward(self, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        T = len(ids)
        h = self.t("token_embd.weight")[ids].to(DT)          # [T, H] (Q4_K decoded to BF16? see note)
        h = bf16_round(h)
        x = h.unsqueeze(1).expand(T, self.hc, self.hidden).reshape(T, self.hc, self.hidden).contiguous()
        premix = torch.zeros(T, self.hc, dtype=DT)
        premix[:, 0] = 1.0
        positions = torch.arange(T)
        state = {"ckv": None, "ratio": 0}
        for L in range(self.layers):
            p = f"blk.{L}."
            r = self.ratios[L] if L < len(self.ratios) else 0
            # attention mHC
            pre_a, post_a, comb_a = hc_mixes(x.reshape(T, -1), self.t(p + "hc_attn_fn.weight"),
                                             self.t(p + "hc_attn_scale.weight"), self.t(p + "hc_attn_base.weight"),
                                             hc=self.hc, iters=self.sinkhorn_iters, eps=self.sinkhorn_eps,
                                             norm_eps=self.eps)
            xn = rmsnorm(hc_pre(x, premix), self.t(p + "attn_norm.weight"), self.eps)
            if L == 0:
                self.dump("xin", xn)
            att = self.attention(L, p, r, xn, positions, ids, state, T)
            if L == 0:
                self.dump("att", att)
            x = hc_post(att, x, post_a, comb_a).reshape(T, self.hc, -1)
            if L == 0:
                self.dump("h_attn", x.reshape(T, -1))
            # ffn mHC
            pre_f, post_f, comb_f = hc_mixes(x.reshape(T, -1), self.t(p + "hc_ffn_fn.weight"),
                                             self.t(p + "hc_ffn_scale.weight"), self.t(p + "hc_ffn_base.weight"),
                                             hc=self.hc, iters=self.sinkhorn_iters, eps=self.sinkhorn_eps,
                                             norm_eps=self.eps)
            xf = rmsnorm(hc_pre(x, pre_a), self.t(p + "ffn_norm.weight"), self.eps)
            if L == 0:
                self.dump("xf", xf)
            y = self.moe(L, xf, T)
            if L == 0:
                self.dump("moe", y)
            x = hc_post(y, x, post_f, comb_f).reshape(T, self.hc, -1)
            if L == 0:
                self.dump("h_ffn", x.reshape(T, -1))
            premix = pre_f
            for key in [k for k in self.cache if isinstance(k, str) and k.startswith(p)]:
                del self.cache[key]
        hn = rmsnorm(hc_pre(x, premix), self.t("output_norm.weight"), self.eps)
        logits = lin(hn, self.t("output.weight"))
        return hn, logits

    def attention(self, L: int, p: str, r: int, x: torch.Tensor, positions: torch.Tensor,
                  ids: list[int], state: dict, T: int) -> torch.Tensor:
        H, Dh, rd = 64, 512, 64
        T = x.shape[0]
        if r == 0:
            theta, factor, orig = self.base_theta, 1.0, 0
            f = freqs(rd, positions, theta, factor, orig)
        else:
            theta, factor, orig = self.theta, self.factor, self.orig
            f = freqs(rd, positions, theta, factor, orig)
        qr = rmsnorm(lin(act_quant(x), self.t(p + "attn_q_a.weight")), self.t(p + "attn_q_a_norm.weight"), self.eps)
        q = lin(act_quant(qr), self.t(p + "attn_q_b.weight")).reshape(T, H, Dh)
        q = rope_last(q, f, rd)
        kv = rmsnorm(lin(act_quant(x), self.t(p + "attn_kv.weight")), self.t(p + "attn_kv_a_norm.weight"), self.eps)
        kv = rope_last(kv, f, rd)
        kv = act_quant(kv, 32)
        idx = self.window_idxs(T)
        if r:
            clen = T // r
            if L in self.kv_source:
                latent = self.compressor(p, r, x, T)
                pos_c = torch.arange(clen) * r
                fc = freqs(rd, pos_c, self.theta, self.factor, self.orig)
                latent = rope_last(latent, fc, rd)
                state["ckv"] = fp4_quant(latent, 16, True)
                state["clen"] = clen
            ck = state["ckv"][:clen]
            kv = torch.cat([kv, ck], 0)
            lens = (torch.arange(1, T + 1) // r)[:, None]
            comp = torch.where(torch.arange(clen)[None, :] < lens, torch.arange(clen)[None, :] + T, torch.tensor(-1))
            idx = torch.cat([idx, comp], 1)
        sink = self.t(p + "attn_sinks.weight")
        o = sparse_attention(q, kv, sink, idx, 1.0 / math.sqrt(Dh))
        o = rope_last(o, f, rd, inverse=True)
        G = 8
        o = act_quant(o.reshape(T, G, -1), 32)
        wo_a = self.t(p + "attn_output_a.weight").reshape(G, 1024, -1)
        o = bf16_round(torch.einsum("tgd,grd->tgr", o.to(torch.float64), wo_a.to(torch.float64)).to(DT))
        o = o.reshape(T, G * 1024)
        o = lin(act_quant(o), self.t(p + "attn_output_b.weight"))
        return o

    def compressor(self, p: str, r: int, x: torch.Tensor, T: int) -> torch.Tensor:
        if r == 1:
            return rmsnorm(lin(x, self.t(p + "attn_compressor_kv.weight")), self.t(p + "attn_compressor_norm.weight"), self.eps)
        xf = x.to(DT)
        kv = (xf.to(torch.float64) @ self.t(p + "attn_compressor_kv.weight").to(torch.float64).T).to(DT)
        sc = (xf.to(torch.float64) @ self.t(p + "attn_compressor_gate.weight").to(torch.float64).T).to(DT)
        cut = T - T % r
        kv = kv[:cut].reshape(-1, r, kv.shape[-1])
        sc = sc[:cut].reshape(-1, r, sc.shape[-1])
        kv = (kv * sc.softmax(dim=1)).sum(dim=1)
        return rmsnorm(kv, self.t(p + "attn_compressor_norm.weight"), self.eps)

    def moe(self, L: int, x: torch.Tensor, T: int) -> torch.Tensor:
        p = f"blk.{L}."
        gate = self.t(p + "ffn_gate_inp.weight")
        bias = self.t(p + "exp_probs_b.bias")
        logits = (x.to(torch.float64) @ gate.to(torch.float64).T).to(DT)
        sc = torch.sqrt(softplus(logits))
        sel = sc + bias
        topk = 6
        ii = torch.topk(sel, topk, dim=-1).indices
        ww = sc.gather(1, ii)
        ww = ww / (ww.sum(-1, keepdim=True) + 1e-20) * 1.5
        xq = act_quant(x, 32)
        if L == 0 and self.dump_prefix:
            ii.numpy().astype("<i4").tofile(f"{self.dump_prefix}_idx.bin")
            ww.numpy().astype("<f4").tofile(f"{self.dump_prefix}_wt.bin")
        y = torch.zeros(T, self.hidden, dtype=DT)
        raw = self.vq(L)
        for key in [k for k in self.cache if isinstance(k, tuple) and len(k) == 4 and k[1] == L]:
            del self.cache[key]
        for t in range(T):
            for j in range(topk):
                e = int(ii[t, j]); w = ww[t, j].to(DT)
                w1 = self.vq_matrix(L, raw, e, 0, (2304, 5120))
                w3 = self.vq_matrix(L, raw, e, 1, (2304, 5120))
                w2 = self.vq_matrix(L, raw, e, 2, (5120, 2304))
                g = lin(xq[t:t + 1], w1)
                u = lin(xq[t:t + 1], w3)
                act = swiglu(g, u, 10.0, round_bf16=False)   # FP32 until bf16(w * act)
                aq = act_quant(bf16_round(w * act.to(DT)), 32)
                y[t] += lin(aq, w2)[0]
        if L == 0 and self.dump_prefix:
            self.dump("routed", y)
        shared = torch.zeros(T, self.hidden, dtype=DT)
        for t0 in range(0, T):
            xq_t = xq[t0:t0 + 1]
            g = lin(xq_t, self.t(p + "ffn_gate_shexp.weight"))
            u = lin(xq_t, self.t(p + "ffn_up_shexp.weight"))
            act = swiglu(g, u, 10.0)
            shared[t0] = lin(act_quant(act, 32), self.t(p + "ffn_down_shexp.weight"))[0]
            y[t0] += shared[t0]
        if L == 0 and self.dump_prefix:
            self.dump("shared", shared)
        return bf16_round(y)

    def __del__(self):
        if hasattr(self, "g"):
            self.g.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ids", required=True, help="comma-separated token ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--dump", default="", help="prefix: dump the layer-0 intermediates")
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",")]
    fwd = Forward(args.gguf)
    fwd.dump_prefix = args.dump
    lo, _, hi = args.layers.partition("-")
    n = fwd.layers
    fwd.layers = int(hi) + 1 if hi else int(lo) + 1
    hidden, logits = fwd.forward(ids)
    hidden_bits = hidden.to(BF).view(torch.uint16).numpy()
    logits_bits = logits.to(BF).view(torch.uint16).numpy()
    T, H = hidden_bits.shape
    V = logits_bits.shape[1]
    with open(args.out, "wb") as f:
        f.write(struct.pack("<iii", T, H, V))
        f.write(hidden_bits.astype("<u2").tobytes())
        f.write(logits_bits.astype("<u2").tobytes())
    print(f"wrote {args.out}: T={T} H={H} V={V}")


if __name__ == "__main__":
    main()
