"""ALDRISE Q4-DSpark-16 drafter adapter: mathematical config, binary sources, companion build.

The ALDRISE Q4-DSpark-16 drafter (``AldriseQ4DSpark16Model``) is a block-diffusion speculative
drafter for Qwen4-35B-A3B. It differs from DFlash/DFlash2 in:

- conditioning ``tap5_hc4``: a second projection ``fc_hc4`` over the target's hyper-connection
  4-stream mean is added to the tap5 projection before the context RMSNorm;
- a sub-vocabulary head: ``lm_head`` over 32,768 draft tokens with a ``d2t`` remap to the target
  vocabulary, plus an INT8 DP4A Markov table and an 8-table WideEngram-56 hashed memory;
- block size 16 (anchor + 15 masks) instead of 8.

The weights are BF16 safetensors (the canonical source); the 3-bit Hadamard-32 bin is a quantized
copy for the ALDRISE engine and is not read here. The Markov INT8 table and the sub-vocabulary IDs
are separate binary files in the same directory.
"""

from __future__ import annotations

from math import prod
import os
from pathlib import Path
import struct

import torch

from .model import Model, Parameter
from .resources import load_resources
from .sources.logical import LogicalSource
from .sources.safetensors import SafetensorsSource

# The target identity fields the companion records (the loader checks them).
DSPARK16_TARGET_FIELDS = ("architectures", "hidden_size", "vocab_size", "num_hidden_layers")

MK8_MAGIC = 0x51344D4B49380100
MK8_HEADER_BYTES = 24


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return value


def _f32(value, name):
    if type(value) not in (float, int):
        raise ValueError(f"{name}: expected a real value")
    result = struct.unpack("<f", struct.pack("<f", value))[0]
    if result <= 0:
        raise ValueError(f"{name}: expected positive finite F32")
    return result


def dspark16_config(raw: dict, target: dict) -> dict:
    """Validate the ALDRISE Q4-DSpark-16 drafter config and produce the logical config.

    ``raw`` is the drafter's ``config.json``; ``target`` is the Qwen4Exp text config of the model
    the drafter proposes for. The drafter reuses the target's token embedding and verifies against
    the target's head, so the companion declares Uses of those target parameters.
    """
    architectures = raw.get("architectures")
    if architectures != ["AldriseQ4DSpark16Model"]:
        raise ValueError(f"aldrise_q4_dspark16: expected architectures ['AldriseQ4DSpark16Model'], got {architectures!r}")
    model_type = raw.get("model_type")
    if model_type != "aldrise_q4_dspark16":
        raise ValueError(f"aldrise_q4_dspark16: expected model_type 'aldrise_q4_dspark16', got {model_type!r}")

    # The drafter's hidden width and embedding/output semantics come from the target.
    for key, value in (
        ("hidden_size", target["hidden_size"]),
        ("vocab_size", target["vocab_size"]),
    ):
        if raw.get(key) != value:
            raise ValueError(f"aldrise_q4_dspark16: {key} must equal the target's {value}")

    result = {
        "architectures": ["AldriseQ4DSpark16Model"],
        "model_type": "aldrise_q4_dspark16",
        "hidden_size": target["hidden_size"],
        "vocab_size": target["vocab_size"],
    }
    for key in ("intermediate_size", "num_attention_heads", "num_key_value_heads",
                "head_dim", "num_hidden_layers"):
        result[key] = _positive(raw.get(key), f"aldrise_q4_dspark16.{key}")
    if result["num_attention_heads"] % result["num_key_value_heads"]:
        raise ValueError("aldrise_q4_dspark16: invalid attention geometry")
    result["rms_norm_eps"] = _f32(raw.get("rms_norm_eps", 1e-6), "aldrise_q4_dspark16.rms_norm_eps")
    result["rope_parameters"] = {
        "rope_theta": _f32(raw.get("rope_theta", 10_000_000), "aldrise_q4_dspark16.rope_theta")
    }
    result["max_position_embeddings"] = _positive(
        raw.get("max_position_embeddings", target.get("max_position_embeddings", 1_048_576)),
        "aldrise_q4_dspark16.max_position_embeddings",
    )

    # Block-diffusion geometry.
    result["block_size"] = _positive(raw.get("block_size"), "aldrise_q4_dspark16.block_size")
    result["sliding_window"] = _positive(raw.get("sliding_window"), "aldrise_q4_dspark16.sliding_window")
    cond_mode = raw.get("cond_mode")
    if cond_mode != "tap5_hc4":
        raise ValueError(f"aldrise_q4_dspark16: expected cond_mode 'tap5_hc4', got {cond_mode!r}")
    result["cond_mode"] = cond_mode
    causal = raw.get("is_causal", True)
    if not isinstance(causal, bool):
        raise ValueError("aldrise_q4_dspark16: is_causal must be boolean")
    result["is_causal"] = causal

    # Pass-2 unmasked prefix width (the reference's --dspark-2pass, 0..3); the source config
    # normally omits it, so the shipped default 3 is emitted unless overridden.
    two_pass = raw.get("two_pass", 3)
    if type(two_pass) is not int or not 0 <= two_pass <= 3:
        raise ValueError("aldrise_q4_dspark16: two_pass must be an integer in [0, 3]")
    result["two_pass"] = two_pass

    taps = raw.get("target_capture_layer_ids")
    if (
        not isinstance(taps, list)
        or not taps
        or any(type(i) is not int or not 0 <= i < target["num_hidden_layers"] for i in taps)
        or len(set(taps)) != len(taps)
    ):
        raise ValueError("aldrise_q4_dspark16: invalid target_capture_layer_ids")
    result["target_capture_layer_ids"] = list(taps)

    mask = raw.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < target["vocab_size"]:
        raise ValueError("aldrise_q4_dspark16: mask token outside target embedding")
    result["mask_token_id"] = mask

    result["draft_vocab_size"] = _positive(raw.get("draft_vocab_size"), "aldrise_q4_dspark16.draft_vocab_size")
    result["markov_vocab_size"] = _positive(raw.get("markov_vocab_size", raw.get("draft_vocab_size")),
                                            "aldrise_q4_dspark16.markov_vocab_size")
    result["selector_rank"] = _positive(raw.get("selector_rank"), "aldrise_q4_dspark16.selector_rank")
    result["engram_slots"] = _positive(raw.get("engram_slots"), "aldrise_q4_dspark16.engram_slots")
    result["engram_slots_56"] = _positive(raw.get("engram_slots_56", raw.get("engram_slots")),
                                          "aldrise_q4_dspark16.engram_slots_56")
    result["engram_gate_dim"] = _positive(raw.get("engram_gate_dim"), "aldrise_q4_dspark16.engram_gate_dim")
    result["engram_order"] = _positive(raw.get("engram_order"), "aldrise_q4_dspark16.engram_order")
    if raw.get("has_fc_hc4") is not True:
        raise ValueError("aldrise_q4_dspark16: has_fc_hc4 must be true")
    if raw.get("use_conv") is not True:
        raise ValueError("aldrise_q4_dspark16: use_conv must be true")
    return result


def binary_source(path: Path, shape: tuple[int, ...], dtype: str, *,
                  offset: int = 0, stride: int | None = None,
                  convert_to: str | None = None) -> LogicalSource:
    """A LogicalSource reading a flat region of a binary file.

    ``dtype`` is one of "int8", "int32", "float32". ``offset`` is the byte offset of the region;
    ``stride`` is the element stride (default: contiguous). ``convert_to`` casts the values to a
    different dtype after reading (e.g. "int32" for an INT8 source, which the artifact has no
    direct format for).
    """
    word = {"int8": 1, "int32": 4, "float32": 4}[dtype]
    torch_dtype = {"int8": torch.int8, "int32": torch.int32, "float32": torch.float32}[dtype]
    out_dtype = torch_dtype if convert_to is None else {
        "int8": torch.int8, "int32": torch.int32, "float32": torch.float32,
    }[convert_to]
    elements = prod(shape)
    total = elements * word if stride is None else (elements - 1) * stride + word

    def read(begin: int, end: int) -> torch.Tensor:
        if not 0 <= begin <= end <= elements:
            raise ValueError(f"{path}: range [{begin},{end}) exceeds {shape}")
        if begin == end:
            return torch.empty(0, dtype=out_dtype)
        with path.open("rb") as stream:
            stream.seek(offset + begin * word)
            raw = stream.read((end - begin) * word)
        if len(raw) != (end - begin) * word:
            raise ValueError(f"{path}: truncated read at offset {offset + begin * word}")
        tensor = torch.frombuffer(bytearray(raw), dtype=torch_dtype)
        if out_dtype is not torch_dtype:
            tensor = tensor.to(dtype=out_dtype)
        return tensor

    return LogicalSource(shape, f"{path}[{offset}:{offset+total}]", read)


def markov_source(path: Path) -> tuple[LogicalSource, LogicalSource]:
    """The INT8 Markov table (q8) packed 4xINT8 little-endian per INT32 and its FP32 per-row scales
    from an Mk8 bin (8.39 MB at 32768x256, staying L2-resident across all 15 draft slots)."""
    with path.open("rb") as stream:
        magic, vocab, rank, _, _ = struct.unpack("<QIIII", stream.read(MK8_HEADER_BYTES))
    if magic != MK8_MAGIC:
        raise ValueError(f"{path}: not an Mk8 Markov bin (magic {magic:#x})")
    if rank % 4 != 0:
        raise ValueError(f"{path}: rank {rank} must be a multiple of 4 for packed DP4A")
    q8 = binary_source(path, (vocab, rank // 4), "int32", offset=MK8_HEADER_BYTES)
    scales = binary_source(path, (vocab,), "float32", offset=MK8_HEADER_BYTES + vocab * rank)
    return q8, scales


def subvocab_source(path: Path) -> LogicalSource:
    """The sub-vocabulary token IDs (int32) from a vocab bin."""
    size = path.stat().st_size
    if size % 4 != 0:
        raise ValueError(f"{path}: sub-vocab bin size {size} is not a multiple of 4")
    return binary_source(path, (size // 4,), "int32")


def build_dspark16_companion(base: SafetensorsSource, draft: SafetensorsSource) -> Model:
    """A companion artifact holding only the ALDRISE Q4-DSpark-16 drafter of a Qwen4Exp model,
    loaded beside any artifact of that model (``--draft-model``). ``base`` supplies the target's
    config and tokenizer (no weights are read from it); the drafter scores with its own sub-vocabulary
    lm_head and remaps to the target vocabulary through d2t, so it declares no Uses of target
    parameters. Its config records the target identity the loader checks (``target_config``).
    ``draft`` is the drafter's safetensors source; the binary Markov and sub-vocab files are read
    from its directory."""
    from .qwen4_exp import text_config

    draft_dir = draft.root
    target = text_config(base.config, mtp=False)
    config = dspark16_config(draft_dir_config(draft_dir), target)
    config["target_config"] = {key: target[key] for key in DSPARK16_TARGET_FIELDS}
    _, _, count, special = load_resources(base.root, vocab_size=target["vocab_size"])

    # Optional ALDRISE V5.8.6 dynamic BPE-rank prose extension (q4_weight_loader.cpp:2396-2418):
    # default 32,768 (fastest all-around on GB10 Q8 lm_head); set Q4_DSPARK_VOCAB=98304 to append
    # the lowest-BPE-rank target tokens (< 248,000) from base lm_head for prose/multilingual gain.
    base_mk_vsub = config["markov_vocab_size"]
    ext_req = int(os.environ.get("Q4_DSPARK_VOCAB", str(base_mk_vsub)))
    want_vsub = ((max(base_mk_vsub, min(131072, ext_req)) + 255) // 256) * 256
    ext_sub_ids: list[int] | None = None
    if want_vsub > base_mk_vsub and base.has("lm_head.weight"):
        from .sources.safetensors import tensor_source
        orig_sub = tensor_source(draft, "sub_ids", (base_mk_vsub,)).values(0, base_mk_vsub).tolist()
        in_sub = bytearray(target["vocab_size"])
        for tid in orig_sub:
            if 0 <= tid < target["vocab_size"]:
                in_sub[tid] = 1
        ext_sub_ids = list(orig_sub)
        for tid in range(min(248000, target["vocab_size"])):
            if len(ext_sub_ids) >= want_vsub:
                break
            if not in_sub[tid]:
                ext_sub_ids.append(tid)
        config["draft_vocab_size"] = len(ext_sub_ids)

    if config["draft_vocab_size"] > count:
        raise ValueError("ALDRISE draft_vocab_size exceeds public token domain")

    # No external Uses: the DSpark16 drafter scores with its own sub-vocabulary lm_head and remaps
    # to the target vocabulary through d2t, so it never consumes the target's output head (unlike
    # DFlash2, which scores candidates through the target head and must declare that Use).
    model = Model(
        {"dspark16": {"config": config, "target": "text"}},
        token_count=count,
        special_token_ids=special,
        target=target,
    )
    _Dspark16Builder(model).draft(draft, base, config, target, ext_sub_ids=ext_sub_ids)
    return model


def draft_dir_config(draft_dir: Path) -> dict:
    """Read the drafter's config.json from its directory."""
    import json
    config_path = draft_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{draft_dir}: no config.json")
    return json.loads(config_path.read_text())


class _Dspark16Builder:
    """Binds the ALDRISE Q4-DSpark-16 drafter weights into a companion Model."""

    def __init__(self, model: Model):
        self.model = model

    def add(self, name, store, source_name, shape, *, inputs=(), direct="bf16"):
        """Bind a safetensors weight."""
        from .sources.safetensors import tensor_source

        def factory(selected, format=None):
            return tensor_source(selected, source_name, shape)

        self.model.add(Parameter(
            name, shape, factory(store), factory, tuple(inputs), direct,
            residency=name.split("/", 1)[0],
        ))

    def add_binary(self, name, source, shape, *, direct="bf16"):
        """Bind a binary-file weight."""
        def factory(selected, format=None):
            return source

        self.model.add(Parameter(
            name, shape, factory(None), factory, (), direct,
            residency=name.split("/", 1)[0],
        ))

    def draft(self, draft: SafetensorsSource, base: SafetensorsSource, config: dict, target: dict,
              *, ext_sub_ids: list[int] | None = None):
        """Bind every drafter weight: safetensors BF16 weights and the binary Markov/sub-vocab."""
        store = draft
        draft_dir = draft.root
        h = config["hidden_size"]
        d = config["head_dim"]
        q = config["num_attention_heads"] * d
        k = config["num_key_value_heads"] * d
        taps = len(config["target_capture_layer_ids"])
        rank = config["selector_rank"]
        draft_vocab = config["draft_vocab_size"]
        markov_vocab = config["markov_vocab_size"]
        vocab = config["vocab_size"]

        # Conditioning: tap5 projection + HC4 projection, then the context norm.
        self.add("dspark16/feature_projection", store, "fc.weight", (h, taps * h),
                 inputs=("dspark16/target_features",))
        self.add("dspark16/hc4_projection", store, "fc_hc4.weight", (h, 4 * h),
                 inputs=("dspark16/hc4_features",))
        self.add("dspark16/context_norm", store, "hidden_norm.weight", (h,))
        self.add("dspark16/final_norm", store, "norm.weight", (h,))

        # Backbone layers: identical structure to DFlash2 (attention + MLP + dynamic conv).
        for i in range(config["num_hidden_layers"]):
            p, sp = f"dspark16/layers/{i}/", f"layers.{i}."
            self.add(p + "input_norm", store, sp + "input_layernorm.weight", (h,))
            self.add(p + "post_attention_norm", store, sp + "post_attention_layernorm.weight", (h,))
            for role, field, rows in (
                ("query", "q_proj", q),
                ("key", "k_proj", k),
                ("value", "v_proj", k),
            ):
                self.add(p + "attention/" + role, store, sp + "self_attn." + field + ".weight",
                         (rows, h), inputs=(p + "query_projection_input",))
                if role in ("key", "value"):
                    self.add(p + "attention/context_" + role, store,
                             sp + "self_attn." + field + ".weight", (rows, h),
                             inputs=("dspark16/context_input",))
            self.model.packing_groups.append(tuple(
                p + "attention/" + r for r in ("query", "key", "value")))
            for role, field in (("query_norm", "q_norm"), ("key_norm", "k_norm")):
                self.add(p + "attention/" + role, store, sp + "self_attn." + field + ".weight", (d,))
            self.add(p + "attention/output", store, sp + "self_attn.o_proj.weight", (h, q),
                     inputs=(p + "attention_output",))
            # MLP
            self.add(p + "mlp/gate", store, sp + "mlp.gate_proj.weight",
                     (config["intermediate_size"], h), inputs=(p + "mlp_input",))
            self.add(p + "mlp/up", store, sp + "mlp.up_proj.weight",
                     (config["intermediate_size"], h), inputs=(p + "mlp_input",))
            self.add(p + "mlp/down", store, sp + "mlp.down_proj.weight",
                     (h, config["intermediate_size"]), inputs=(p + "mlp_product",))
            self.model.packing_groups.append((p + "mlp/gate", p + "mlp/up"))
            # Dynamic convolutions
            for branch in ("attention_conv", "mlp_conv"):
                self.add(p + branch + "/base_kernel", store, sp + branch + ".base_kernel", (2, 2, h))
                self.add(p + branch + "/kernel_projection", store,
                         sp + branch + ".kernel_projection.weight", (2 * 2 * (h // 16), h),
                         inputs=(p + branch + "_input",))

        # Sub-vocabulary head and selector.
        if ext_sub_ids is not None and draft_vocab > markov_vocab:
            from .sources.safetensors import tensor_source
            base_lm_src = tensor_source(draft, "lm_head.weight", (markov_vocab, h))
            tgt_lm_src = tensor_source(base, "lm_head.weight", (vocab, h))
            sub_tensor = torch.tensor(ext_sub_ids, dtype=torch.int32)
            d2t_tensor = torch.tensor([tid - i for i, tid in enumerate(ext_sub_ids)], dtype=torch.int32)
            cache: dict[str, torch.Tensor] = {}

            def read_ext_lm(begin: int, end: int) -> torch.Tensor:
                if "w" not in cache:
                    base_w = base_lm_src.values(0, markov_vocab * h).view(markov_vocab, h)
                    tgt_w = tgt_lm_src.values(0, vocab * h).view(vocab, h)
                    tail_idx = torch.tensor(ext_sub_ids[markov_vocab:], dtype=torch.long)
                    cache["w"] = torch.cat([base_w, tgt_w.index_select(0, tail_idx)], dim=0).reshape(-1)
                return cache["w"][begin:end]

            lm_src = LogicalSource((draft_vocab, h), f"{draft.root}:lm_head.weight+ext({draft_vocab})", read_ext_lm)
            self.model.add(Parameter(
                "dspark16/lm_head", (draft_vocab, h), lm_src, lambda _s, format=None: lm_src,
                ("dspark16/final_hidden",), "bf16", residency="dspark16",
            ))
            sub_src = LogicalSource((draft_vocab,), f"{draft.root}:sub_ids+ext({draft_vocab})",
                                    lambda b, e: sub_tensor[b:e])
            d2t_src = LogicalSource((draft_vocab,), f"{draft.root}:d2t+ext({draft_vocab})",
                                    lambda b, e: d2t_tensor[b:e])
            self.add_binary("dspark16/d2t", d2t_src, (draft_vocab,), direct="int32")
            self.add_binary("dspark16/sub_ids", sub_src, (draft_vocab,), direct="int32")
        else:
            self.add("dspark16/lm_head", store, "lm_head.weight", (draft_vocab, h),
                     inputs=("dspark16/final_hidden",))
            self.add("dspark16/d2t", store, "d2t", (draft_vocab,), direct="int32")
            self.add("dspark16/sub_ids", store, "sub_ids", (draft_vocab,), direct="int32")
        self.add("dspark16/selector/hidden_projection", store, "sel_hidden_proj.weight",
                 (rank, h), inputs=("dspark16/final_hidden",))
        self.add("dspark16/selector/predecessor_codebook", store, "sel_pred_cb.weight",
                 (vocab, rank))
        self.add("dspark16/selector/successor_codebook", store, "sel_succ_cb.weight",
                 (markov_vocab, rank))

        # WideEngram-56: 8 tables (orders 3,4,5,6 x 2 hashes) + q/k projections + gates.
        slots = config["engram_slots"]
        gate_dim = config["engram_gate_dim"]
        rank = config["selector_rank"]
        for order in (3, 4, 5, 6):
            for half in (0, 1):
                self.add(f"dspark16/engram/e{order}_{half}", store, f"engram.e{order}_{half}.weight",
                         (slots, rank))
        self.add("dspark16/engram/q_proj", store, "engram.q_proj.weight", (gate_dim, h),
                 inputs=("dspark16/final_hidden",))
        self.add("dspark16/engram/q_proj_56", store, "engram.q_proj_56.weight", (gate_dim, h),
                 inputs=("dspark16/final_hidden",))
        self.add("dspark16/engram/k_proj", store, "engram.k_proj.weight", (gate_dim, rank))
        self.add("dspark16/engram/k_proj_56", store, "engram.k_proj_56.weight", (gate_dim, rank))
        for name in ("gate_scale", "gate_bias", "gate_scale_56", "gate_bias_56"):
            self.add(f"dspark16/engram/{name}", store, f"engram.{name}", (1,), direct="fp32")

        # Binary Markov table (INT8 DP4A): 4 signed INT8 codes packed little-endian per INT32
        # ([draft_vocab, rank // 4] INT32 = 8.39 MB) plus FP32 per-row scales.
        markov_dir = draft_dir
        q8_path = markov_dir / "q4_dspark16_markov_int8.bin"
        if q8_path.is_file():
            q8, scales = markov_source(q8_path)
            self.add_binary("dspark16/markov/q8", q8, (markov_vocab, rank // 4), direct="int32")
            self.add_binary("dspark16/markov/scales", scales, (markov_vocab,), direct="fp32")
