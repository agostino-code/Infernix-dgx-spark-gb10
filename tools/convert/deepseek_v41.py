"""DeepSeek-V4.1-Flash (DeepseekV41ForCausalLM / deepseek_v41) converter adapter.

Maps the canonical HuggingFace ``config.json`` (``text_config`` + ``vision_config``) onto the flat
artifact configuration that ``src/models/deepseek_v41/config.cpp`` parses, and identifies the
architecture. The routed experts are stored as VQ (iVQ/hVQ, DQVL v3) blobs — one E4M3 codebook per
layer, per-row F16 gain, a 12-bit main stream plus a 13th-bit plane on layers 0-13 — so the MoE
section records the codebook widths the recipe produces (design
docs/maintainer/deepseek_v4_1-flash-design.md §4; the GGUF recipe string
``routed=vq8x8192/4096 sharedcb cbfp8 skeleton=q4_K mtp=vq8x4096 engram=sidecar nocal``).

The weight import (GGUF/safetensors -> .infernix), the VQ record layout and the Engram/MTP/vision
components are added by the recipe; this module owns the configuration contract.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Mapping

ARCHITECTURES = ("DeepseekV41ForCausalLM",)
MODEL_TYPE = "deepseek_v41"

# The VQ codebook widths the 1214 release uses: layers 0-13 carry a 13th-bit plane (K=8192), the
# rest a 12-bit stream (K=4096). One E4M3 codebook per layer, shared by every expert and gate/up/down.
VQ_K = 4096
VQ_K_13BIT = 8192
VQ_CODEBOOK_LAYERS_13BIT = 14

# mHC mixes 4 streams; the single projection emits streams*(streams+1)/2 = ... coefficients per
# sublayer. The release uses 24 (design §4, hc_split_sinkhorn).
MHC_COEFFICIENTS = 24
MHC_STREAMS = 4

# Each VQ expert blob is imported verbatim as one record padded to a 4 KiB boundary, so the runtime
# MoE GEMM can DMA a single aligned record per expert group exactly as it does the nvfp4 banks
# (design §4, §6.2; tools/artifact/layouts.py expert_bank_geometry).
VQ_RECORD_ALIGNMENT = 4096


def vq_blob_geometry(blob_bytes: int, alignment: int = VQ_RECORD_ALIGNMENT) -> tuple[int, int]:
    """(record_bytes, record_stride) for one DQVL v3 expert blob stored verbatim.

    The 1214 release stores each routed expert's gate/up/down as one VQ blob — the GGUF tensor
    ``blk.{L}.ffn_exps_vq.blob`` (40 text layers) or ``mtp.{T}.ffn_exps_vq.blob`` (3 DSpark towers).
    The converter imports it bit-exactly as a single record padded to ``alignment``, which is the
    storage contract the SM121 fused-VQ-decode GEMM reads (design §4)."""
    if type(blob_bytes) is not int or blob_bytes <= 0:
        raise ValueError(f"VQ blob size must be a positive integer, got {blob_bytes!r}")
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    record_stride = (blob_bytes + alignment - 1) // alignment * alignment
    return blob_bytes, record_stride


def read_vq_blobs(gguf_path, *, want: set | None = None) -> dict:
    """Read the DQVL v3 VQ expert blobs from a 1214 GGUF, verbatim — the dedicated VQBLOB path.

    The blobs are ggml type 42 (``VQBLOB``), which collides with Infernix's ``Q2_0`` (also id 42)
    and is not a whole multiple of Q2_0's 64-element block, so
    ``tools/convert/sources/gguf_raw.GgufStore`` raises "is not whole blocks" when it parses this
    file (design §4). This reads the GGUF v3 header directly and returns each VQ blob's raw byte
    span ``{name: (offset, nbytes)}`` without ever calling ``block_geometry``, so the converter can
    import the blobs bit-exactly. ``want`` restricts the result to a set of tensor names; by default
    every ``ffn_exps_vq`` blob is returned.
    """
    from tools.convert.sources.gguf_raw import _Cursor  # the header cursor; not block_geometry

    path = Path(gguf_path)
    with path.open("rb") as stream:
        head = memoryview(stream.read(1 << 26))  # the metadata of these files is a few MB
    cursor = _Cursor(head)
    if cursor.take("4s") != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    version = cursor.take("<I")
    if version != 3:
        raise ValueError(f"{path}: GGUF version {version} is not supported (3 required)")
    count, kvs = cursor.take("<Q"), cursor.take("<Q")
    metadata = {}
    for _ in range(kvs):
        key = cursor.string()
        metadata[key] = cursor.value(cursor.take("<I"))
    alignment = int(metadata.get("general.alignment", 32))

    # Read the whole tensor-info table first: the tensor data begins after it (aligned), so the
    # data base is only known once the cursor has passed every tensor entry. Computing it before
    # this loop (right after the metadata) lands ~the table's size too early — the bug this fixes.
    infos = []
    for _ in range(count):
        name = cursor.string()
        ndims = cursor.take("<I")
        dims = tuple(cursor.take("<Q") for _ in range(ndims))
        kind = cursor.take("<I")
        offset = cursor.take("<Q")
        infos.append((name, dims, kind, offset))
    data_start = (cursor.at + alignment - 1) // alignment * alignment

    blobs = {}
    for name, dims, kind, offset in infos:
        if "ffn_exps_vq" not in name:
            continue
        if want is not None and name not in want:
            continue
        if kind != 42:
            raise ValueError(f"{path}: {name} is ggml type {kind}, expected VQBLOB (42)")
        # A VQBLOB is a flat byte array: one byte per element, so nbytes is the element count.
        nbytes = 1
        for d in dims:
            nbytes *= d
        blobs[name] = (data_start + offset, nbytes)
    return blobs


def vq_blob_source(gguf_path, name: str) -> "LogicalSource":
    """A LogicalSource over one DQVL v3 VQ blob's raw bytes, read verbatim from the GGUF.

    The GgufStore cannot read these (ggml type 42 collides with Q2_0 and is not a whole multiple of
    its block), so this uses the dedicated read_vq_blobs reader to locate the blob, then reads its
    byte span directly. The converter imports the bytes verbatim as one record (design §4).

    The read is LAZY: the blob is mmap'd and its ``raw`` span sliced on demand, so binding all 43
    blobs in build_model does not pull ~100 GB into memory — each layer's record is read when its
    job runs (``import_vq_expert_blob`` reads ``source.raw()``).
    """
    import mmap

    from .sources.logical import LogicalSource

    blobs = read_vq_blobs(gguf_path, want={name})
    if name not in blobs:
        raise ValueError(f"{gguf_path}: no VQ blob {name!r}")
    offset, nbytes = blobs[name]
    stream = open(gguf_path, "rb")
    mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)

    def raw() -> memoryview:
        # Keep the file object alive as long as the mapping lives, so the fd is not closed (and the
        # mapping not invalidated) when vq_blob_source returns — the produce reads it later.
        return memoryview(mapping)[offset:offset + nbytes]

    raw._stream = stream  # type: ignore[attr-defined]
    raw._mapping = mapping  # type: ignore[attr-defined]
    return LogicalSource((nbytes,), name, lambda begin, end: raw()[begin:end], raw=raw)


def is_deepseek_v41(config: Mapping) -> bool:
    """True when ``config`` names the DeepSeek-V4.1 architecture."""
    architectures = config.get("architectures")
    return isinstance(architectures, list) and any(a in ARCHITECTURES for a in architectures)


def gguf_base_config(store) -> dict:
    """Build the config.json-shaped dict from a 1214 GGUF's metadata.

    The 1214 release is GGUF-only (no safetensors checkpoint, no config.json), so the converter's
    base config comes from the GGUF metadata — the ``deepseek4.*`` keys the ``v41_quantize``
    exporter wrote. This maps them to the same ``text_config``/``vision_config`` shape the canonical
    config.json has, so ``is_deepseek_v41`` and ``build_model`` work unchanged (design §4).
    """
    kv = store.metadata
    if kv.get("general.architecture") != "deepseek4" and kv.get("deepseek4.variant") != "v41_flash":
        raise ValueError("this GGUF is not a DeepSeek-V4.1 (deepseek4 / v41_flash) release")

    def g(key, default=None):
        return kv.get("deepseek4." + key, kv.get(key, default))

    text = {
        "model_type": "deepseek_v41_text",
        "vocab_size": int(g("vocab_size")),
        "hidden_size": int(g("embedding_length")),
        "num_hidden_layers": int(g("block_count")),
        "num_attention_heads": int(g("attention.head_count")),
        "num_key_value_heads": int(g("attention.head_count_kv", 1)),
        "head_dim": int(g("attention.key_length")),
        "qk_rope_head_dim": int(g("rope.dimension_count", 64)),
        "q_lora_rank": int(g("attention.q_lora_rank")),
        "o_lora_rank": int(g("attention.output_lora_rank")),
        "o_groups": int(g("attention.output_group_count")),
        "moe_intermediate_size": int(g("expert_feed_forward_length")),
        "n_routed_experts": int(g("expert_count")),
        "n_shared_experts": int(g("expert_shared_count", 1)),
        "num_experts_per_tok": int(g("expert_used_count")),
        "swiglu_limit": float(g("swiglu_clamp_exp", [10.0])[0] if isinstance(g("swiglu_clamp_exp"), (list, tuple)) else g("swiglu_limit", 10.0)),
        "rms_norm_eps": float(g("attention.layer_norm_rms_epsilon", 1e-20)),
        "max_position_embeddings": int(g("context_length")),
        "rope_theta": float(g("rope.freq_base", 10000.0)),
        "compress_rope_theta": float(g("attention.compress_rope_freq_base", 160000.0)),
        "sliding_window": int(g("attention.sliding_window", 128)),
        "hc_mult": int(g("hyper_connection.count", 4)),
        "hc_sinkhorn_iters": int(g("hyper_connection.sinkhorn_iterations", 20)),
        "hc_eps": float(g("hyper_connection.epsilon", 1e-6)),
        "tie_word_embeddings": False,
    }
    # RoPE YaRN scaling.
    text["rope_scaling"] = {
        "rope_type": "yarn",
        "factor": float(g("rope.scaling.factor", 1.0)),
        "original_max_position_embeddings": int(g("rope.scaling.original_context_length", 65536)),
    }
    # CSA2 per-layer arrays.
    cr = g("attention.compress_ratios")
    text["compress_ratios"] = [int(x) for x in cr] if cr is not None else []
    text["kv_source_layer_ids"] = [int(x) for x in (g("attention.kv_source_layers") or [])]
    text["index_source_layer_ids"] = [int(x) for x in (g("attention.index_source_layers") or [])]
    text["index_n_heads"] = int(g("attention.indexer.head_count", 32))
    text["index_head_dim"] = int(g("attention.indexer.key_length", 128))
    text["index_topk"] = int(g("attention.indexer.top_k", 512))
    text["candidate_source_layer_id"] = int(g("attention.candidate.source_layer", 20))
    text["candidate_topk_blocks"] = int(g("attention.candidate.topk_blocks", 2048))
    text["candidate_block_size"] = int(g("attention.candidate.block_size", 8))
    # Engram.
    text["engram_layer_ids"] = [int(x) for x in (g("engram.layer_ids") or [1, 14])]
    text["engram_num_embeddings"] = [int(x) for x in (g("engram.num_embeddings") or [0, 0])]
    text["engram_max_ngram_size"] = int(g("engram.max_ngram_size", 4))
    text["engram_compressed_vocab_size"] = int(g("engram.compressed_vocab_size", 99092))
    text["engram_n_heads"] = int(g("engram.head_count", 8))
    text["engram_head_dim"] = int(g("engram.head_dim", 256))
    # DSpark / MTP.
    text["num_nextn_predict_layers"] = int(g("mtp.tower_count", 3))
    text["dspark_block_size"] = int(g("mtp.block_size", 5))
    text["dspark_noise_token_id"] = int(g("mtp.noise_token_id", 128799))
    text["dspark_target_layer_ids"] = [int(x) for x in (g("mtp.target_layers") or [37, 38, 39])]
    text["dspark_markov_rank"] = int(g("mtp.markov_rank", 256))
    text["dspark_n_routed_experts"] = int(g("mtp.expert_count", 128))
    text["dspark_num_experts_per_tok"] = int(g("mtp.expert_used_count", 3))

    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_token_id": 129264,
        "text_config": text,
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 32,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "intermediate_size": 2816,
            "patch_size": 14,
            "rope_theta": 10000,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936,
            "max_wh_ratio": None,
        },
    }


def _positive(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return value


def _f32(value: Any, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    result = float(value)
    if result <= 0 or result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{label} must be positive and finite, got {value!r}")
    return result


def _nonnegative(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer, got {value!r}")
    return value


def text_config(source: Mapping) -> dict:
    """The artifact's text configuration, mapped from the canonical ``config.json``.

    ``source`` is the full HF config (``architectures``, ``model_type``, ``text_config``,
    ``vision_config``, top-level token ids). The result is the flat schema ``parse_config`` reads.
    """
    architectures = source.get("architectures")
    if not isinstance(architectures, list) or len(architectures) != 1 or architectures[0] not in ARCHITECTURES:
        raise ValueError(f"unsupported DeepSeek-V4.1 architecture {architectures!r}")
    if source.get("model_type") != MODEL_TYPE:
        raise ValueError(f"expected model_type {MODEL_TYPE!r}, got {source.get('model_type')!r}")
    raw = source.get("text_config")
    if not isinstance(raw, Mapping):
        raise ValueError("DeepSeek-V4.1 config.json has no text_config")

    result: dict = {"architectures": list(ARCHITECTURES), "model_type": MODEL_TYPE}
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings"):
        result[key] = _positive(raw.get(key), "text." + key)
    result["rms_norm_eps"] = _f32(raw.get("rms_norm_eps"), "text.rms_norm_eps")
    result["eos_token_id"] = _nonnegative(source.get("eos_token_id"), "eos_token_id")
    # The embedding and the output head are untied (tie_word_embeddings is false in the release).
    result["untied_embedding"] = raw.get("tie_word_embeddings") is False

    hc_mult = _positive(raw.get("hc_mult"), "text.hc_mult")
    if hc_mult != MHC_STREAMS:
        raise ValueError(f"DeepSeek-V4.1 mHC has exactly {MHC_STREAMS} residual streams, got {hc_mult}")
    result["mhc"] = {
        "streams": hc_mult,
        "width": hc_mult * result["hidden_size"],
        "coefficients": MHC_COEFFICIENTS,
        "sinkhorn_iterations": _positive(raw.get("hc_sinkhorn_iters"), "text.hc_sinkhorn_iters"),
        "sinkhorn_epsilon": _f32(raw.get("hc_eps"), "text.hc_eps"),
    }

    heads = _positive(raw.get("num_attention_heads"), "text.num_attention_heads")
    head_dim = _positive(raw.get("head_dim"), "text.head_dim")
    kv_heads = _positive(raw.get("num_key_value_heads"), "text.num_key_value_heads")
    if heads % kv_heads:
        raise ValueError("attention heads must be divisible by KV heads")
    result["attention"] = {
        "heads": heads,
        "head_dim": head_dim,
        "rotated_dim": _positive(raw.get("qk_rope_head_dim"), "text.qk_rope_head_dim"),
        # MLA compresses the KV to one entry per position used as both key and value: the compressed
        # width is num_key_value_heads * head_dim (512 for this release).
        "kv_lora_rank": kv_heads * head_dim,
        "q_lora_rank": _positive(raw.get("q_lora_rank"), "text.q_lora_rank"),
        "out_groups": _positive(raw.get("o_groups"), "text.o_groups"),
        "o_lora": _positive(raw.get("o_lora_rank"), "text.o_lora_rank"),
        "has_sink": True,
    }

    result["indexer"] = {
        "heads": _positive(raw.get("index_n_heads"), "text.index_n_heads"),
        "head_dim": _positive(raw.get("index_head_dim"), "text.index_head_dim"),
        "top_k": _positive(raw.get("index_topk"), "text.index_topk"),
        "block_size": _positive(raw.get("candidate_block_size"), "text.candidate_block_size"),
        "level1_blocks": _positive(raw.get("candidate_topk_blocks"), "text.candidate_topk_blocks"),
    }

    compress_ratios = raw.get("compress_ratios")
    if not isinstance(compress_ratios, list) or not compress_ratios or any(
        type(r) is not int or r not in (0, 1, 2) for r in compress_ratios
    ):
        raise ValueError("text.compress_ratios must be a non-empty list of 0 (window), 1 (decoder) or 2 (encoder)")
    result["sparse"] = {
        "compress_ratios": list(compress_ratios),
        "kv_source_layers": [_positive(v, "text.kv_source_layer_ids") for v in raw.get("kv_source_layer_ids", [])],
        "index_source_layers": [
            _positive(v, "text.index_source_layer_ids") for v in raw.get("index_source_layer_ids", [])
        ],
        "candidate_source_layer": _positive(raw.get("candidate_source_layer_id"), "text.candidate_source_layer_id"),
        "candidate_topk_blocks": _positive(raw.get("candidate_topk_blocks"), "text.candidate_topk_blocks"),
        "candidate_block_size": _positive(raw.get("candidate_block_size"), "text.candidate_block_size"),
        "sliding_window": _positive(raw.get("sliding_window"), "text.sliding_window"),
    }

    n_routed = _positive(raw.get("n_routed_experts"), "text.n_routed_experts")
    top_k = _positive(raw.get("num_experts_per_tok"), "text.num_experts_per_tok")
    if top_k > n_routed:
        raise ValueError("selected experts exceed expert count")
    result["moe"] = {
        "experts": n_routed,
        "top_k": top_k,
        "shared": _positive(raw.get("n_shared_experts"), "text.n_shared_experts"),
        "intermediate": _positive(raw.get("moe_intermediate_size"), "text.moe_intermediate_size"),
        "swiglu_clamp": _f32(raw.get("swiglu_limit"), "text.swiglu_limit"),
        "vq_k": VQ_K,
        "vq_k_13bit": VQ_K_13BIT,
        "vq_codebook_layers_13bit": VQ_CODEBOOK_LAYERS_13BIT,
    }

    engram_layers = raw.get("engram_layer_ids")
    if not isinstance(engram_layers, list) or len(engram_layers) != 2:
        raise ValueError("text.engram_layer_ids must name the two retrieval layers")
    table_rows = raw.get("engram_num_embeddings")
    if not isinstance(table_rows, list) or len(table_rows) != 2:
        raise ValueError("text.engram_num_embeddings must name the two table sizes")
    result["engram"] = {
        "layers": [_nonnegative(v, "text.engram_layer_ids") for v in engram_layers],
        "min_order": 2,
        "max_order": _positive(raw.get("engram_max_ngram_size"), "text.engram_max_ngram_size"),
        "vocab": _positive(raw.get("engram_compressed_vocab_size"), "text.engram_compressed_vocab_size"),
        "hash_heads": _positive(raw.get("engram_n_heads"), "text.engram_n_heads"),
        "rows_per_token": 24,
        "values_per_row": _positive(raw.get("engram_head_dim"), "text.engram_head_dim"),
        "table_rows": [_positive(v, "text.engram_num_embeddings") for v in table_rows],
    }

    target_layers = raw.get("dspark_target_layer_ids")
    if not isinstance(target_layers, list) or not target_layers:
        raise ValueError("text.dspark_target_layer_ids must name the conditioning layers")
    result["dspark"] = {
        "blocks": _positive(raw.get("num_nextn_predict_layers"), "text.num_nextn_predict_layers"),
        "experts": _positive(raw.get("dspark_n_routed_experts"), "text.dspark_n_routed_experts"),
        "top_k": _positive(raw.get("dspark_num_experts_per_tok"), "text.dspark_num_experts_per_tok"),
        "draft_positions": _positive(raw.get("dspark_block_size"), "text.dspark_block_size"),
        "noise_token_id": _nonnegative(raw.get("dspark_noise_token_id"), "text.dspark_noise_token_id"),
        "markov_rank": _positive(raw.get("dspark_markov_rank"), "text.dspark_markov_rank"),
        "condition_from": _nonnegative(target_layers[0], "text.dspark_target_layer_ids[0]"),
        "has_confidence_head": True,
    }

    vision = source.get("vision_config")
    if not isinstance(vision, Mapping):
        raise ValueError("DeepSeek-V4.1 config.json has no vision_config")
    result["vision"] = {
        "layers": _positive(vision.get("num_hidden_layers"), "vision.num_hidden_layers"),
        "width": _positive(vision.get("hidden_size"), "vision.hidden_size"),
        "has_aligner": True,
    }

    rope_scaling = raw.get("rope_scaling")
    if not isinstance(rope_scaling, Mapping) or rope_scaling.get("rope_type") != "yarn":
        raise ValueError("text.rope_scaling must be YaRN")
    result["rope"] = {
        # Compressed layers rotate at compress_rope_theta; the base theta applies to layers 0-1 and
        # the DSpark towers. The artifact records the compressed theta (the dominant case).
        "theta": _f32(raw.get("compress_rope_theta", raw.get("rope_theta")), "text.compress_rope_theta"),
        "yarn_factor": _f32(rope_scaling.get("factor"), "text.rope_scaling.factor"),
        "original_span": _positive(
            rope_scaling.get("original_max_position_embeddings"), "text.rope_scaling.original_max_position_embeddings"
        ),
    }
    return result


def import_vq_expert_blob(request: PrepareRequest) -> PreparedMethod:
    """Write one layer's DQVL v3 VQ blob bit-exactly as a single 4 KiB-aligned record.

    Unlike the Qwen4Exp NVFP4 banks (one record per expert, gate/up/down interleaved), a DeepSeek
    VQ blob already holds every routed expert and all three matrices for one layer — one E4M3
    codebook, per-row F16 gains, the 12-bit main stream and the 13th-bit plane — so the converter
    imports the whole blob verbatim as one record at the layer's slot (design §4). The bytes come
    from the dedicated VQBLOB reader (``read_vq_blobs``), never ``block_geometry`` (id 42 collides
    with Q2_0). The runtime MoE GEMM decodes ``e4m3(cb[idx])·gain`` fused in-kernel on SM121.
    """
    if request.target.format != "vq_ds41" or request.target.layout != "vq_blob_v1":
        raise ValueError("import_vq_expert_blob requires vq_ds41 in vq_blob_v1")
    if request.parameters:
        raise ValueError("import_vq_expert_blob accepts no numerical parameters")
    if len(request.inputs) != 1:
        raise ValueError("import_vq_expert_blob requires exactly one VQ blob source")
    source = request.inputs[0].source
    # The blob's raw byte count is the source's own size (the DQVL v3 span); the record is the
    # object's encoded size (the 4 KiB-aligned record the writer expects), read in produce.
    blob_bytes = int(source.shape[0])

    def produce(output):
        # The blob is read verbatim from the GGUF and written as one aligned record; the source
        # exposes its raw bytes (the DQVL v3 span) so nothing is re-quantized or repacked. The record
        # is padded to the object's encoded size (the 4 KiB boundary) with zeros so the runtime MoE
        # GEMM can DMA a single aligned record per expert group exactly as it does the nvfp4 banks.
        raw = memoryview(source.raw())[:blob_bytes]
        record_bytes = int(output.object.bytes)
        padded = bytes(raw) + b"\x00" * (record_bytes - blob_bytes)
        output.write_bytes(0, padded)

    return request.job(produce=produce)


def build_model(store, config: Mapping):
    """The DeepSeek-V4.1 logical model: the dense text tensors + the VQ expert blobs.

    Mirrors qwen4_exp.build_model: every dense parameter is a logical Parameter over a GGUF logical
    source (read exactly as stored), and each layer's routed experts are one VQ blob source imported
    verbatim. The recipe assigns the formats (design §4). Imports are lazy so this module stays
    importable without torch (the config/geometry/reader tests run on a bare interpreter).
    """
    from .model import Model, Parameter
    from .sources.gguf_logical import ggml_or_plain, plain

    text = config.get("text_config", config)
    hidden = int(text["hidden_size"])
    vocab = int(text["vocab_size"])
    layers = int(text["num_hidden_layers"])
    # The text frontend resources are reconstructed from the GGUF metadata (the release ships no
    # HF tokenizer.json): the byte-level BPE vocabulary/merges and the added special tokens.
    from .deepseek_v41_tokenizer import tokenizer_resource_bytes
    from .resources import token_domain

    tokenizer_files = tokenizer_resource_bytes(store.metadata)
    tokenizer_refs = {name: f"resource/text/{name}" for name in tokenizer_files}
    resources = {object_id: tokenizer_files[name] for name, object_id in tokenizer_refs.items()}
    tokenizer_json = json.loads(tokenizer_files["tokenizer.json"])
    tokenizer_config = json.loads(tokenizer_files["tokenizer_config.json"])
    token_count, special_token_ids = token_domain(tokenizer_json, tokenizer_config, vocab)
    model = Model(
        components={"text": {"config": text_config(config), "resources": tokenizer_refs}},
        resources=resources,
        token_count=token_count,
        special_token_ids=special_token_ids,
    )

    def add(name: str, gguf_name: str, inputs: tuple[str, ...] = ()) -> None:
        # The GGUF tensor's own shape is the source of truth (the logical parameter binds to it);
        # reading it here avoids hardcoding dimensions that drift from the release.
        shape = tuple(store.tensor(gguf_name).shape)
        factory = lambda s, fmt=None, _n=gguf_name, _s=shape: ggml_or_plain(s, _n, _s)
        model.add(Parameter(name, shape, factory(store), factory, tuple(inputs), "bf16", "text"))

    def add_vec(name: str, gguf_name: str) -> None:
        shape = tuple(store.tensor(gguf_name).shape)
        factory = lambda s, fmt=None, _n=gguf_name, _s=shape: plain(s, _n, _s)
        model.add(Parameter(name, shape, factory(store), factory, (), "bf16", "text"))

    def add_vec_f32(name: str, gguf_name: str) -> None:
        # The MLA sink logits are stored FP32 and are not BF16-exact, so they bind as FP32 with the
        # BF16-exactness check off.
        shape = tuple(store.tensor(gguf_name).shape)
        factory = lambda s, fmt=None, _n=gguf_name, _s=shape: plain(s, _n, _s, bf16_exact=False)
        model.add(Parameter(name, shape, factory(store), factory, (), "fp32", "text"))

    def add_f32(name: str, gguf_name: str, inputs: tuple[str, ...] = ()) -> None:
        # The mHC mixing projections are stored FP32 and are not BF16-exact.
        shape = tuple(store.tensor(gguf_name).shape)
        factory = lambda s, fmt=None, _n=gguf_name, _s=shape: plain(s, _n, _s, bf16_exact=False)
        model.add(Parameter(name, shape, factory(store), factory, tuple(inputs), "fp32", "text"))

    def add_vq(name: str, gguf_name: str) -> None:
        # The routed experts are one DQVL v3 VQ blob per layer. The source is LAZY (mmap), so binding
        # all 43 does not pull ~100 GB into memory; import_vq_expert_blob reads source.raw() when the
        # layer's job runs and writes the blob verbatim as one 4 KiB-aligned record (design §4).
        blob = vq_blob_source(store.paths[0], gguf_name)
        model.add(Parameter(name, tuple(blob.shape), blob, lambda s, fmt=None, _b=blob: _b, (), "vq_ds41", "text"))

    add("token_embd", "token_embd.weight")
    add_vec("output_norm", "output_norm.weight")
    add("output", "output.weight")

    for layer in range(layers):
        p = f"blk.{layer}."
        add_vec(p + "attn_norm", p + "attn_norm.weight")
        add(p + "attention/q_a", p + "attn_q_a.weight")
        add_vec(p + "attention/q_a_norm", p + "attn_q_a_norm.weight")
        add(p + "attention/q_b", p + "attn_q_b.weight")
        add(p + "attention/kv", p + "attn_kv.weight")
        add_vec(p + "attention/kv_norm", p + "attn_kv_a_norm.weight")
        add_vec_f32(p + "attention/sinks", p + "attn_sinks.weight")
        add(p + "attention/output_a", p + "attn_output_a.weight")
        add(p + "attention/output_b", p + "attn_output_b.weight")
        add_f32(p + "mhc/attn_fn", p + "hc_attn_fn.weight")
        add_vec_f32(p + "mhc/attn_scale", p + "hc_attn_scale.weight")
        add_vec_f32(p + "mhc/attn_base", p + "hc_attn_base.weight")
        add_vec(p + "ffn_norm", p + "ffn_norm.weight")
        add_f32(p + "mhc/ffn_fn", p + "hc_ffn_fn.weight")
        add_vec_f32(p + "mhc/ffn_scale", p + "hc_ffn_scale.weight")
        add_vec_f32(p + "mhc/ffn_base", p + "hc_ffn_base.weight")
        add(p + "moe/router", p + "ffn_gate_inp.weight")
        add_vec_f32(p + "moe/router_bias", p + "exp_probs_b.bias")
        add(p + "moe/shared/gate", p + "ffn_gate_shexp.weight")
        add(p + "moe/shared/up", p + "ffn_up_shexp.weight")
        add(p + "moe/shared/down", p + "ffn_down_shexp.weight")
        # The routed experts are one VQ blob per layer, bound lazily over the mmap'd VQ source and
        # imported verbatim through the import_vq_expert_blob recipe path (design §4).
        add_vq(p + "moe/experts_vq", p + "ffn_exps_vq.blob")
        # The compressed-KV layers (the kv source layers: 2, 8, 14, 20) own the compressor; the
        # ratio-1 layer has no gate (its input is the plain projection). The indexer is bound on
        # its source layers (2, 8, 14, 20: with the key projection) and on the Reindex layers
        # (24, 28, 32, 36: the query projection and the weights only; they reuse the key).
        if f"blk.{layer}.attn_compressor_kv.weight" in store.tensors:
            add(p + "compressor/kv", p + "attn_compressor_kv.weight")
            add_vec(p + "compressor/norm", p + "attn_compressor_norm.weight")
            if f"blk.{layer}.attn_compressor_gate.weight" in store.tensors:
                add(p + "compressor/gate", p + "attn_compressor_gate.weight")
        if f"blk.{layer}.indexer.attn_q_b.weight" in store.tensors:
            add(p + "indexer/q_b", p + "indexer.attn_q_b.weight")
            add(p + "indexer/proj", p + "indexer.proj.weight")
            if f"blk.{layer}.indexer.wk.weight" in store.tensors:
                add(p + "indexer/wk", p + "indexer.wk.weight")
                add_vec(p + "indexer/k_norm", p + "indexer.k_norm.weight")

    # Engram: the retrieval layers' wkv projection (FP8_32X32 -> the reference's BF16-dequantized
    # weight) and the q/k gate vectors (F32), plus the n-gram hash constants: the compressed token
    # map (I32) and the multipliers/primes/offsets tables (I64) bound as direct integer tensors.
    for layer in [int(x) for x in text.get("engram_layer_ids", [])]:
        p = f"blk.{layer}."
        add(p + "engram/wkv", p + "engram_wkv.weight")
        add_f32(p + "engram/q", p + "engram_q.weight")
        add_f32(p + "engram/k", p + "engram_k.weight")

    from .sources.gguf_logical import integer_table

    def add_integer(name: str, gguf_name: str, direct_format: str) -> None:
        shape = tuple(store.tensor(gguf_name).shape)
        factory = lambda s, fmt=None, _n=gguf_name, _s=shape: integer_table(s, _n, _s)
        model.add(Parameter(name, shape, factory(store), factory, (), direct_format, "text"))

    add_integer("engram/token_map", "engram.token_map", "int32")
    add_integer("engram/multipliers", "engram.multipliers", "int64")
    add_integer("engram/primes", "engram.primes", "int64")
    add_integer("engram/offsets", "engram.offsets", "int64")

    # The DSpark/MTP drafter towers: their VQ expert blobs (mtp.{T}.ffn_exps_vq.blob) and the dense
    # skeleton (FP8_32X32 matrices bound as their exact BF16 values, plus the norms, mHC params,
    # router, shared expert and sinks of each tower).
    for tower in range(int(text.get("num_nextn_predict_layers", 3))):
        t_ = f"mtp.{tower}."
        add_f32(t_ + "mhc/attn_fn", t_ + "hc_attn_fn.weight")
        add_vec_f32(t_ + "mhc/attn_scale", t_ + "hc_attn_scale.weight")
        add_vec_f32(t_ + "mhc/attn_base", t_ + "hc_attn_base.weight")
        add_vec(t_ + "attn_norm", t_ + "attn_norm.weight")
        add(t_ + "attention/q_a", t_ + "attn_q_a.weight")
        add_vec(t_ + "attention/q_a_norm", t_ + "attn_q_a_norm.weight")
        add(t_ + "attention/q_b", t_ + "attn_q_b.weight")
        add(t_ + "attention/kv", t_ + "attn_kv.weight")
        add_vec(t_ + "attention/kv_norm", t_ + "attn_kv_a_norm.weight")
        add_vec_f32(t_ + "attention/sinks", t_ + "attn_sinks.weight")
        add(t_ + "attention/output_a", t_ + "attn_output_a.weight")
        add(t_ + "attention/output_b", t_ + "attn_output_b.weight")
        add_f32(t_ + "mhc/ffn_fn", t_ + "hc_ffn_fn.weight")
        add_vec_f32(t_ + "mhc/ffn_scale", t_ + "hc_ffn_scale.weight")
        add_vec_f32(t_ + "mhc/ffn_base", t_ + "hc_ffn_base.weight")
        add_vec(t_ + "ffn_norm", t_ + "ffn_norm.weight")
        add(t_ + "moe/router", t_ + "ffn_gate_inp.weight")
        add_vec_f32(t_ + "moe/router_bias", t_ + "exp_probs_b.bias")
        add(t_ + "moe/shared/gate", t_ + "ffn_gate_shexp.weight")
        add(t_ + "moe/shared/up", t_ + "ffn_up_shexp.weight")
        add(t_ + "moe/shared/down", t_ + "ffn_down_shexp.weight")
        add_vq(f"mtp.{tower}.moe/experts_vq", f"mtp.{tower}.ffn_exps_vq.blob")

    # DSpark's shared heads: the conditioning projection, the Markov head/embedding, the
    # confidence head and the output normalisation.
    add("mtp/main_proj", "mtp.main_proj.weight")
    add_vec("mtp/main_norm", "mtp.main_norm.weight")
    add("mtp/markov_embd", "mtp.markov_embd.weight")
    add("mtp/markov_head", "mtp.markov_head.weight")
    add("mtp/confidence", "mtp.confidence.weight")
    add_vec("mtp/out_norm", "mtp.out_norm.weight")

    return model