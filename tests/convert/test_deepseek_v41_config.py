"""The DeepSeek-V4.1 converter config mapping: the canonical HF config.json -> the flat artifact
configuration parse_config reads. Checked field-by-field against the release's real config, so the
converter and the C++ parser cannot drift. Host only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tools.convert.deepseek_v41 import (
    VQ_RECORD_ALIGNMENT,
    is_deepseek_v41,
    read_vq_blobs,
    text_config,
    vq_blob_geometry,
)

# The real 1214 GGUF, when present, qualifies the VQBLOB reader end-to-end.
GGUF = os.environ.get("INFERNIX_DEEPSEEK_V41_GGUF", "")

CONFIG = json.loads((Path(__file__).parent / "data" / "deepseek_v41_config.json").read_text())


def test_is_deepseek_v41():
    assert is_deepseek_v41(CONFIG)
    assert not is_deepseek_v41({"architectures": ["Qwen4ExpForCausalLM"]})
    assert not is_deepseek_v41({"architectures": "DeepseekV41ForCausalLM"})


def test_text_config_maps_every_field():
    c = text_config(CONFIG)
    assert c["architectures"] == ["DeepseekV41ForCausalLM"]
    assert c["model_type"] == "deepseek_v41"
    assert c["hidden_size"] == 5120
    assert c["vocab_size"] == 129280
    assert c["num_hidden_layers"] == 40
    assert c["max_position_embeddings"] == 1048576
    assert c["rms_norm_eps"] == 1e-20
    assert c["eos_token_id"] == 1
    assert c["untied_embedding"] is True

    assert c["mhc"] == {
        "streams": 4, "width": 20480, "coefficients": 24, "sinkhorn_iterations": 20, "sinkhorn_epsilon": 1e-6,
    }
    assert c["attention"] == {
        "heads": 64, "head_dim": 512, "rotated_dim": 64, "kv_lora_rank": 512, "q_lora_rank": 1280,
        "out_groups": 8, "o_lora": 1024, "has_sink": True,
    }
    assert c["indexer"] == {"heads": 32, "head_dim": 128, "top_k": 512, "block_size": 8, "level1_blocks": 2048}
    assert c["sparse"]["compress_ratios"] == CONFIG["text_config"]["compress_ratios"]
    assert c["sparse"]["kv_source_layers"] == [2, 8, 14, 20]
    assert c["sparse"]["index_source_layers"] == [2, 8, 14, 20, 24, 28, 32, 36]
    assert c["sparse"]["candidate_source_layer"] == 20
    assert c["sparse"]["candidate_topk_blocks"] == 2048
    assert c["sparse"]["candidate_block_size"] == 8
    assert c["sparse"]["sliding_window"] == 128
    assert c["moe"] == {
        "experts": 384, "top_k": 6, "shared": 1, "intermediate": 2304, "swiglu_clamp": 10.0,
        "vq_k": 4096, "vq_k_13bit": 8192, "vq_codebook_layers_13bit": 14,
    }
    assert c["engram"] == {
        "layers": [1, 14], "min_order": 2, "max_order": 4, "vocab": 99092, "hash_heads": 8,
        "rows_per_token": 24, "values_per_row": 256, "table_rows": [384006168, 384016682],
    }
    assert c["dspark"] == {
        "blocks": 3, "experts": 128, "top_k": 3, "draft_positions": 5, "noise_token_id": 128799,
        "markov_rank": 256, "condition_from": 37, "has_confidence_head": True,
    }
    assert c["vision"] == {"layers": 32, "width": 1024, "has_aligner": True}
    assert c["rope"] == {"theta": 160000.0, "yarn_factor": 16.0, "original_span": 65536}


def test_text_config_refuses_a_wrong_architecture():
    bad = dict(CONFIG, architectures=["Qwen4ExpForCausalLM"])
    try:
        text_config(bad)
    except ValueError:
        return
    raise AssertionError("a wrong architecture was accepted")


def test_text_config_refuses_a_non_yarn_rope():
    bad = json.loads(json.dumps(CONFIG))
    bad["text_config"]["rope_scaling"] = {"rope_type": "linear", "factor": 1.0}
    try:
        text_config(bad)
    except ValueError:
        return
    raise AssertionError("a non-YaRN rope was accepted")


def test_vq_blob_geometry_pads_to_alignment():
    # The real text-layer blob is 2,767,968,272 bytes (blk.{L}.ffn_exps_vq.blob).
    blob_bytes, stride = vq_blob_geometry(2767968272)
    assert blob_bytes == 2767968272
    assert stride == 2767970304  # align_up(2767968272, 4096)
    assert stride % VQ_RECORD_ALIGNMENT == 0
    assert stride >= blob_bytes
    # An exact multiple stays put; a small blob pads up to one aligned record.
    assert vq_blob_geometry(4096) == (4096, 4096)
    assert vq_blob_geometry(1) == (1, 4096)
    # Refuses bad input.
    with pytest.raises(ValueError):
        vq_blob_geometry(0)
    with pytest.raises(ValueError):
        vq_blob_geometry(-5)
    with pytest.raises(ValueError):
        vq_blob_geometry(100, 3000)  # alignment not a power of two


@pytest.mark.skipif(not GGUF or not Path(GGUF).exists(), reason="DeepSeek-V4.1 GGUF not available")
def test_read_vq_blobs_finds_all_43():
    blobs = read_vq_blobs(GGUF)
    assert len(blobs) == 43  # 40 text layers + 3 DSpark/MTP towers
    text = sorted(n for n in blobs if n.startswith("blk."))
    mtp = sorted(n for n in blobs if n.startswith("mtp."))
    assert len(text) == 40 and len(mtp) == 3
    # Three blob sizes by design: layers 0-13 carry the 13th-bit plane (K=8192), layers 14-39 are
    # 12-bit (K=4096), and the DSpark towers have 128 experts.
    by_size = {}
    for name, (offset, nbytes) in blobs.items():
        assert offset > 0
        by_size.setdefault(nbytes, []).append(name)
    assert len(by_size[2767968272]) == 14  # blk.0-13, 13-bit
    assert len(by_size[2555598864]) == 26  # blk.14-39, 12-bit
    assert len(by_size[851888144]) == 3    # mtp.0-2, 128 experts
    assert all(n.startswith("mtp.") for n in by_size[851888144])


@pytest.mark.skipif(not GGUF or not Path(GGUF).exists(), reason="DeepSeek-V4.1 GGUF not available")
def test_read_vq_blobs_offsets_land_on_the_dqvl_magic():
    # Every returned offset must point at the blob's 'DQVL' magic (0x4C565144), the only proof the
    # span is the blob start and not a misaligned cursor position.
    with open(GGUF, "rb") as stream:
        for name, (offset, _nbytes) in read_vq_blobs(GGUF).items():
            stream.seek(offset)
            assert stream.read(4) == b"DQVL", f"{name}: offset {offset} is not a DQVL blob header"

@pytest.mark.skipif(not GGUF or not Path(GGUF).exists(), reason="DeepSeek-V4.1 GGUF not available")
def test_recipe_keeps_the_stored_q4_k_skeleton():
    """The 1214 GGUF is the quantized release: its dense skeleton is Q4_K and must be imported
    verbatim, not dequantized to BF16 (which would add ~11 GB on the GB10's 121.6 GiB unified
    memory). Matrices take the 16-row tiles of the narrow kernels; the embedding is a row gather.
    """
    from tools.convert.deepseek_v41 import build_model, gguf_base_config
    from tools.convert.official_recipes import RECIPES
    from tools.convert.recipe import Recipe, default_layout
    from tools.convert.sources.gguf_raw import GgufStore

    store = GgufStore([GGUF])
    try:
        config = gguf_base_config(store)
        model = build_model(store, config)
    finally:
        store.close()
    # The attention trunk's remaining weights are bound: the KV norm, the compressor on the kv
    # source layers (2, 8, 14 with a gate, 20 ratio-1 without), the indexer on its source layers
    # (with the key projection) and the Reindex layers (query + weights only), the router weight,
    # and the FFN mHC parameters.
    assert "blk.0.attention/kv_norm" in model.parameters
    assert "blk.2.compressor/kv" in model.parameters and "blk.2.compressor/gate" in model.parameters
    assert "blk.20.compressor/kv" in model.parameters and "blk.20.compressor/gate" not in model.parameters
    assert "blk.2.indexer/wk" in model.parameters and "blk.2.indexer/q_b" in model.parameters
    assert "blk.24.indexer/q_b" in model.parameters and "blk.24.indexer/wk" not in model.parameters
    assert model.parameters["blk.0.moe/router"].source.label.endswith("ffn_gate_inp.weight")
    assert model.parameters["blk.0.moe/router_bias"].source.label.endswith("exp_probs_b.bias")
    assert "blk.0.mhc/ffn_fn" in model.parameters
    recipe = Recipe(model)
    RECIPES["deepseek_v41"](model, recipe, {})
    assert recipe.selections["blk.0.attention/q_b"][0].format == "ggml_q4_k"
    assert (recipe.selections["blk.0.attention/q_b"][0].layout
            or default_layout("ggml_q4_k")) == "ggml_tiles16_v1"
    assert recipe.selections["blk.0.attention/q_b"][0].method.__name__ == "import_ggml_rows"
    assert recipe.selections["output"][0].format == "ggml_q4_k"
    assert (recipe.selections["output"][0].layout or default_layout("ggml_q4_k")) == "ggml_tiles16_v1"
    assert recipe.selections["token_embd"][0].format == "ggml_q4_k"
    assert (recipe.selections["token_embd"][0].layout
            or default_layout("ggml_q4_k")) == "ggml_rows_v1"
    # The plain vectors keep their direct binding and the VQ experts stay verbatim.
    assert recipe.selections["blk.0.attention/q_a_norm"][0].format == "bf16"
    assert recipe.selections["blk.0.mhc/attn_fn"][0].format == "fp32"
    assert recipe.selections["blk.0.moe/experts_vq"][0].format == "vq_ds41"
