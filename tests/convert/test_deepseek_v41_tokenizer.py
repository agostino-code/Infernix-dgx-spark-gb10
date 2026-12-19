from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.convert.deepseek_v41_tokenizer import (  # noqa: E402
    BPE_VOCAB,
    tokenizer_resource_bytes,
    tokenizer_resources,
)
from tools.convert.resources import token_domain  # noqa: E402


def _meta(added: int = 3) -> dict:
    tokens = [f"t{i}" for i in range(BPE_VOCAB)] + [f"<special_{i}>" for i in range(added)]
    merges = ["t0 t1", "t1 t2"]
    return {
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
        "deepseek4.engram.pad_id_compressed": 2,
        "tokenizer.ggml.pre": "joyai-llm",
    }


def test_resources_validate_in_the_public_domain():
    meta = _meta()
    tokenizer, config = tokenizer_resources(meta)
    count, special = token_domain(tokenizer, config, len(meta["tokenizer.ggml.tokens"]))
    assert count == BPE_VOCAB + 3
    assert special == tuple(range(BPE_VOCAB, BPE_VOCAB + 3))
    assert config["bos_token_id"] == 0 and config["eos_token_id"] == 1
    assert config["pad_token_id"] == 2
    assert tokenizer["model"]["type"] == "BPE"
    assert tokenizer["model"]["byte_fallback"] is True
    assert tokenizer["model"]["merges"] == ["t0 t1", "t1 t2"]
    assert config["pre"] == "joyai-llm"


def test_resource_bytes_round_trip():
    files = tokenizer_resource_bytes(_meta(1))
    assert set(files) == {"tokenizer.json", "tokenizer_config.json"}
    tokenizer = json.loads(files["tokenizer.json"])
    config = json.loads(files["tokenizer_config.json"])
    assert tokenizer["added_tokens"][0] == {"id": BPE_VOCAB, "content": "<special_0>", "special": True}
    assert config["added_tokens_decoder"][str(BPE_VOCAB)]["content"] == "<special_0>"


def test_duplicate_tokens_are_rejected():
    meta = _meta()
    meta["tokenizer.ggml.tokens"][5] = meta["tokenizer.ggml.tokens"][4]
    try:
        tokenizer_resources(meta)
    except ValueError:
        return
    raise AssertionError("duplicate tokens must be rejected")


def test_the_real_gguf_when_present():
    gguf = Path("/home/pgx/Documenti/DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf")
    if not gguf.exists():
        return
    sys.path.insert(0, str(ROOT / "tests" / "models" / "deepseek_v41"))
    import reference_dump as rd

    g = rd.GGUF(str(gguf))
    tokenizer, config = tokenizer_resources(g.meta)
    count, special = token_domain(tokenizer, config, len(g.meta["tokenizer.ggml.tokens"]))
    assert count == 129280
    assert len(tokenizer["model"]["merges"]) == len(g.meta["tokenizer.ggml.merges"]) == 127741
    assert len(special) == 1280
    assert config["bos_token"] == "<｜begin▁of▁sentence｜>"
    assert config["eos_token"] == "<｜end▁of▁sentence｜>"
