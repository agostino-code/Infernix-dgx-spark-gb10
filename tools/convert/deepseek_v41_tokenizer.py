"""The DeepSeek-V4.1 text frontend resources reconstructed from the VQ GGUF metadata.

The GGUF carries the tokenizer (``tokenizer.ggml.tokens`` / ``tokenizer.ggml.merges``, model
``gpt2``, pre ``joyai-llm``, bos 0, eos 1) but the release ships no HF ``tokenizer.json``. The
artifact's frontend resources are therefore built from it:

- ``tokenizer.json``: the byte-level BPE vocabulary and merge ranks plus the added tokens
  (ids >= 128,000: the 1,283 special/added tokens of the 129,280-token domain);
- ``tokenizer_config.json``: the BOS/EOS/pad ids and the added-tokens decoder.

The pre-tokenization is the JoyAI split (ds4-dfm-rs ``crates/ds4-core/src/tok.rs``
``bpe_tokenize_text_joyai``), implemented in the Infernix DeepSeek frontend, not a stored regex;
the resources record no ``pre_tokenizer``. ``load_resources``' ``token_domain`` validates the
contiguous 0..129,279 domain and the special flags.
"""

from __future__ import annotations

import json

# The base BPE vocabulary of the 129,280-token domain; ids >= BPE_VOCAB are the added tokens.
BPE_VOCAB = 128000


def tokenizer_resources(meta: dict) -> tuple[dict, dict]:
    """Build (tokenizer.json, tokenizer_config.json) from the GGUF metadata mapping."""
    tokens = list(meta["tokenizer.ggml.tokens"])
    merges = list(meta.get("tokenizer.ggml.merges", []))
    if not tokens:
        raise ValueError("the GGUF metadata has no tokenizer.ggml.tokens")
    if len(tokens) != len(set(tokens)):
        raise ValueError("the GGUF tokenizer lists duplicate tokens")
    bos = int(meta.get("tokenizer.ggml.bos_token_id", 0))
    eos = int(meta.get("tokenizer.ggml.eos_token_id", 1))
    pad = int(meta.get("deepseek4.engram.pad_id_compressed", 2))
    vocab = {token: index for index, token in enumerate(tokens)}
    added = []
    decoder = {}
    for index in range(BPE_VOCAB, len(tokens)):
        token = {"id": index, "content": tokens[index], "special": True}
        added.append(token)
        decoder[str(index)] = {"content": tokens[index], "special": True}
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "vocab": vocab,
            "merges": merges,
        },
    }
    config = {
        "tokenizer_class": "DeepseekTokenizer",
        "model_max_length": 131072,
        "bos_token": tokens[bos],
        "eos_token": tokens[eos],
        "pad_token": tokens[pad],
        "bos_token_id": bos,
        "eos_token_id": eos,
        "pad_token_id": pad,
        "added_tokens_decoder": decoder,
        "pre": str(meta.get("tokenizer.ggml.pre", "joyai-llm")),
        "clean_up_tokenization_spaces": False,
    }
    return tokenizer, config


def _dump(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")


def tokenizer_resource_bytes(meta: dict) -> dict[str, bytes]:
    tokenizer, config = tokenizer_resources(meta)
    return {
        "tokenizer.json": _dump(tokenizer),
        "tokenizer_config.json": _dump(config),
    }
