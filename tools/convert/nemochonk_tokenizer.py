"""Tekken v15 tokenizer resources for the NemoChonk artifact (mistralai's n4-v6 vocabulary).

The checkpoint ships ``tekken.json``: a tiktoken BPE — ``config.pattern`` is the pretokenizer
regex and ``vocab`` lists ``{rank, token_bytes}`` (base64 raw bytes) in merge-rank order; the
1000 ``special_tokens`` carry their own rank. Mistral's reference assigns the special tokens ids
0..num_special-1 (their rank) and the regular tokens id = rank + num_special (mistral-common
``Tekkenizer.encode``).

This module renders the artifact's frontend resources in the Hugging Face byte-level BPE form
``tokenizer.json`` (+ ``tokenizer_config.json``): the vocabulary is the GPT-2 byte-to-unicode
encoding of each token's bytes, the merges are the tiktoken rank order recovered by splitting
each token into two earlier-ranked vocabulary pieces, and the pretokenizer carries the Tekken
regex as a ``Regex`` pattern.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

_NUM_SPECIAL = 1000


def _byte_to_unicode() -> dict[int, str]:
    """The GPT-2 byte-level BPE alphabet (the inverse of HF's byte decoder)."""

    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def tokenizer_resources(root: Path | str) -> dict[str, bytes]:
    """The artifact's tokenizer resources from the checkpoint's ``tekken.json``."""
    path = Path(root) / "tekken.json"
    if not path.is_file():
        raise ValueError(f"{root}: a NemoChonk source needs its tekken.json")
    tekken = json.loads(path.read_text())
    vocab_list = tekken.get("vocab")
    special = tekken.get("special_tokens")
    pattern = tekken.get("config", {}).get("pattern")
    if not isinstance(vocab_list, list) or not isinstance(special, list) or not isinstance(pattern, str):
        raise ValueError(f"{path}: tekken.json lacks the vocab/special_tokens/config.pattern")
    num_special = tekken["config"].get("default_num_special_tokens", len(special))
    if num_special != len(special):
        raise ValueError(f"{path}: special token count differs from default_num_special_tokens")
    byte_to_unicode = _byte_to_unicode()

    def piece(raw: bytes) -> str:
        return "".join(byte_to_unicode[b] for b in raw)

    vocab: dict[str, int] = {}
    ranks: dict[str, int] = {}
    regular: list[tuple[int, str]] = []
    for item in vocab_list:
        raw = base64.b64decode(item["token_bytes"])
        text = piece(raw)
        token_id = int(item["rank"]) + num_special
        if text in vocab:
            raise ValueError(f"{path}: duplicate regular token {text!r}")
        vocab[text] = token_id
        ranks[text] = int(item["rank"])
        regular.append((int(item["rank"]), text))
    regular.sort()
    # A merge (a, b) creates the token "ab" at its rank; recover one split per regular token in
    # rank order (each piece must exist earlier: tiktoken's mergeable_ranks property).
    merges: list[str] = []
    ordered = [text for _, text in regular]
    for rank, text in regular:
        if len(text) < 2:
            continue
        for split in range(1, len(text)):
            a, b = text[:split], text[split:]
            if a in ranks and b in ranks and ranks[a] < rank and ranks[b] < rank:
                merges.append(f"{a} {b}")
                break
        else:
            if text not in vocab:  # pragma: no cover - every regular token must decompose
                raise ValueError(f"{path}: regular token {text!r} has no lower-rank split")
    added = [
        {
            "id": int(item["rank"]),
            "content": item["token_str"],
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for item in special
    ]
    special_by_id = {int(item["rank"]): item["token_str"] for item in special}
    tokenizer = {
        "version": "1.0",
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Regex", "pattern": {"Regex": pattern}},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": special_by_id.get(0),
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    bos = int(next(item["rank"] for item in special if item["token_str"] == "<s>"))
    eos = int(next(item["rank"] for item in special if item["token_str"] == "</s>"))
    config = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": special_by_id.get(0),
        "bos_token_id": bos,
        "eos_token_id": eos,
        "tokenizer_class": "Tekkenizer",
        "add_bos_token": True,
        "add_eos_token": False,
        "chat_template": "",
    }
    return {
        "tokenizer.json": json.dumps(tokenizer, ensure_ascii=False).encode(),
        "tokenizer_config.json": json.dumps(config).encode(),
    }
