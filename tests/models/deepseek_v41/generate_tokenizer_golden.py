#!/usr/bin/env python3
"""DeepSeek-V4.1 tokenizer golden (tests/fixtures/deepseek_v41/tokenizer_golden.json).

The reference ids come from the ds4-dfm-rs tokenizer (`crates/ds4-core/src/tok.rs`,
`Vocab::encode_bytes` with the DeepSeek4 family: the JoyAI split + BPE over the GGUF's
tokens/merges). The golden records the byte size and SHA-256 of the tokenizer.json resource it
belongs to, and writes that resource (with tokenizer_config.json) into a directory for the C++
test.

usage: generate_tokenizer_golden.py --gguf PATH --tokdump BIN --dir DIR --out GOLDEN.json
  --tokdump: a ds4-core example reading hex-encoded UTF-8 lines from stdin and printing the
             comma-separated ids per line; build it in ds4-dfm-rs with
             `cargo build --release --example ds41_tok -p ds4-core` from
             crates/ds4-core/examples/ds41_tok.rs:

                 use ds4_core::{ModelFamily, Vocab};
                 use std::io::{self, BufRead, Write};
                 fn main() {
                     let args: Vec<String> = std::env::args().collect();
                     let tok = Vocab::load_path(std::path::Path::new(&args[1]),
                                                ModelFamily::DeepSeek4).expect("load");
                     for line in io::stdin().lock().lines() {
                         let line = line.unwrap();
                         let bytes: Vec<u8> = (0..line.trim().len() / 2)
                             .map(|i| u8::from_str_radix(&line.trim()[2 * i..2 * i + 2], 16).unwrap())
                             .collect();
                         let ids: Vec<String> = tok.encode_bytes(&bytes).iter().map(|i| i.to_string()).collect();
                         writeln!(io::stdout(), "{}", ids.join(",")).unwrap();
                     }
                 }
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "models" / "deepseek_v41"))

CASES = [
    "hello world",
    "Hello, World!",
    "The quick brown fox jumps over the lazy dog.",
    "don't can't it's we're I'll I'd he've",
    "DON'T",
    "a",
    " ",
    "  ",
    "   ",
    " a",
    "  a",
    " .",
    "  .",
    " .a",
    "..",
    "...",
    "a.b",
    "a . b",
    "a  .  b",
    "a\nb",
    "a\r\nb",
    "a\n\nb",
    "a\n b",
    "a \nb",
    "a\t b",
    "\t\t",
    "1 12 123 1234 12345",
    "3.14159",
    "1,000,000",
    "0x1F",
    "a1b2c3",
    "-1 +2 = 1",
    "1+2=3",
    "foo/bar/baz",
    "a_b_c",
    "camelCaseWord snake_case ident123",
    "def f(x):\n    return x * 2\n",
    "if (a && b) { c = -d; }",
    "path\\to\\file.txt",
    "http://example.com/a?b=c&d=e",
    "user@example.net",
    "日本語のテキストです。",
    "中文测试，标点符号。",
    "한국어 텍스트",
    "Привет, мир!",
    "Γειά σου Κόσμε",
    "café naïve résumé",
    "ÅÄÖ åäö",
    "ñ ç ü",
    "e\u0301 combining acute",
    "a\u200bb zero width",
    "a\u00a0b nbsp",
    "🙂🙃🚀 emoji ﷽",
    "👨‍👩‍👧‍👦 family",
    "ｆｕｌｌｗｉｄｔｈ ３４５",
    "١٢٣ ٤٥٦",
    "½ ¾ × ÷ ±",
    "€ £ ¥ ₹ ₽",
    "© ® ™ § ¶ †",
    "a\u00adb soft hyphen",
    "\"\'\'\'quotes\"",
    "-_=+[]{}|;:,.<>/?~`!@#$%^&*()",
    "<｜begin▁of▁sentence｜>",
    "<｜User｜>hello<｜Assistant｜>",
    "<think>reasoning</think>",
    "Hello\n\n\nworld\n",
    "  leading and trailing  ",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01",
    "DeepSeek-V4.1-Flash-1214",
]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokdump", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import reference_dump as rd
    from tools.convert.deepseek_v41_tokenizer import tokenizer_resource_bytes

    g = rd.GGUF(args.gguf)
    files = tokenizer_resource_bytes(g.meta)
    directory = Path(args.dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (directory / name).write_bytes(data)
    lines = "\n".join(text.encode("utf-8").hex() for text in CASES) + "\n"
    out = subprocess.run([args.tokdump, args.gguf], input=lines, text=True,
                         capture_output=True, check=True)
    id_lines = out.stdout.strip().split("\n")
    if len(id_lines) != len(CASES):
        raise SystemExit(f"{len(id_lines)} id lines for {len(CASES)} cases")
    cases = []
    for text, id_line in zip(CASES, id_lines):
        ids = [int(x) for x in id_line.split(",")] if id_line else []
        cases.append({"text": text, "ids": ids})
    golden = {
        "tokenizer_json_bytes": len(files["tokenizer.json"]),
        "tokenizer_json_sha256": hashlib.sha256(files["tokenizer.json"]).hexdigest(),
        "cases": cases,
    }
    Path(args.out).write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(cases)} cases, tokenizer.json {len(files['tokenizer.json'])} bytes")


if __name__ == "__main__":
    main()
