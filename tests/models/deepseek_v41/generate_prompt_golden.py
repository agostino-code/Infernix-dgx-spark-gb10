#!/usr/bin/env python3
"""DeepSeek-V4.1 DSML prompt golden (tests/fixtures/deepseek_v41/prompt_golden.json).

The prompt strings come from the official encoding oracle vendored in ds4-dfm-rs
(tests/ds41_ref/oracle/encoding_1214.py `encode_messages`). The C++ frontend
(frontend/prompt.cpp) renders the same messages and must produce the same bytes.

usage: generate_prompt_golden.py --oracle-dir PATH --out GOLDEN.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cases() -> list[dict]:
    return [
        {"name": "plain-user", "messages": [{"role": "user", "content": "Hello"}]},
        {"name": "plain-chat-2", "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "How are you?"},
        ]},
        {"name": "system-then-user", "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ], "thinking_mode": "thinking"},
        {"name": "thinking-multi", "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "r1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2", "reasoning_content": "r2"},
            {"role": "user", "content": "Q3"},
        ], "thinking_mode": "thinking"},
        {"name": "thinking-keep-tail", "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "r1"},
        ], "thinking_mode": "thinking"},
        {"name": "thinking-no-drop", "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "r1"},
            {"role": "user", "content": "Q2"},
        ], "thinking_mode": "thinking", "drop_thinking": False},
        {"name": "chat-mode-drops-reasoning", "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1", "reasoning_content": "r1"},
        ], "thinking_mode": "chat"},
        {"name": "effort-30", "messages": [{"role": "user", "content": "Think"}],
         "thinking_mode": "thinking", "reasoning_effort": 30},
        {"name": "effort-default", "messages": [{"role": "user", "content": "Think"}],
         "thinking_mode": "thinking", "reasoning_effort": None},
        {"name": "tools", "messages": [
            {"role": "system", "content": "sys", "tools": [
                {"type": "function", "function": {"name": "get_weather", "description": "Weather",
                                                  "parameters": {"type": "object", "properties": {
                                                      "city": {"type": "string"}}}}}],
            },
            {"role": "user", "content": "Weather in Paris?"},
        ]},
        {"name": "tool-calls-and-result", "messages": [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather",
                                                              "arguments": "{\"city\": \"Paris\", \"days\": 3}"}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "Sunny 22C"},
            {"role": "assistant", "content": "It is sunny."},
        ]},
        {"name": "tool-result-order", "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{\"x\": [1, 2]}"}},
            ]},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
        ]},
        {"name": "mid-system", "messages": [
            {"role": "user", "content": "u1"},
            {"role": "system", "content": "mid"},
            {"role": "user", "content": "u2"},
        ]},
        {"name": "latest-reminder", "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "latest_reminder", "content": "remind"},
        ]},
        {"name": "task-query", "messages": [
            {"role": "user", "content": "classify", "task": "query"},
        ]},
        {"name": "task-action", "messages": [
            {"role": "user", "content": "do", "task": "action"},
        ], "thinking_mode": "thinking"},
        {"name": "wo-eos", "messages": [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a", "wo_eos": True},
        ]},
        {"name": "no-bos", "messages": [{"role": "user", "content": "x"}], "add_default_bos_token": False},
        {"name": "consecutive-assistants", "messages": [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a1"},
            {"role": "assistant", "content": "a2"},
        ]},
        {"name": "content-blocks", "messages": [
            {"role": "user", "content_blocks": [
                {"type": "text", "text": "part1"},
                {"type": "tool_result", "content": "res"},
                {"type": "text", "text": "part2"},
            ]},
        ], "thinking_mode": "thinking"},
        {"name": "grounding", "messages": [
            {"role": "user", "content": "where"},
            {"role": "assistant", "content": "see <｜box｜> here"},
        ]},
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.oracle_dir)
    import encoding_1214 as enc

    golden = {"cases": []}
    for case in cases():
        prompt = enc.encode_messages(
            case["messages"],
            thinking_mode=case.get("thinking_mode", "chat"),
            drop_thinking=case.get("drop_thinking", True),
            add_default_bos_token=case.get("add_default_bos_token", True),
            reasoning_effort=case.get("reasoning_effort"),
        )
        entry = dict(case)
        entry["prompt"] = str(prompt)
        golden["cases"].append(entry)
    Path(args.out).write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(golden['cases'])} cases")


if __name__ == "__main__":
    main()
