"""Unit and mock-server tests for tools/quality/han_contamination_gate.py."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from tools.quality import han_contamination_gate as gate


def _chat_response(
    content: str = "",
    reasoning: str = "",
    tool_args: list[str] | None = None,
    finish_reason: str = "stop",
) -> dict:
    tool_calls = [
        {"id": f"call_{i}", "type": "function", "function": {"name": "fn", "arguments": arg}}
        for i, arg in enumerate(tool_args or [])
    ]
    message: dict = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "completion_tokens": 12,
            "completion_tokens_details": {"reasoning_tokens": 4 if reasoning else 0},
        },
    }


class TestHanDetection(unittest.TestCase):
    def test_scan_response_clean_multilingual(self) -> None:
        resp = _chat_response(
            content="PostgreSQL использует синхронную репликацию на русском и español / Deutsch.",
            reasoning="Step 1: analyze requirements in pure European text.",
            tool_args=['{"language": "de", "sync": true}'],
        )
        scanned = gate.scan_response(resp)
        self.assertFalse(scanned["han_detected"])
        self.assertEqual(scanned["han_hits"], {})
        self.assertFalse(scanned["cjk_punct_detected"])
        self.assertEqual(scanned["completion_tokens"], 12)
        self.assertEqual(scanned["reasoning_tokens"], 4)

    def test_scan_response_detects_all_channels_and_ext_b(self) -> None:
        resp = _chat_response(
            content="Im synchronen Modus erfolgt 同步 mit dem Standby.",
            reasoning="Check 需求 before replying.",
            tool_args=['{"note": "ext_b_\U00020000_char"}'],
        )
        scanned = gate.scan_response(resp)
        self.assertTrue(scanned["han_detected"])
        self.assertEqual(scanned["han_hits"]["content"][0]["fragment"], "同步")
        self.assertEqual(scanned["han_hits"]["reasoning_content"][0]["fragment"], "需求")
        self.assertEqual(scanned["han_hits"]["tool_arguments"][0]["fragment"], "\U00020000")

    def test_scan_response_separates_cjk_punctuation_from_han(self) -> None:
        resp = _chat_response(content="Die Replikation ist synchron「ok」。")
        scanned = gate.scan_response(resp)
        self.assertFalse(scanned["han_detected"])
        self.assertTrue(scanned["cjk_punct_detected"])
        self.assertEqual([h["fragment"] for h in scanned["cjk_punct_hits"]["content"]], ["「", "」。"])


class TestEvaluateGate(unittest.TestCase):
    def _passing_summary(self) -> dict:
        return {
            "evaluated": 120,
            "rejected": 0,
            "han_contaminated": 0,
            "han_rate": 0.0,
            "cjk_punct_only_or_also": 0,
            "thinking_off_form": "chat_template_kwargs.enable_thinking=false",
            "cjk_controls": [
                {"control": "zh_native", "status": 200, "han_detected": True, "han_count": 20},
                {"control": "de_to_zh", "status": 200, "han_detected": True, "han_count": 10},
            ],
        }

    def test_passing_summary(self) -> None:
        verdict = gate.evaluate_gate(self._passing_summary())
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["failures"], [])

    def test_fails_on_han_hit_or_rate(self) -> None:
        s = self._passing_summary()
        s["han_contaminated"] = 1
        s["han_rate"] = 1 / 120
        verdict = gate.evaluate_gate(s, max_han_hits=0, max_han_rate=0.0)
        self.assertFalse(verdict["passed"])
        self.assertGreaterEqual(len(verdict["failures"]), 2)

    def test_fails_on_rejected_punct_missing_off_or_broken_cjk_control(self) -> None:
        s = self._passing_summary()
        s["rejected"] = 1
        s["cjk_punct_only_or_also"] = 2
        s["thinking_off_form"] = None
        s["cjk_controls"][1]["han_detected"] = False
        s["cjk_controls"][1]["han_count"] = 0
        verdict = gate.evaluate_gate(s, fail_on_cjk_punct=True)
        self.assertFalse(verdict["passed"])
        joined = "\n".join(verdict["failures"])
        self.assertIn("rejected", joined)
        self.assertIn("CJK punctuation", joined)
        self.assertIn("thinking-off", joined)
        self.assertIn("de_to_zh", joined)


class _MockServer:
    def __init__(
        self,
        *,
        inject_han: bool = False,
        break_cjk_control: bool = False,
        always_think: bool = False,
        reject_thinking_kwargs: bool = False,
        only_effort_none: bool = False,
    ) -> None:
        self.inject_han = inject_han
        self.break_cjk_control = break_cjk_control
        self.always_think = always_think
        self.reject_thinking_kwargs = reject_thinking_kwargs
        self.only_effort_none = only_effort_none
        self.recorded_requests: list[dict] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_MockServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                if self.path != "/v1/models":
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps({"object": "list", "data": [{"id": "mock-qwen4"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                with outer._lock:
                    outer.recorded_requests.append(req)
                if outer.reject_thinking_kwargs and any(
                    k in req for k in ("chat_template_kwargs", "reasoning_effort", "enable_thinking")
                ):
                    err = json.dumps({"error": {"message": "unsupported thinking parameter"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                prompt = req["messages"][0]["content"]
                is_cjk_ctrl = any(p == prompt for _, p in gate.CJK_CONTROL_PROMPTS)
                if outer.always_think:
                    is_off = False
                elif outer.only_effort_none:
                    is_off = req.get("reasoning_effort") == "none"
                else:
                    is_off = (
                        req.get("chat_template_kwargs", {}).get("enable_thinking") is False
                        or req.get("reasoning_effort") in ("none", "off")
                        or req.get("enable_thinking") is False
                    )

                if is_cjk_ctrl:
                    text = "Only English text." if outer.break_cjk_control else "数据库复制以同步方式运行。"
                    resp = _chat_response(content=text, reasoning="" if is_off else "cjk think")
                elif prompt == "Say hello in one sentence.":
                    resp = _chat_response(content="Hello!", reasoning="" if is_off else "thinking")
                else:
                    if outer.inject_han and prompt == gate.PROMPTS["DE"][0][1]:
                        content = "Systemanforderungen und 同步 in Produktion."
                    else:
                        content = "Antwort auf Deutsch ohne fremde Schriftzeichen."
                    resp = _chat_response(content=content, reasoning="" if is_off else "ok")

                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)


class TestEndToEndMockServer(unittest.TestCase):
    def test_main_passes_on_clean_server(self) -> None:
        with _MockServer() as srv, tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "report.json"
            rc = gate.main(
                [
                    "--base-url",
                    srv.base_url,
                    "--languages",
                    "DE,ES",
                    "--conditions",
                    "thinking_on_t0.0,thinking_off_t0.6",
                    "--workers",
                    "2",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["evaluated"], 40)
            self.assertEqual(report["han_contaminated"], 0)
            self.assertEqual(len(report["cjk_controls"]), 4)

    def test_main_fails_on_han_hit(self) -> None:
        with _MockServer(inject_han=True) as srv, tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "report.json"
            rc = gate.main(
                [
                    "--base-url",
                    srv.base_url,
                    "--languages",
                    "DE",
                    "--conditions",
                    "thinking_off_t0.6",
                    "--workers",
                    "2",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 1)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(report["han_contaminated"], 1)

    def test_main_fails_when_cjk_control_breaks(self) -> None:
        with _MockServer(break_cjk_control=True) as srv:
            rc = gate.main(
                [
                    "--base-url",
                    srv.base_url,
                    "--languages",
                    "RU",
                    "--conditions",
                    "thinking_on_t0.0",
                ]
            )
            self.assertEqual(rc, 1)

    def test_run_cjk_controls_preserves_empty_dict_and_explicit_max_tokens(self) -> None:
        with _MockServer() as srv:
            # Explicit empty dict must send NO extra thinking kwargs and honor max_tokens verbatim.
            results = gate.run_cjk_controls(srv.base_url, "mock-qwen4", off_extra={}, max_tokens=64)
            self.assertEqual(len(results), 4)
            self.assertTrue(all(r["status"] == 200 and r["han_detected"] for r in results))
            for req in srv.recorded_requests:
                self.assertNotIn("chat_template_kwargs", req)
                self.assertEqual(req["max_tokens"], 64)

            srv.recorded_requests.clear()
            # off_extra=None retains the default chat_template_kwargs fallback and honors max_tokens.
            results_default = gate.run_cjk_controls(srv.base_url, "mock-qwen4", off_extra=None, max_tokens=96)
            self.assertEqual(len(results_default), 4)
            for req in srv.recorded_requests:
                self.assertEqual(req.get("chat_template_kwargs"), {"enable_thinking": False})
                self.assertEqual(req["max_tokens"], 96)

    def test_main_allow_missing_thinking_off_rejecting_kwargs_passes_cjk_controls(self) -> None:
        with _MockServer(reject_thinking_kwargs=True) as srv, tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "report.json"
            rc = gate.main(
                [
                    "--base-url",
                    srv.base_url,
                    "--languages",
                    "DE",
                    "--conditions",
                    "thinking_on_t0.0",
                    "--allow-missing-thinking-off",
                    "--max-tokens",
                    "512",
                    "--workers",
                    "2",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertIsNone(report["thinking_off_form"])
            cjk_prompts = {p for _, p in gate.CJK_CONTROL_PROMPTS}
            cjk_reqs = [r for r in srv.recorded_requests if r["messages"][0]["content"] in cjk_prompts]
            self.assertEqual(len(cjk_reqs), 4)
            for req in cjk_reqs:
                self.assertNotIn("chat_template_kwargs", req)
                self.assertEqual(req["max_tokens"], 512)

    def test_main_always_thinking_cjk_cap_respects_cli_max_tokens(self) -> None:
        cjk_prompts = {p for _, p in gate.CJK_CONTROL_PROMPTS}
        with _MockServer(always_think=True) as srv:
            rc = gate.main(
                [
                    "--base-url",
                    srv.base_url,
                    "--languages",
                    "DE",
                    "--conditions",
                    "thinking_on_t0.0",
                    "--allow-missing-thinking-off",
                    "--max-tokens",
                    "512",
                    "--workers",
                    "2",
                ]
            )
            self.assertEqual(rc, 0)
            cjk_reqs = [r for r in srv.recorded_requests if r["messages"][0]["content"] in cjk_prompts]
            self.assertEqual(len(cjk_reqs), 4)
            for req in cjk_reqs:
                self.assertEqual(req["max_tokens"], 512)
        with _MockServer(always_think=True) as srv:
            rc = gate.main(
                [
                    "--base-url",
                    srv.base_url,
                    "--languages",
                    "DE",
                    "--conditions",
                    "thinking_on_t0.0",
                    "--allow-missing-thinking-off",
                    "--max-tokens",
                    "2048",
                    "--workers",
                    "2",
                ]
            )
            self.assertEqual(rc, 0)
            cjk_reqs = [r for r in srv.recorded_requests if r["messages"][0]["content"] in cjk_prompts]
            self.assertEqual(len(cjk_reqs), 4)
            for req in cjk_reqs:
                self.assertEqual(req["max_tokens"], 1024)

    def test_probe_thinking_off_selects_reasoning_effort_none(self) -> None:
        with _MockServer(only_effort_none=True) as srv:
            chosen, _ = gate.probe_thinking_off(srv.base_url, "mock-qwen4")
            self.assertIsNotNone(chosen)
            assert chosen is not None
            self.assertEqual(chosen[0], "reasoning_effort=none")
            self.assertEqual(chosen[1], {"reasoning_effort": "none"})


if __name__ == "__main__":
    unittest.main()
