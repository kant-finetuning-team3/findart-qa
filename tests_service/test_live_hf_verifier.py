"""실제 HF 엔드포인트 검증 CLI(scripts/verify_live_hf_endpoint.py) 회귀 테스트."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import threading
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from unittest.mock import patch

from scripts import verify_live_hf_endpoint

ROOT = Path(__file__).resolve().parents[1]
VERIFIER_SCRIPT = ROOT / "scripts" / "verify_live_hf_endpoint.py"
SECRET_TOKEN = "hf_test_secret_token_do_not_leak_987654321"

_STRIPPED_ENV_KEYS = (
    "TUTOR_LLM_API_KEY",
    "SFT_ENDPOINT_TOKEN",
    "HF_TOKEN",
    "FINDART_ENV",
    "HF_CALL_TOKEN",
    "OPENAI_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "DEBUG_PIN",
)


@dataclass(frozen=True)
class _CLIResult:
    """인프로세스/서브프로세스 CLI 실행 결과를 통일해 담는 경량 컨테이너."""

    returncode: int
    stdout: str
    stderr: str


class _MockLiveHFServer:
    """Multi-LoRA 또는 단일 모델 vLLM 8192 엔드포인트를 모사하는 로컬 HTTP 서버."""

    def __init__(self, *, models: list[str], clamp_char_threshold: int = 8000) -> None:
        self.models = list(models)
        self.clamp_char_threshold = clamp_char_threshold
        self.chat_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        """모의 서버의 OpenAI 호환 v1 기본 URL을 반환한다."""
        assert self._server is not None
        host, port = self._server.server_address[:2]
        host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
        return f"http://{host_str}:{port}/v1"

    def __enter__(self) -> Self:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _send_sse(
                self,
                *,
                model: str,
                chunks: list[dict[str, Any]],
                usage: dict[str, int],
            ) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for idx, delta_obj in enumerate(chunks):
                    frame = {
                        "id": f"chatcmpl-live-{idx}",
                        "object": "chat.completion.chunk",
                        "created": 1770000000,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta_obj,
                                "finish_reason": None,
                            }
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()
                usage_frame = {
                    "id": "chatcmpl-live-usage",
                    "object": "chat.completion.chunk",
                    "created": 1770000000,
                    "model": model,
                    "choices": [],
                    "usage": usage,
                }
                self.wfile.write(
                    f"data: {json.dumps(usage_frame, ensure_ascii=False)}\n\n".encode()
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {"id": mid, "object": "model", "owned_by": "hf"}
                                for mid in parent.models
                            ],
                        },
                    )
                    return
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw)
                with parent._lock:
                    parent.chat_requests.append(body)

                model_name = str(body.get("model", "unknown"))
                messages = body.get("messages") or []
                total_chars = sum(len(str(m.get("content", ""))) for m in messages)
                req_max_tokens = int(body.get("max_tokens") or 1024)

                # 긴 입력 + 큰 max_tokens 조합일 때 vLLM 8192 HTTP 400을 실제 합산 기준으로 재현한다.
                if total_chars >= parent.clamp_char_threshold and (7500 + req_max_tokens) > 8192:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "message": (
                                    "This model's maximum context length is 8192 tokens "
                                    "and your request has 7500 input tokens "
                                    f"({req_max_tokens} > 8192 - 7500)."
                                ),
                                "type": "BadRequestError",
                            }
                        },
                    )
                    return

                # Multi-LoRA Stage-2 요청 처리
                if body.get("continue_final_message"):
                    self._send_sse(
                        model=model_name,
                        chunks=[
                            {"role": "assistant", "content": "HMM의 당기 컨테이너 매출액은 "},
                            {"content": "10,147,727백만원입니다."},
                        ],
                        usage={
                            "prompt_tokens": 220,
                            "completion_tokens": 24,
                            "total_tokens": 244,
                        },
                    )
                    return

                # Multi-LoRA Stage-1 요청 처리
                if model_name == "qwen3-14b-base" and body.get("stop") == ["</think>"]:
                    self._send_sse(
                        model=model_name,
                        chunks=[
                            {"role": "assistant", "content": "<thi"},
                            {"content": "nk>\n컨테이너 부문 수치는 10,147,727백만원이다."},
                        ],
                        usage={
                            "prompt_tokens": 180,
                            "completion_tokens": 20,
                            "total_tokens": 200,
                        },
                    )
                    return

                # 단일 모델 thinking 폴백 요청 처리
                chat_kwargs = body.get("chat_template_kwargs") or {}
                if chat_kwargs.get("enable_thinking") is True:
                    self._send_sse(
                        model=model_name,
                        chunks=[
                            {
                                "role": "assistant",
                                "content": "<think>\n단일 모델 추론 확인.\n</think>\n\n",
                            },
                            {"content": "HMM의 당기 컨테이너 매출액은 10,147,727백만원입니다."},
                        ],
                        usage={
                            "prompt_tokens": 210,
                            "completion_tokens": 35,
                            "total_tokens": 245,
                        },
                    )
                    return

                # 기본 직답(p0lock) 또는 클램핑 재시도 응답
                self._send_sse(
                    model=model_name,
                    chunks=[
                        {
                            "role": "assistant",
                            "content": "HMM의 당기 컨테이너 매출액은 10,147,727백만원입니다.",
                        },
                    ],
                    usage={
                        "prompt_tokens": 7500
                        if total_chars >= parent.clamp_char_threshold
                        else 160,
                        "completion_tokens": 22,
                        "total_tokens": 7522 if total_chars >= parent.clamp_char_threshold else 182,
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


def _extract_json_summary(stdout: str) -> dict[str, Any]:
    """CLI 출력에서 마지막 JSON 요약 블록을 파싱한다."""
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise AssertionError(f"JSON 요약을 찾을 수 없습니다:\n{stdout}")
    return json.loads(stdout[start : end + 1])


class LiveHFVerifierTest(unittest.TestCase):
    """실엔드포인트 검증 CLI의 4대 점검, 폴백, 비밀 마스킹 및 --mock-local 스모크를 검증한다."""

    @staticmethod
    def _build_clean_env(
        *,
        extra_env: dict[str, str] | None = None,
        include_hf_token: bool = True,
    ) -> dict[str, str]:
        env = os.environ.copy()
        for key_to_strip in _STRIPPED_ENV_KEYS:
            env.pop(key_to_strip, None)
        if include_hf_token:
            env["HF_CALL_TOKEN"] = SECRET_TOKEN
        if extra_env:
            env.update(extra_env)
        return env

    def _run_verifier(
        self,
        args: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        include_hf_token: bool = True,
    ) -> _CLIResult:
        """검증 CLI main(argv)을 인프로세스로 호출해 stdout/stderr와 종료코드를 수집한다."""
        env = self._build_clean_env(extra_env=extra_env, include_hf_token=include_hf_token)
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            patch.dict(os.environ, env, clear=True),
            contextlib.redirect_stdout(stdout_buf),
            contextlib.redirect_stderr(stderr_buf),
        ):
            returncode = verify_live_hf_endpoint.main(args)
        return _CLIResult(
            returncode=returncode,
            stdout=stdout_buf.getvalue(),
            stderr=stderr_buf.getvalue(),
        )

    def _run_verifier_subprocess(
        self,
        args: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        include_hf_token: bool = True,
    ) -> _CLIResult:
        """실제 CLI 엔트리포인트 스모크용으로 별도 Python 서브프로세스를 실행한다."""
        env = self._build_clean_env(extra_env=extra_env, include_hf_token=include_hf_token)
        proc = subprocess.run(
            [sys.executable, str(VERIFIER_SCRIPT), *args],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return _CLIResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    def test_verifier_multi_lora_server_passes_all_4_checks_without_secret_leak(self) -> None:
        """Multi-LoRA 모의 서버에서 4대 점검이 모두 통과하고 토큰이 출력에 누출되지 않는다."""
        with _MockLiveHFServer(models=["qwen3-14b-base", "v14_a1_postthink_dual"]) as server:
            proc = self._run_verifier(["--base-url", server.base_url])

        self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        combined = proc.stdout + "\n" + proc.stderr
        self.assertNotIn(SECRET_TOKEN, combined)

        report = _extract_json_summary(proc.stdout)
        self.assertTrue(report["overall_ok"])
        checks = {item["name"]: item for item in report["checks"]}
        self.assertEqual(
            set(checks.keys()),
            {
                "models_discovery",
                "p0lock_streaming",
                "postthink_b512g_streaming",
                "long_input_8192_clamp",
            },
        )
        self.assertTrue(all(item["ok"] for item in checks.values()))
        self.assertTrue(checks["models_discovery"]["details"]["base_model_available"])
        self.assertEqual(
            checks["postthink_b512g_streaming"]["details"]["effective_thinking_mode"],
            "postthink_b512g",
        )
        self.assertFalse(checks["postthink_b512g_streaming"]["details"]["think_tag_leaked"])
        self.assertTrue(checks["long_input_8192_clamp"]["details"]["max_tokens_clamped"])

    def test_verifier_single_model_server_falls_back_cleanly_without_secret_leak(self) -> None:
        """단일 모델 서버에서는 postthink_b512g가 b512g_fallback으로 자동 폴백하며 4대 점검을 통과한다."""
        with _MockLiveHFServer(models=["findart-v14-lora"]) as server:
            proc = self._run_verifier(
                ["--base-url", server.base_url, "--model", "findart-v14-lora"]
            )

        self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        combined = proc.stdout + "\n" + proc.stderr
        self.assertNotIn(SECRET_TOKEN, combined)

        report = _extract_json_summary(proc.stdout)
        self.assertTrue(report["overall_ok"])
        checks = {item["name"]: item for item in report["checks"]}
        self.assertFalse(checks["models_discovery"]["details"]["base_model_available"])
        self.assertEqual(
            checks["postthink_b512g_streaming"]["details"]["effective_thinking_mode"],
            "b512g_fallback",
        )
        self.assertEqual(
            checks["postthink_b512g_streaming"]["details"]["thinking_fallback_reason"],
            "base_model_unavailable",
        )
        self.assertFalse(checks["postthink_b512g_streaming"]["details"]["think_tag_leaked"])
        self.assertTrue(checks["long_input_8192_clamp"]["details"]["max_tokens_clamped"])

    def test_verifier_runs_with_only_hf_call_token_even_under_production_env(
        self,
    ) -> None:
        """OPENAI_API_KEY·Langfuse·DEBUG_PIN 없이 HF_CALL_TOKEN만으로(심지어 FINDART_ENV=production에서도) 4대 점검을 통과한다."""
        with _MockLiveHFServer(models=["qwen3-14b-base", "v14_a1_postthink_dual"]) as server:
            proc = self._run_verifier(
                ["--base-url", server.base_url],
                extra_env={"FINDART_ENV": "production"},
            )

        self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertNotIn(SECRET_TOKEN, proc.stdout + "\n" + proc.stderr)
        report = _extract_json_summary(proc.stdout)
        self.assertTrue(report["overall_ok"])
        checks = {item["name"]: item for item in report["checks"]}
        self.assertEqual(
            checks["models_discovery"]["details"]["resolved_model"],
            "v14_a1_postthink_dual",
        )
        self.assertTrue(checks["models_discovery"]["details"]["base_model_available"])

    def test_verifier_exits_cleanly_without_traceback_when_hf_call_token_missing(
        self,
    ) -> None:
        """HF_CALL_TOKEN이 누락되면 파이썬 트레이스백 없이 안내 메시지와 non-zero 종료코드를 반환한다."""
        proc = self._run_verifier(
            ["--base-url", "http://127.0.0.1:1/v1"],
            include_hf_token=False,
        )
        combined = proc.stdout + "\n" + proc.stderr
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("HF_CALL_TOKEN", combined)
        self.assertNotIn("Traceback", combined)

    def test_verifier_mock_local_flag_succeeds_self_contained(self) -> None:
        """--mock-local 옵션은 실제 서브프로세스 실행에서 비밀 키 없이도 4대 점검을 통과한다."""
        proc = self._run_verifier_subprocess(["--mock-local"], include_hf_token=False)
        self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertNotIn(SECRET_TOKEN, proc.stdout + proc.stderr)
        report = _extract_json_summary(proc.stdout)
        self.assertTrue(report["overall_ok"])
        self.assertEqual(len(report["checks"]), 4)
        checks = {item["name"]: item for item in report["checks"]}
        self.assertEqual(
            checks["models_discovery"]["details"]["resolved_model"],
            "v14_a1_postthink_dual",
        )
        self.assertTrue(checks["models_discovery"]["details"]["base_model_available"])

    def test_verifier_fails_when_8192_clamp_is_not_confirmed(self) -> None:
        """긴 입력 요청에서 실제 max_tokens 자동 클램핑이 발생하지 않으면 long_input_8192_clamp 점검이 실패해야 한다."""
        # clamp_char_threshold를 매우 크게 설정해 서버가 400 클램핑을 유도하지 않는 상황을 모사한다.
        with _MockLiveHFServer(
            models=["qwen3-14b-base", "v14_a1_postthink_dual"],
            clamp_char_threshold=10_000_000,
        ) as server:
            proc = self._run_verifier(["--base-url", server.base_url])

        self.assertNotEqual(proc.returncode, 0)
        report = _extract_json_summary(proc.stdout)
        self.assertFalse(report["overall_ok"])
        checks = {item["name"]: item for item in report["checks"]}
        self.assertFalse(checks["long_input_8192_clamp"]["ok"])
        self.assertFalse(checks["long_input_8192_clamp"]["details"]["max_tokens_clamped"])


if __name__ == "__main__":
    unittest.main()
