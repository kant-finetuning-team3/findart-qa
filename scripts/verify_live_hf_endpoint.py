"""실제 Hugging Face vLLM 14B 엔드포인트 4대 동작(모델 탐색·p0lock·postthink_b512g·8192 클램핑) 검증 CLI."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values

from src.service.config import (
    CANONICAL_SECRET_KEYS,
    ConfigValidationError,
    ServiceSettings,
)
from src.service.llm_client import OpenAICompatTutorLLM, build_tutor_llm

_SYSTEM_PROMPT = (
    "당신은 한국 기업 공시 분석 도우미입니다. "
    "제공된 공시 지문만 근거로 삼아 수치와 단위를 정확히 답변하세요."
)
_SAMPLE_CONTEXT = (
    "문서 제목: HMM | 분기보고서\n"
    "| 부문 | 당기 매출액(백만원) | 전기 매출액(백만원) |\n"
    "| --- | ---: | ---: |\n"
    "| 컨테이너 | 10,147,727 | 7,044,820 |\n"
    "| 벌크 | 1,210,330 | 1,105,400 |\n"
)
_SAMPLE_QUESTION = "HMM의 당기 컨테이너 부문 매출액은 얼마인가요?"


def _sanitize_endpoint_host(base_url: str) -> str:
    """엔드포인트 URL에서 토큰·쿼리를 제거하고 scheme+host(+port)만 반환한다."""
    parsed = urlparse(base_url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return "(invalid-url)"


def _scrub_secrets(text: str, secrets: list[str]) -> str:
    """출력 문자열에 비밀 토큰이 우연히 포함되지 않도록 모두 마스킹한다."""
    cleaned = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _collect_secret_values(
    api_key: str | None,
    env_map: dict[str, str] | None = None,
) -> list[str]:
    """환경변수와 설정에서 마스킹 대상 비밀 키 목록을 수집한다."""
    candidates: list[str] = []
    if api_key:
        candidates.append(api_key)
    source = env_map if env_map is not None else os.environ
    for env_key in CANONICAL_SECRET_KEYS:
        val = str(source.get(env_key, "")).strip()
        if val:
            candidates.append(val)
    return list(dict.fromkeys(candidates))


def _build_near_8192_messages() -> list[dict[str, str]]:
    """8192 컨텍스트 한계 근처의 긴 공시 입력을 구성해 max_tokens 자동 클램핑을 유도한다."""
    filler_line = (
        "HMM 분기보고서 연결 재무제표 주석: 컨테이너 운송 부문 운임 수익 및 "
        "선박 운항 원가 내역(단위: 백만원) 10,147,727 / 7,044,820 / 1,210,330.\n"
    )
    # 한국어/숫자 기준 약 7,300~7,600 토큰 규모로 패딩해 max_tokens=1024 요청 시 8192 초과를 유도한다.
    repeated = filler_line * 185
    user_text = (
        f"[공시 지문]\n{_SAMPLE_CONTEXT}\n[추가 참고 주석]\n{repeated}\n"
        f"[질문]\n{_SAMPLE_QUESTION}"
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


class _LocalMockVLLMServer:
    """--mock-local 단독 검증용 로컬 Multi-LoRA + 8192 클램핑 모의 HTTP 서버."""

    def __init__(self, *, models: list[str] | None = None) -> None:
        self.models = models or ["qwen3-14b-base", "v14_a1_postthink_dual"]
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
                        "id": f"chatcmpl-mock-{idx}",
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
                    self.wfile.write(
                        f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode()
                    )
                    self.wfile.flush()
                usage_frame = {
                    "id": "chatcmpl-mock-usage",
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
                                {"id": mid, "object": "model", "owned_by": "mock"}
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
                model_name = str(body.get("model", "unknown"))
                messages = body.get("messages") or []
                total_chars = sum(len(str(m.get("content", ""))) for m in messages)
                req_max_tokens = int(body.get("max_tokens") or 1024)

                # 긴 입력에서 vLLM 8192 HTTP 400 응답을 실제 토큰 합산 기준으로 모사한다.
                if total_chars >= 8000 and (7500 + req_max_tokens) > 8192:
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

                if model_name == "qwen3-14b-base" and body.get("stop") == ["</think>"]:
                    self._send_sse(
                        model=model_name,
                        chunks=[
                            {"role": "assistant", "content": "<think>\n컨테이너 당기 매출 10,147,727백만원 확인."},
                        ],
                        usage={
                            "prompt_tokens": 180,
                            "completion_tokens": 20,
                            "total_tokens": 200,
                        },
                    )
                    return

                self._send_sse(
                    model=model_name,
                    chunks=[
                        {"role": "assistant", "content": "HMM의 당기 컨테이너 매출액은 10,147,727백만원입니다."},
                    ],
                    usage={
                        "prompt_tokens": 7500 if total_chars >= 8000 else 160,
                        "completion_tokens": 22,
                        "total_tokens": 7522 if total_chars >= 8000 else 182,
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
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


@dataclass
class CheckResult:
    """단일 엔드포인트 검증 항목 결과."""

    name: str
    ok: bool
    latency_ms: float
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """JSON 직렬화용 딕셔너리를 반환한다."""
        return {
            "name": self.name,
            "ok": self.ok,
            "latency_ms": round(self.latency_ms, 1),
            "details": self.details,
        }


async def _consume_stream(
    client: OpenAICompatTutorLLM,
    messages: list[dict[str, str]],
    *,
    thinking_mode: str,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """스트림을 끝까지 소비하고 답변·추론·사용량·메타데이터를 집계한다."""
    answer_parts: list[str] = []
    thinking_parts: list[str] = []
    statuses: list[str] = []
    usage: dict[str, int] = {}
    meta: dict[str, Any] = {}
    delta_chunks = 0

    async for chunk in client.stream_chat(
        messages,
        max_tokens=max_tokens,
        thinking_mode=thinking_mode,  # type: ignore[arg-type]
    ):
        if chunk.kind == "delta" and chunk.text:
            answer_parts.append(chunk.text)
            delta_chunks += 1
        elif chunk.kind == "thinking_delta" and chunk.text:
            thinking_parts.append(chunk.text)
        elif chunk.kind == "status" and chunk.status:
            statuses.append(chunk.status)
        elif chunk.kind == "usage" and chunk.usage:
            usage = dict(chunk.usage)
        elif chunk.kind == "meta" and chunk.metadata:
            meta.update(chunk.metadata)

    answer = "".join(answer_parts).strip()
    thinking = "".join(thinking_parts).strip()
    think_leaked = ("<think>" in answer) or ("</think>" in answer)
    return {
        "answer_len": len(answer),
        "answer_preview": answer[:80],
        "thinking_len": len(thinking),
        "delta_chunks": delta_chunks,
        "statuses": statuses,
        "usage": usage,
        "meta": meta,
        "think_tag_leaked": think_leaked,
    }


async def run_verification(
    settings: ServiceSettings,
    *,
    secrets: list[str],
) -> dict[str, Any]:
    """설정된 OpenAI 호환 엔드포인트에 대해 4대 검증 항목을 순차 실행한다."""
    built = build_tutor_llm(settings)
    if not isinstance(built, OpenAICompatTutorLLM):
        raise RuntimeError(
            "llm.provider가 openai_compat가 아니어서 OpenAICompatTutorLLM을 생성할 수 없습니다."
        )
    client = built
    checks: list[CheckResult] = []
    short_messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"[공시 지문]\n{_SAMPLE_CONTEXT}\n[질문]\n{_SAMPLE_QUESTION}",
        },
    ]

    try:
        # 1) /v1/models 및 Multi-LoRA 가용성 검증
        t0 = time.perf_counter()
        try:
            discovery = await client.discover_models(force_refresh=True)
            elapsed = (time.perf_counter() - t0) * 1000.0
            ok = bool(discovery.discovery_succeeded and discovery.available_models)
            checks.append(
                CheckResult(
                    name="models_discovery",
                    ok=ok,
                    latency_ms=elapsed,
                    details={
                        "available_models": list(discovery.available_models),
                        "resolved_model": discovery.resolved_model,
                        "base_model": discovery.base_model,
                        "base_model_available": discovery.base_model_available,
                        "error": _scrub_secrets(discovery.error or "", secrets) or None,
                    },
                )
            )
        except Exception as exc:
            checks.append(
                CheckResult(
                    name="models_discovery",
                    ok=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    details={"error": _scrub_secrets(str(exc), secrets)},
                )
            )

        # 2) p0lock 스트리밍 및 사용량 검증
        t0 = time.perf_counter()
        try:
            res = await _consume_stream(client, short_messages, thinking_mode="p0lock")
            elapsed = (time.perf_counter() - t0) * 1000.0
            has_usage = bool(
                (res["usage"].get("total") or res["usage"].get("total_tokens") or 0) > 0
            )
            ok = bool(res["answer_len"] > 0 and not res["think_tag_leaked"] and has_usage)
            checks.append(
                CheckResult(
                    name="p0lock_streaming",
                    ok=ok,
                    latency_ms=elapsed,
                    details={
                        "answer_len": res["answer_len"],
                        "delta_chunks": res["delta_chunks"],
                        "think_tag_leaked": res["think_tag_leaked"],
                        "usage": res["usage"],
                        "effective_thinking_mode": res["meta"].get("effective_thinking_mode"),
                        "cold_start_retries": res["meta"].get("cold_start_retries", 0),
                    },
                )
            )
        except Exception as exc:
            checks.append(
                CheckResult(
                    name="p0lock_streaming",
                    ok=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    details={"error": _scrub_secrets(str(exc), secrets)},
                )
            )

        # 3) postthink_b512g 2-Stage 또는 단일 모델 자동 폴백 스트리밍 검증
        t0 = time.perf_counter()
        try:
            res = await _consume_stream(
                client, short_messages, thinking_mode="postthink_b512g"
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            eff_mode = res["meta"].get("effective_thinking_mode")
            fallback_reason = res["meta"].get("thinking_fallback_reason")
            valid_mode = eff_mode in {"postthink_b512g", "b512g_fallback"}
            ok = bool(
                res["answer_len"] > 0
                and not res["think_tag_leaked"]
                and valid_mode
            )
            checks.append(
                CheckResult(
                    name="postthink_b512g_streaming",
                    ok=ok,
                    latency_ms=elapsed,
                    details={
                        "answer_len": res["answer_len"],
                        "thinking_len": res["thinking_len"],
                        "think_tag_leaked": res["think_tag_leaked"],
                        "effective_thinking_mode": eff_mode,
                        "thinking_fallback_reason": fallback_reason,
                        "usage": res["usage"],
                        "cold_start_retries": res["meta"].get("cold_start_retries", 0),
                    },
                )
            )
        except Exception as exc:
            checks.append(
                CheckResult(
                    name="postthink_b512g_streaming",
                    ok=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    details={"error": _scrub_secrets(str(exc), secrets)},
                )
            )

        # 4) 8192 근접 긴 입력 자동 클램핑 검증
        t0 = time.perf_counter()
        try:
            requested_max_tokens = 1024
            long_messages = _build_near_8192_messages()
            res = await _consume_stream(
                client,
                long_messages,
                thinking_mode="p0lock",
                max_tokens=requested_max_tokens,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            clamped = bool(res["meta"].get("max_tokens_clamped", False))
            effective_max = res["meta"].get("effective_max_tokens")
            # 긴 입력에서 실제로 max_tokens가 축소 클램핑되었는지 명시적으로 확인한다.
            clamp_confirmed = bool(
                clamped
                and isinstance(effective_max, int)
                and 0 < effective_max < requested_max_tokens
            )
            ok = bool(
                res["answer_len"] > 0
                and not res["think_tag_leaked"]
                and clamp_confirmed
            )
            details: dict[str, Any] = {
                "answer_len": res["answer_len"],
                "max_tokens_clamped": clamped,
                "effective_max_tokens": effective_max,
                "usage": res["usage"],
            }
            if not clamp_confirmed:
                details["error"] = (
                    "긴 입력 요청에서 max_tokens 자동 클램핑이 확인되지 않았습니다."
                )
            checks.append(
                CheckResult(
                    name="long_input_8192_clamp",
                    ok=ok,
                    latency_ms=elapsed,
                    details=details,
                )
            )
        except Exception as exc:
            checks.append(
                CheckResult(
                    name="long_input_8192_clamp",
                    ok=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    details={"error": _scrub_secrets(str(exc), secrets)},
                )
            )
    finally:
        await client.close()

    overall_ok = all(item.ok for item in checks)
    return {
        "overall_ok": overall_ok,
        "endpoint_host": _sanitize_endpoint_host(settings.tutor_llm_base_url or ""),
        "checks": [item.to_dict() for item in checks],
    }


def _format_table(report: dict[str, Any]) -> str:
    """검증 결과를 사람이 읽기 쉬운 마크다운 스타일 표로 포맷한다."""
    lines = [
        f"HF 엔드포인트 검증 요약 ({report['endpoint_host']})",
        "-" * 78,
        f"{'점검 항목':<28} | {'결과':<6} | {'지연(ms)':>9} | 핵심 세부정보",
        "-" * 78,
    ]
    for item in report["checks"]:
        status = "PASS" if item["ok"] else "FAIL"
        details = item["details"]
        if item["name"] == "models_discovery":
            summary = (
                f"models={len(details.get('available_models', []))}, "
                f"resolved={details.get('resolved_model')}, "
                f"base_ok={details.get('base_model_available')}"
            )
        elif item["name"] == "p0lock_streaming":
            usage = details.get("usage") or {}
            total_tok = usage.get("total") or usage.get("total_tokens")
            summary = (
                f"chars={details.get('answer_len')}, "
                f"tokens={total_tok}, "
                f"leak={details.get('think_tag_leaked')}"
            )
        elif item["name"] == "postthink_b512g_streaming":
            summary = (
                f"mode={details.get('effective_thinking_mode')}, "
                f"fallback={details.get('thinking_fallback_reason')}, "
                f"leak={details.get('think_tag_leaked')}"
            )
        elif item["name"] == "long_input_8192_clamp":
            summary = (
                f"clamped={details.get('max_tokens_clamped')}, "
                f"eff_max={details.get('effective_max_tokens')}, "
                f"chars={details.get('answer_len')}"
            )
        else:
            summary = str(details.get("error", ""))
        if not item["ok"] and details.get("error"):
            summary = f"error={details['error']}"
        lines.append(
            f"{item['name']:<28} | {status:<6} | {item['latency_ms']:>9.1f} | {summary}"
        )
    lines.append("-" * 78)
    lines.append(f"전체 결과: {'PASS' if report['overall_ok'] else 'FAIL'}")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI 옵션을 파싱한다."""
    parser = argparse.ArgumentParser(
        description="FinDart HF vLLM 14B 엔드포인트 4대 동작(모델 탐색·p0lock·postthink_b512g·8192 클램핑) 검증 CLI"
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI 호환 v1 엔드포인트 URL 덮어쓰기 (미지정 시 configs/service/base.yaml의 llm.base_url 사용)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="추가 로드할 .env 파일 경로 (예: deployment/.env)",
    )
    parser.add_argument(
        "--mock-local",
        action="store_true",
        help="외부 네트워크 없이 로컬 모의 Multi-LoRA vLLM 서버를 띄워 4대 검증을 수행한다.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="주 모델 식별자 덮어쓰기 (미지정 시 configs/service/base.yaml의 llm.model 사용)",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Stage-1 Base 모델 식별자 덮어쓰기 (미지정 시 configs/service/base.yaml의 llm.base_model 사용)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="요청 타임아웃(초) 덮어쓰기 (미지정 시 configs/service/base.yaml의 llm.timeout_sec 사용)",
    )
    return parser.parse_args(argv)


def _load_env_mapping(env_file: Path | None) -> dict[str, str]:
    """선택적 .env 파일과 현재 프로세스 환경변수를 병합한다(프로세스 환경변수 우선)."""
    merged: dict[str, str] = {}
    if env_file is not None:
        if not env_file.exists():
            raise FileNotFoundError(f".env 파일을 찾을 수 없습니다: {env_file}")
        for key, value in dotenv_values(env_file).items():
            if key and value is not None:
                merged[key] = value
    merged.update(os.environ)
    return merged


def main(argv: list[str] | None = None) -> int:
    """CLI 진입점: 4대 검증을 실행하고 표 + JSON 요약을 출력한다."""
    args = _parse_args(argv)
    env_map: dict[str, str] = {}
    secrets: list[str] = []

    try:
        env_map = _load_env_mapping(args.env_file)
        secrets = _collect_secret_values(None, env_map)

        if args.mock_local:
            # --mock-local도 base.yaml의 명시 모델 ID(v14_a1_postthink_dual / qwen3-14b-base)를 그대로 사용한다.
            base_settings = ServiceSettings.load_llm_only(
                env=env_map, require_hf_token=False
            )
            with _LocalMockVLLMServer() as mock_server:
                settings = base_settings.model_copy(
                    update={
                        "tutor_llm_provider": "openai_compat",
                        "tutor_llm_base_url": mock_server.base_url,
                        "tutor_llm_api_key": "mock-local-token",
                        "tutor_llm_model": args.model or base_settings.tutor_llm_model,
                        "tutor_llm_base_model": (
                            args.base_model or base_settings.tutor_llm_base_model
                        ),
                        "tutor_llm_timeout_sec": args.timeout or 30.0,
                    }
                )
                secrets = _collect_secret_values(
                    base_settings.secrets.get_hf_call_token(), env_map
                )
                report = asyncio.run(run_verification(settings, secrets=secrets))
        else:
            # 실엔드포인트 검증은 활성 프로파일과 무관하게 base.yaml + HF_CALL_TOKEN만 요구한다.
            base_settings = ServiceSettings.load_llm_only(
                env=env_map, require_hf_token=True
            )
            updates: dict[str, Any] = {}
            if args.base_url:
                updates["tutor_llm_base_url"] = args.base_url
            if args.model:
                updates["tutor_llm_model"] = args.model
            if args.base_model:
                updates["tutor_llm_base_model"] = args.base_model
            if args.timeout is not None:
                updates["tutor_llm_timeout_sec"] = args.timeout
            settings = (
                base_settings.model_copy(update=updates) if updates else base_settings
            )
            secrets = _collect_secret_values(
                settings.secrets.get_hf_call_token(), env_map
            )
            report = asyncio.run(run_verification(settings, secrets=secrets))
    except (ConfigValidationError, ValueError, FileNotFoundError) as exc:
        safe_msg = _scrub_secrets(str(exc), secrets)
        print(f"오류: {safe_msg}", file=sys.stderr)
        return 1

    table_text = _scrub_secrets(_format_table(report), secrets)
    json_text = _scrub_secrets(
        json.dumps(report, ensure_ascii=False, indent=2), secrets
    )
    print(table_text)
    print()
    print(json_text)
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
