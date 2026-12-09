"""Fail-open 중첩 Langfuse 트레이서, 딥링크 생성기 및 피드백 점수 연동 모듈."""

from __future__ import annotations

import hashlib
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import TracebackType
from typing import Any, Self

from src.service.config import ServiceSettings
from src.service.masking import mask_pii, mask_pii_payload

logger = logging.getLogger(__name__)

# FinDart 서비스 표준 6단계 관측(Observation) 유형 매핑
STAGE_OBSERVATION_TYPES: dict[str, str] = {
    "route_and_rewrite": "span",
    "luna_stage_a": "generation",
    "retrieve": "retriever",
    "crag_prune_and_assemble": "span",
    "luna_stage_b": "generation",
    "answer_14b": "generation",
}


def deterministic_trace_id(seed: str) -> str:
    """Langfuse v5 규격(32자리 소문자 hex)과 동일한 결정적 trace_id를 생성한다."""
    return hashlib.sha256(seed.encode("utf-8")).digest()[:16].hex()


def _random_trace_id() -> str:
    """무작위 32자리 소문자 hex trace_id를 생성한다."""
    return uuid.uuid4().hex


def _propagate_session_context(
    *,
    session_id: str,
    trace_name: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Langfuse v5 propagate_attributes 컨텍스트를 fail-open으로 반환한다."""
    try:
        from langfuse import propagate_attributes

        kwargs: dict[str, Any] = {"session_id": session_id}
        if trace_name is not None:
            kwargs["trace_name"] = trace_name
        if tags:
            kwargs["tags"] = tags
        if metadata:
            kwargs["metadata"] = mask_pii_payload(metadata)
        return propagate_attributes(**kwargs)
    except Exception:  # noqa: BLE001
        return nullcontext()


class SpanHandle:
    """개별 자식 span/generation 업데이트를 fail-open으로 감싸는 핸들."""

    def __init__(self, raw_span: Any | None) -> None:
        self._raw = raw_span
        self._ended = False

    def update(
        self,
        *,
        output: Any | None = None,
        metadata: dict[str, Any] | None = None,
        usage_details: dict[str, int] | None = None,
        model: str | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        """자식 span에 PII 마스킹된 출력·메타데이터·사용량을 안전하게 기록한다."""
        if self._raw is None:
            return
        kwargs: dict[str, Any] = {}
        if output is not None:
            kwargs["output"] = mask_pii_payload(output)
        if metadata is not None:
            kwargs["metadata"] = mask_pii_payload(metadata)
        if usage_details is not None:
            kwargs["usage_details"] = dict(usage_details)
        if model is not None:
            kwargs["model"] = model
        if level is not None:
            kwargs["level"] = level
        if status_message is not None:
            kwargs["status_message"] = mask_pii(status_message)
        if not kwargs:
            return
        try:
            self._raw.update(**kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse span update 무시(fail-open): %s", exc)

    def end(self) -> None:
        """자식 span을 중복 없이 안전하게 종료한다."""
        if self._raw is None or self._ended:
            return
        self._ended = True
        try:
            self._raw.end()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse span end 무시(fail-open): %s", exc)


class TurnTraceHandle:
    """단일 채팅 턴의 루트 Trace와 6단계 중첩 span/generation을 관리하는 핸들."""

    def __init__(
        self,
        *,
        tracer: ServiceTracer,
        trace_id: str,
        thread_id: str,
        langfuse_trace_url: str | None,
        root_span: Any | None,
    ) -> None:
        self._tracer = tracer
        self.trace_id = trace_id
        self.thread_id = thread_id
        self.langfuse_trace_url = langfuse_trace_url
        self._root_span = root_span
        self._finished = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if not self._finished:
            if exc is not None:
                self.finish(
                    status="model_call_failed",
                    level="ERROR",
                    status_message=str(exc),
                )
            else:
                self.finish()

    @contextmanager
    def span(
        self,
        name: str,
        *,
        as_type: str | None = None,
        input: Any | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Iterator[SpanHandle]:
        """루트 Trace 하위에 중첩 span/generation을 열고 종료 시 자동 닫는다."""
        obs_type = as_type or STAGE_OBSERVATION_TYPES.get(name, "span")
        raw_child: Any | None = None
        if self._root_span is not None:
            kwargs: dict[str, Any] = {"name": name, "as_type": obs_type}
            if input is not None:
                kwargs["input"] = mask_pii_payload(input)
            if metadata is not None:
                kwargs["metadata"] = mask_pii_payload(metadata)
            if model is not None:
                kwargs["model"] = model
            try:
                with _propagate_session_context(session_id=self.thread_id):
                    raw_child = self._root_span.start_observation(**kwargs)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse child span 시작 무시(fail-open): %s", exc)
                raw_child = None

        handle = SpanHandle(raw_child)
        try:
            yield handle
        except Exception as exc:
            handle.update(level="ERROR", status_message=str(exc))
            raise
        finally:
            handle.end()

    def record_stage(
        self,
        name: str,
        *,
        as_type: str | None = None,
        input: Any | None = None,
        output: Any | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        usage_details: dict[str, int] | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        """이미 완료된 단계(예: to_thread RAG 결과)를 단일 호출로 중첩 기록한다."""
        with self.span(
            name,
            as_type=as_type,
            input=input,
            metadata=metadata,
            model=model,
        ) as sp:
            sp.update(
                output=output,
                usage_details=usage_details,
                level=level,
                status_message=status_message,
            )

    def finish(
        self,
        *,
        output: Any | None = None,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        """루트 Trace를 최종 상태·출력으로 갱신하고 종료·flush한다."""
        if self._finished:
            return
        self._finished = True
        if self._root_span is None:
            return

        update_kwargs: dict[str, Any] = {}
        if output is not None:
            update_kwargs["output"] = mask_pii_payload(output)
        merged_meta = dict(metadata or {})
        if status is not None:
            merged_meta["status"] = status
        if merged_meta:
            update_kwargs["metadata"] = mask_pii_payload(merged_meta)
        if level is not None:
            update_kwargs["level"] = level
        if status_message is not None:
            update_kwargs["status_message"] = mask_pii(status_message)

        try:
            if update_kwargs:
                self._root_span.update(**update_kwargs)
            self._root_span.end()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse root span 종료 무시(fail-open): %s", exc)
        self._tracer.flush()


class ServiceTracer:
    """Langfuse 미설정·장애 시에도 절대 예외를 전파하지 않는 서비스 트레이서."""

    def __init__(
        self,
        settings: ServiceSettings,
        *,
        client: Any | None = None,
    ) -> None:
        self._settings = settings
        self._host = settings.langfuse_host.rstrip("/") if settings.langfuse_host else None
        self._project_id = settings.langfuse_project_id
        self._client: Any | None = client

        if self._client is None and settings.langfuse_configured:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.secrets.get_langfuse_public_key(),
                    secret_key=settings.secrets.get_langfuse_secret_key(),
                    host=self._host,
                    environment=settings.langfuse_environment,
                    release=settings.langfuse_release,
                    mask=lambda data: mask_pii_payload(data),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse 클라이언트 초기화 실패(fail-open 전환): %s", exc)
                self._client = None

    @property
    def enabled(self) -> bool:
        """활성 Langfuse 클라이언트가 연결되어 있는지 반환한다."""
        return self._client is not None

    def langfuse_trace_url(self, trace_id: str) -> str | None:
        """Langfuse UI에서 해당 trace_id를 바로 여는 딥링크 URL을 생성한다."""
        if not trace_id:
            return None
        if self._host and self._project_id:
            return f"{self._host}/project/{self._project_id}/traces/{trace_id}"
        if self._client is not None and hasattr(self._client, "get_trace_url"):
            try:
                url = self._client.get_trace_url(trace_id=trace_id)
                if isinstance(url, str) and url.strip():
                    return url.strip()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse get_trace_url 무시(fail-open): %s", exc)
        if self._host:
            return f"{self._host}/trace/{trace_id}"
        return None

    def start_turn_trace(
        self,
        *,
        thread_id: str,
        question: str,
        profile: str,
        trace_seed: str | None = None,
        metadata: dict[str, Any] | None = None,
        trace_name: str = "findart-chat",
    ) -> TurnTraceHandle:
        """단일 턴 요청에 대한 루트 Trace(session_id=thread_id)를 시작한다."""
        trace_id = (
            deterministic_trace_id(trace_seed)
            if trace_seed
            else _random_trace_id()
        )
        trace_url = self.langfuse_trace_url(trace_id)
        root_span: Any | None = None

        if self._client is not None:
            merged_meta = dict(metadata or {})
            merged_meta.setdefault("profile", profile)
            merged_meta.setdefault("thread_id", thread_id)
            masked_input = mask_pii_payload({"question": question, "profile": profile})
            masked_meta = mask_pii_payload(merged_meta)
            try:
                with _propagate_session_context(
                    session_id=thread_id,
                    trace_name=trace_name,
                    tags=[profile],
                    metadata=masked_meta,
                ):
                    root_span = self._client.start_observation(
                        trace_context={"trace_id": trace_id},
                        name=trace_name,
                        as_type="span",
                        input=masked_input,
                        metadata=masked_meta,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Langfuse 루트 trace 시작 무시(fail-open): %s", exc)
                root_span = None

        return TurnTraceHandle(
            tracer=self,
            trace_id=trace_id,
            thread_id=thread_id,
            langfuse_trace_url=trace_url,
            root_span=root_span,
        )

    def record_feedback(
        self,
        *,
        trace_id: str,
        rating: str,
        comment: str | None = None,
        thread_id: str | None = None,
        score_name: str = "user_feedback",
    ) -> bool:
        """사용자 👍/👎 피드백을 PII 스크러빙 후 Langfuse score로 전송한다."""
        if self._client is None:
            return False
        numeric_value = 1.0 if rating == "up" else 0.0
        scrubbed_comment = mask_pii(comment) if comment is not None else None
        meta = mask_pii_payload({"rating": rating, "thread_id": thread_id})
        try:
            self._client.create_score(
                trace_id=trace_id,
                name=score_name,
                value=numeric_value,
                data_type="NUMERIC",
                comment=scrubbed_comment,
                metadata=meta,
            )
            self.flush()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse 피드백 score 전송 무시(fail-open): %s", exc)
            return False

    def flush(self) -> None:
        """버퍼링된 Langfuse 이벤트를 fail-open으로 전송한다."""
        if self._client is None:
            return
        try:
            self._client.flush()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse flush 무시(fail-open): %s", exc)

    def shutdown(self) -> None:
        """애플리케이션 종료 시 Langfuse 클라이언트를 안전하게 정리한다."""
        if self._client is None:
            return
        try:
            self._client.flush()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse shutdown flush 무시(fail-open): %s", exc)
        try:
            if hasattr(self._client, "shutdown"):
                self._client.shutdown()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse shutdown 무시(fail-open): %s", exc)
