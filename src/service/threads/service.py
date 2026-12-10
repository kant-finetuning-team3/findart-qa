"""익명 세션 스레드·턴 조회, 소유권 검증, 고아 턴 정리, 온디맨드 진단 및 삭제 도메인 서비스."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from src.service.chat.schemas import ChatDiagnostics
from src.service.threads.repository import ThreadAccessDeniedError, ThreadRepository
from src.service.threads.schemas import (
    ThreadDiagnosticsResponse,
    ThreadListResponse,
    ThreadResponse,
    ThreadSummaryRecord,
)

logger = logging.getLogger(__name__)


class ThreadService:
    """ThreadRepository 위에서 스레드 조회·소유권 검증·진단 검증·삭제를 수행하는 도메인 서비스."""

    def __init__(self, thread_repo: ThreadRepository) -> None:
        self._thread_repo = thread_repo

    def list_threads(self, owner_token_hash: str) -> ThreadListResponse:
        """세션 해시가 소유한 스레드 경량 요약 목록을 SQLite에서 조회한다."""
        items = self._thread_repo.list_threads(owner_token_hash)
        return ThreadListResponse(
            threads=[ThreadSummaryRecord.model_validate(item) for item in items]
        )

    def get_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
        active_run_ids: Iterable[str] | None = None,
    ) -> ThreadResponse | None:
        """세션 소유권을 검증하고 필요 시 고아 running 턴을 정리한 뒤 스레드 상태를 조회한다."""
        if owner_token_hash is not None and not self._thread_repo.is_thread_owned_by(
            thread_id,
            owner_token_hash,
        ):
            return None
        if active_run_ids is not None:
            self._thread_repo.reconcile_orphaned_running_turns(thread_id, active_run_ids)
        data = self._thread_repo.get_thread(thread_id, owner_token_hash=owner_token_hash)
        if data is None:
            return None
        return ThreadResponse.model_validate(data)

    def get_thread_diagnostics(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> ThreadDiagnosticsResponse | None:
        """SQLite에서 지정 스레드의 trace_id별 진단 정보를 소유권 확인 후 안전하게 반환한다."""
        data = self._thread_repo.get_thread_diagnostics(
            thread_id,
            owner_token_hash=owner_token_hash,
        )
        if data is None:
            return None
        validated: dict[str, ChatDiagnostics] = {}
        raw_map = data.get("diagnostics_by_trace") or {}
        if isinstance(raw_map, dict):
            for trace_key, raw_diag in raw_map.items():
                try:
                    validated[str(trace_key)] = ChatDiagnostics.model_validate(raw_diag)
                except Exception as exc:
                    logger.warning(
                        "저장된 턴 진단 검증 실패로 항목을 건너뜁니다 (thread_id=%s, trace_id=%s): %s",
                        thread_id,
                        trace_key,
                        exc,
                    )
        return ThreadDiagnosticsResponse(
            thread_id=str(data["thread_id"]),
            diagnostics_by_trace=validated,
            updated_at=str(data["updated_at"]),
            expires_at=str(data["expires_at"]),
        )

    def delete_thread(
        self,
        thread_id: str,
        *,
        owner_token_hash: str | None = None,
    ) -> bool:
        """SQLite에서 소유권이 일치하는 지정 스레드를 삭제한다."""
        return self._thread_repo.delete_thread(thread_id, owner_token_hash=owner_token_hash)

    def is_owned_by(self, thread_id: str, owner_token_hash: str) -> bool:
        """만료되지 않은 지정 스레드가 주어진 세션 해시 소유인지 확인한다."""
        return self._thread_repo.is_thread_owned_by(thread_id, owner_token_hash)

    def start_turn(
        self,
        thread_id: str,
        *,
        owner_token_hash: str,
        question: str,
        turn_id: str | None = None,
        retry_turn_id: str | None = None,
        run_id: str | None = None,
        profile: str = "adaptive_crag",
        trace_id: str = "",
        is_running: bool = True,
        title: str | None = None,
    ) -> dict[str, Any]:
        """신규 실행 중 턴 생성 또는 retry_turn_id 제자리 UPSERT를 수행한다."""
        return self._thread_repo.start_turn(
            thread_id,
            owner_token_hash=owner_token_hash,
            question=question,
            turn_id=turn_id,
            retry_turn_id=retry_turn_id,
            run_id=run_id,
            profile=profile,
            trace_id=trace_id,
            is_running=is_running,
            title=title,
        )

    def assert_write_access(
        self,
        thread_id: str | None,
        owner_token_hash: str | None,
    ) -> None:
        """기존 thread_id 이어쓰기 시 소유권을 선검증해 타 세션·무쿠키 접근에 ThreadAccessDeniedError를 발생시킨다."""
        if not thread_id:
            return
        if not self._thread_repo.thread_exists(thread_id):
            return
        if owner_token_hash is None or not self._thread_repo.is_thread_owned_by(
            thread_id,
            owner_token_hash,
        ):
            raise ThreadAccessDeniedError("대화 스레드를 찾을 수 없습니다.")


__all__ = ["ThreadService"]
