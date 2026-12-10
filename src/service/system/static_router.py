"""정적 Vite SPA 자산·폴백 서빙 및 로컬 개발 루트 안내 라우터 빌더 모듈."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from src.service.config import ServiceSettings

RESERVED_SPA_PREFIXES = ("api", "docs", "redoc", "openapi.json")


def resolve_safe_file(base_dir: Path, relative_path: str) -> Path | None:
    """경로 순회 공격을 차단하며 base_dir 내부의 실제 파일 경로만 반환한다."""
    cleaned = relative_path.lstrip("/")
    if not cleaned:
        return None
    parts = Path(cleaned).parts
    if any(part in {"", ".", ".."} for part in parts):
        return None
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / cleaned).resolve()
    if not candidate.is_relative_to(base_resolved):
        return None
    if not candidate.is_file():
        return None
    return candidate


def is_reserved_path(path_value: str) -> bool:
    """SPA 폴백으로 가로채면 안 되는 API·문서 경로인지 검사한다."""
    normalized = path_value.strip("/")
    if not normalized:
        return False
    first_segment = normalized.split("/", 1)[0]
    return first_segment in RESERVED_SPA_PREFIXES


def build_static_router(settings: ServiceSettings) -> APIRouter | None:
    """serve_static 설정과 빌드 디렉터리 존재 여부에 따라 SPA 또는 로컬 개발 안내 라우터를 생성한다."""
    static_dir = Path(settings.static_dir)
    index_html = static_dir / "index.html"
    assets_dir = static_dir / "assets"

    if settings.serve_static and static_dir.is_dir() and index_html.is_file():
        router = APIRouter(include_in_schema=False)

        @router.get("/assets/{asset_path:path}")
        async def serve_static_asset(asset_path: str) -> FileResponse:
            """Vite 빌드 해시 자산을 장기 immutable 캐시 헤더와 함께 서빙한다."""
            target = resolve_safe_file(assets_dir, asset_path)
            if target is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="정적 자산을 찾을 수 없습니다.",
                )
            return FileResponse(
                target,
                headers={"Cache-Control": "public, max-age=31536000, immutable"},
            )

        @router.get("/{full_path:path}")
        async def serve_spa(full_path: str) -> FileResponse:
            """정적 파일 또는 SPA 진입점(index.html)을 서빙하되 API·문서 예약 경로는 404로 차단한다."""
            if is_reserved_path(full_path):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="요청한 경로를 찾을 수 없습니다.",
                )
            if full_path:
                static_file = resolve_safe_file(static_dir, full_path)
                if static_file is not None:
                    return FileResponse(
                        static_file,
                        headers={"Cache-Control": "public, max-age=3600"},
                    )
            return FileResponse(
                index_html,
                headers={"Cache-Control": "no-cache"},
            )

        return router

    if not settings.serve_static:
        router = APIRouter(include_in_schema=False)

        @router.get("/")
        async def api_dev_root() -> dict[str, Any]:
            """정적 SPA 서빙이 비활성화된 로컬 개발 모드에서 API·프론트엔드 접속 주소를 안내한다."""
            return {
                "service": "findart-qa-api",
                "env": settings.env_name,
                "serve_static": False,
                "frontend_dev_url": "http://127.0.0.1:5173",
                "docs_url": "/docs" if settings.docs_enabled else None,
                "health_url": "/api/health/ready",
            }

        return router

    return None


__all__ = [
    "RESERVED_SPA_PREFIXES",
    "build_static_router",
    "is_reserved_path",
    "resolve_safe_file",
]
