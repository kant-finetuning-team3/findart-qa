"""FinDart 공시 문서 라이브러리·증분 CRUD·파일 파싱(/api/v1/docs*) 및 DEBUG_PIN 보안 가드 테스트."""

from __future__ import annotations

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.service.app import create_app
from src.service.chat.orchestrator import FinDartChatOrchestrator
from src.service.config import DocumentsFileConfig, ServiceSettings
from src.service.infra.llm import DeterministicMockTutorLLM


def _sample_docs() -> list[dict[str, Any]]:
    """엔드포인트 검증용 합성 Base 공시 문서 3건을 반환한다."""
    hmm_annual = (
        "## 1. 영업실적 요약\n"
        "(단위 : 백만원, %)\n"
        "| 사업부문 | 구분 | 당기 매출액 | 전기 매출액 |\n"
        "| --- | --- | ---: | ---: |\n"
        "| 컨테이너 | 연결 | 10,147,727 | 8,200,000 |\n"
        "| 합계 | | 11,700,224 | 8,400,969 |\n"
    )
    hmm_q3 = (
        "## 1. 3분기 누적 매출 현황\nHMM의 2024년 3분기 누적 벌크 매출액은 980,000백만원이다.\n"
    )
    kia_annual = "## 1. 생산실적\n기아의 2024년 글로벌 총 생산실적은 2,792,385대이다.\n"
    return [
        {
            "document_id": "doc_hmm_1",
            "text": hmm_annual,
            "source_references": [
                {"source_doc_id": 2001, "company": "HMM", "doc_type": "사업보고서"}
            ],
        },
        {
            "document_id": "doc_hmm_q3",
            "text": hmm_q3,
            "source_references": [
                {"source_doc_id": 2002, "company": "HMM", "doc_type": "분기보고서"}
            ],
        },
        {
            "document_id": "doc_kia_2",
            "text": kia_annual,
            "source_references": [
                {"source_doc_id": 3001, "company": "기아", "doc_type": "사업보고서"}
            ],
        },
    ]


def _make_sample_pdf_bytes(page_texts: list[str]) -> bytes:
    """pypdf로 텍스트 추출 가능한 최소 유효 PDF 바이트를 생성한다."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        page[NameObject("/Resources")] = resources
        safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class DocumentStudioEndpointsTests(unittest.TestCase):
    """공시 문서 목록·원문·증분 CRUD·파일 파싱 API 및 DEBUG_PIN 보안 계약을 검증한다."""

    def _build_settings(
        self,
        tmp_dir: Path,
        *,
        documents: DocumentsFileConfig | None = None,
        **overrides: Any,
    ) -> ServiceSettings:
        """격리된 임시 런타임 디렉터리 기반 ServiceSettings를 구성한다."""
        base: dict[str, Any] = {
            "default_profile": "adaptive_crag",
            "tutor_llm_provider": "mock",
            "dense_backend": "none",
            "langfuse_enabled": False,
            "runtime_dir": tmp_dir / "runtime",
            "static_dir": tmp_dir / "nonexistent_dist",
            "docs_enabled": False,
            "daily_chat_limit": 200,
            "rate_limit_per_min": 200,
            "debug_pin_rate_limit_per_min": 5,
            "debug_pin": "pin-2026",
            "require_debug_pin": True,
        }
        if documents is not None:
            base["documents"] = documents
        base.update(overrides)
        return ServiceSettings.load("test", env={}).model_copy(update=base)

    def _build_orchestrator(self, settings: ServiceSettings) -> FinDartChatOrchestrator:
        """합성 공시 3건과 결정론적 모의 튜터 LLM으로 오케스트레이터를 생성한다."""
        return FinDartChatOrchestrator(
            settings,
            docs=_sample_docs(),
            llm_client=DeterministicMockTutorLLM(
                model_version="mock-doc-studio-v1",
                chunk_size=32,
            ),
            use_dense=False,
        )

    def test_public_catalog_list_filters_search_and_pagination(self) -> None:
        """공개 GET /api/v1/docs와 원문 조회는 PIN 없이 필터·검색·페이징과 확장 메타를 반환해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp))
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch)

            with TestClient(app) as client:
                # 1) 기본 공개 목록 조회 (X-Debug-Pin 없이 성공)
                resp = client.get("/api/v1/docs")
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["total"], 3)
                self.assertEqual(len(body["items"]), 3)
                self.assertEqual(body["offset"], 0)
                self.assertEqual(body["limit"], 20)
                self.assertEqual(body["companies"], ["HMM", "기아"])
                self.assertEqual(body["doc_types"], ["분기보고서", "사업보고서"])
                self.assertTrue(body["write_enabled"])
                self.assertTrue(body["auth_required"])
                self.assertEqual(body["index_meta"]["total_docs"], 3)
                self.assertEqual(body["index_meta"]["published_docs"], 3)
                self.assertEqual(body["index_meta"]["base_docs"], 3)
                self.assertEqual(body["index_meta"]["custom_docs"], 0)

                # 2) 발행사·공시유형 복합 필터
                hmm_resp = client.get("/api/v1/docs", params={"company": "HMM"})
                self.assertEqual(hmm_resp.status_code, 200)
                self.assertEqual(hmm_resp.json()["total"], 2)
                self.assertEqual(hmm_resp.json()["companies"], ["HMM", "기아"])

                q3_resp = client.get(
                    "/api/v1/docs",
                    params={"company": "HMM", "doc_type": "분기보고서"},
                )
                self.assertEqual(q3_resp.status_code, 200)
                self.assertEqual(q3_resp.json()["total"], 1)
                self.assertEqual(q3_resp.json()["items"][0]["document_id"], "doc_hmm_q3")

                # 3) 키워드 검색(q)
                q_resp = client.get("/api/v1/docs", params={"q": "생산실적"})
                self.assertEqual(q_resp.status_code, 200)
                self.assertEqual(q_resp.json()["total"], 1)
                self.assertEqual(q_resp.json()["items"][0]["document_id"], "doc_kia_2")

                # 4) 페이지네이션(offset, limit)
                page1 = client.get("/api/v1/docs", params={"offset": 0, "limit": 2}).json()
                page2 = client.get("/api/v1/docs", params={"offset": 2, "limit": 2}).json()
                self.assertEqual(page1["total"], 3)
                self.assertEqual(len(page1["items"]), 2)
                self.assertEqual(len(page2["items"]), 1)
                seen_ids = {item["document_id"] for item in page1["items"] + page2["items"]}
                self.assertEqual(seen_ids, {"doc_hmm_1", "doc_hmm_q3", "doc_kia_2"})

                # 5) 단건 원문 조회 하위 호환 + 확장 메타 필드
                detail = client.get("/api/v1/docs/doc_hmm_1")
                self.assertEqual(detail.status_code, 200)
                d = detail.json()
                self.assertEqual(d["document_id"], "doc_hmm_1")
                self.assertEqual(d["company"], "HMM")
                self.assertEqual(d["doc_type"], "사업보고서")
                self.assertIn("10,147,727", d["text"])
                self.assertEqual(d["status"], "published")
                self.assertEqual(d["version"], 1)
                self.assertIsNone(d["updated_at"])
                self.assertFalse(d["is_custom"])
                self.assertFalse(d["is_modified"])
                self.assertIsInstance(d["summary"], str)

    def test_debug_pin_guard_and_write_enabled_block_unauthorized_writes(self) -> None:
        """모든 문서 쓰기·파싱 API는 X-Debug-Pin 누락·오입력·write_enabled=False를 403으로 차단해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(
                Path(tmp),
                debug_pin="pin-2026",
                debug_pin_rate_limit_per_min=3,
            )
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch)

            with TestClient(app) as client:
                # X-Debug-Pin 누락 시 모든 쓰기·파싱 엔드포인트 403 차단 (서로 다른 IP로 레이트리밋 분리)
                create_payload = {
                    "company": "네오에너지",
                    "doc_type": "수시공시",
                    "title": "신규 공시",
                    "text": "## 요약\n신규 본문입니다.",
                }
                checks = [
                    ("POST", "/api/v1/docs", {"json": create_payload}, "10.0.1.1"),
                    (
                        "PUT",
                        "/api/v1/docs/doc_hmm_1",
                        {"json": {"text": "## 수정\n본문"}},
                        "10.0.1.2",
                    ),
                    (
                        "PATCH",
                        "/api/v1/docs/doc_hmm_1/status",
                        {"json": {"status": "withdrawn"}},
                        "10.0.1.3",
                    ),
                    ("DELETE", "/api/v1/docs/doc_hmm_1", {}, "10.0.1.4"),
                    ("POST", "/api/v1/docs/reset", {}, "10.0.1.5"),
                    (
                        "POST",
                        "/api/v1/docs/parse",
                        {"files": {"file": ("sample.md", b"# title\nbody", "text/markdown")}},
                        "10.0.1.6",
                    ),
                ]
                for method, path, kwargs, ip in checks:
                    resp_missing = client.request(
                        method,
                        path,
                        headers={"X-Forwarded-For": ip},
                        **kwargs,
                    )
                    self.assertEqual(
                        resp_missing.status_code,
                        403,
                        f"{method} {path} 무인증 요청은 403이어야 한다",
                    )

                    resp_wrong = client.request(
                        method,
                        path,
                        headers={"X-Forwarded-For": ip, "X-Debug-Pin": "wrong-pin"},
                        **kwargs,
                    )
                    self.assertEqual(
                        resp_wrong.status_code,
                        403,
                        f"{method} {path} 오입력 PIN 요청은 403이어야 한다",
                    )

                # 동일 IP에서 PIN 오입력 반복 시 debug_pin 레이트리밋(429) 적용 검증
                rl_ip = "10.0.9.9"
                statuses = [
                    client.post(
                        "/api/v1/docs/reset",
                        headers={"X-Forwarded-For": rl_ip, "X-Debug-Pin": "bad"},
                    ).status_code
                    for _ in range(4)
                ]
                self.assertEqual(statuses[:3], [403, 403, 403])
                self.assertEqual(statuses[3], 429)

        # documents.write_enabled=False일 때는 올바른 X-Debug-Pin이어도 403 차단
        with TemporaryDirectory() as tmp:
            settings_ro = self._build_settings(
                Path(tmp),
                debug_pin="pin-2026",
                documents=DocumentsFileConfig(write_enabled=False),
            )
            orch_ro = self._build_orchestrator(settings_ro)
            app_ro = create_app(settings=settings_ro, orchestrator=orch_ro)

            with TestClient(app_ro) as client:
                pin_headers = {"X-Debug-Pin": "pin-2026"}
                self.assertEqual(
                    client.post(
                        "/api/v1/docs",
                        headers=pin_headers,
                        json={
                            "company": "네오에너지",
                            "doc_type": "수시공시",
                            "title": "차단 테스트",
                            "text": "## 요약\n차단되어야 합니다.",
                        },
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    client.post(
                        "/api/v1/docs/parse",
                        headers=pin_headers,
                        files={"file": ("a.txt", b"hello world", "text/plain")},
                    ).status_code,
                    403,
                )

    def test_edit_document_reflected_in_all_three_profiles_and_prevents_stale_slot_state(
        self,
    ) -> None:
        """문서 편집 직후 3개 RAG 프로파일 모두 새 본문을 인용하고 기존 스레드 stale slot_state를 차단해야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp))
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch)
            pin_headers = {"X-Debug-Pin": "pin-2026"}

            with TestClient(app) as client:
                # 1) 편집 전 스레드에서 HMM 질문 실행 -> 원본 10,147,727 인용
                before_resp = client.post(
                    "/api/v1/chat",
                    json={"question": "HMM 컨테이너 당기 매출액은 얼마인가요?"},
                )
                self.assertEqual(before_resp.status_code, 200)
                before_body = before_resp.json()
                thread_id = before_body["thread_id"]
                self.assertTrue(any("10,147,727" in s["excerpt"] for s in before_body["sources"]))

                # 2) doc_hmm_1 본문 수정 (정정매출 99,888,777)
                updated_text = (
                    "## 1. 영업실적 정정 요약\n"
                    "(단위 : 백만원, %)\n"
                    "| 사업부문 | 구분 | 당기 매출액 | 전기 매출액 |\n"
                    "| --- | --- | ---: | ---: |\n"
                    "| 컨테이너 | 연결 | 99,888,777 | 8,200,000 |\n"
                    "| 합계 | | 99,999,000 | 8,400,969 |\n"
                )
                put_resp = client.put(
                    "/api/v1/docs/doc_hmm_1",
                    headers=pin_headers,
                    json={"title": "HMM 사업보고서 정정본", "text": updated_text},
                )
                self.assertEqual(put_resp.status_code, 200)
                mut = put_resp.json()
                self.assertEqual(mut["action"], "updated")
                self.assertEqual(mut["document_id"], "doc_hmm_1")
                self.assertEqual(mut["document"]["version"], 2)
                self.assertTrue(mut["document"]["is_modified"])
                self.assertFalse(mut["document"]["is_custom"])
                self.assertGreaterEqual(mut["index_meta"]["corpus_rev"], 1)

                # 단건 원문 조회에 Overlay 본문 즉시 반영 확인
                doc_detail = client.get("/api/v1/docs/doc_hmm_1").json()
                self.assertIn("99,888,777", doc_detail["text"])
                self.assertEqual(doc_detail["title"], "HMM 사업보고서 정정본")

                # 3) 3개 프로파일 모두에서 수정된 수치 즉시 검색·인용 검증
                for profile in ("adaptive_crag", "hybrid_no_luna", "bm25_top3"):
                    chat_resp = client.post(
                        "/api/v1/chat",
                        headers=pin_headers,
                        json={
                            "question": "HMM 컨테이너 당기 매출액은 얼마인가요?",
                            "profile": profile,
                        },
                    )
                    self.assertEqual(chat_resp.status_code, 200)
                    chat_body = chat_resp.json()
                    self.assertEqual(chat_body["status"], "sufficient")
                    excerpts = "\n".join(s["excerpt"] for s in chat_body["sources"])
                    self.assertIn(
                        "99,888,777",
                        excerpts,
                        f"{profile} 프로파일에 수정된 매출액이 즉시 반영되어야 한다",
                    )
                    self.assertNotIn("10,147,727", excerpts)

                # 4) 기존 스레드에서 재표시 요청 시 편집 전 stale last_contexts(10,147,727)를 절대 인용하지 않아야 한다.
                redisplay_resp = client.post(
                    "/api/v1/chat",
                    json={
                        "thread_id": thread_id,
                        "question": "방금 답을 표로 다시 보여줘",
                    },
                )
                self.assertEqual(redisplay_resp.status_code, 200)
                redisplay_body = redisplay_resp.json()
                stale_excerpts = "\n".join(s["excerpt"] for s in redisplay_body["sources"])
                self.assertNotIn("10,147,727", stale_excerpts)
                self.assertNotIn("10,147,727", redisplay_body["answer"])

    def test_withdrawn_document_excluded_from_search_and_companies_then_republished(self) -> None:
        """withdrawn 문서는 공개 목록·발행사·3프로파일 검색에서 제외되고 재게시 시 복원되어야 한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp))
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch)
            pin_headers = {"X-Debug-Pin": "pin-2026"}

            with TestClient(app) as client:
                # 1) 기아 공시 사용 중단 처리
                patch_resp = client.patch(
                    "/api/v1/docs/doc_kia_2/status",
                    headers=pin_headers,
                    json={"status": "withdrawn"},
                )
                self.assertEqual(patch_resp.status_code, 200)
                self.assertEqual(patch_resp.json()["action"], "status_changed")
                self.assertEqual(patch_resp.json()["document"]["status"], "withdrawn")
                self.assertEqual(patch_resp.json()["index_meta"]["withdrawn_docs"], 1)
                self.assertEqual(patch_resp.json()["index_meta"]["published_docs"], 2)

                # 공개 목록(기본 published)에서는 제외, status=withdrawn/all에서는 조회 가능
                pub_list = client.get("/api/v1/docs").json()
                self.assertEqual(pub_list["total"], 2)
                self.assertNotIn("doc_kia_2", [i["document_id"] for i in pub_list["items"]])

                wd_list = client.get("/api/v1/docs", params={"status": "withdrawn"}).json()
                self.assertEqual(wd_list["total"], 1)
                self.assertEqual(wd_list["items"][0]["document_id"], "doc_kia_2")

                all_list = client.get("/api/v1/docs", params={"status": "all"}).json()
                self.assertEqual(all_list["total"], 3)

                # 단건 원문 조회는 withdrawn 상태도 열람 가능하되 상태 명시
                detail = client.get("/api/v1/docs/doc_kia_2").json()
                self.assertEqual(detail["status"], "withdrawn")

                # 발행사 요약(GET /api/v1/companies)은 활성 published 문서만 집계
                companies = client.get("/api/v1/companies").json()
                self.assertEqual(companies["total_documents"], 2)
                self.assertEqual([c["company"] for c in companies["companies"]], ["HMM"])

                # 3프로파일 검색에서 withdrawn 문서(doc_kia_2) 제외
                for profile in ("adaptive_crag", "hybrid_no_luna", "bm25_top3"):
                    chat_resp = client.post(
                        "/api/v1/chat",
                        headers=pin_headers,
                        json={
                            "question": "기아 2024년 글로벌 총 생산실적은 몇 대인가요?",
                            "profile": profile,
                        },
                    )
                    self.assertEqual(chat_resp.status_code, 200)
                    source_ids = [s["document_id"] for s in chat_resp.json()["sources"]]
                    self.assertNotIn("doc_kia_2", source_ids)

                # 2) 재게시(published) 복원
                repub_resp = client.patch(
                    "/api/v1/docs/doc_kia_2/status",
                    headers=pin_headers,
                    json={"status": "published"},
                )
                self.assertEqual(repub_resp.status_code, 200)
                self.assertEqual(repub_resp.json()["document"]["status"], "published")
                self.assertEqual(repub_resp.json()["index_meta"]["published_docs"], 3)

                companies_after = client.get("/api/v1/companies").json()
                self.assertEqual(companies_after["total_documents"], 3)
                self.assertIn("기아", [c["company"] for c in companies_after["companies"]])

                for profile in ("adaptive_crag", "hybrid_no_luna", "bm25_top3"):
                    chat_after = client.post(
                        "/api/v1/chat",
                        headers=pin_headers,
                        json={
                            "question": "기아 2024년 글로벌 총 생산실적은 몇 대인가요?",
                            "profile": profile,
                        },
                    )
                    self.assertEqual(chat_after.status_code, 200)
                    source_ids = [s["document_id"] for s in chat_after.json()["sources"]]
                    self.assertIn("doc_kia_2", source_ids)

    def test_custom_doc_30_limit_delete_restore_and_reset(self) -> None:
        """신규 30건 상한 400 차단, 단건 삭제/원본 복원 및 전체 reset 원복을 검증한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(Path(tmp))
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch)
            pin_headers = {"X-Debug-Pin": "pin-2026"}

            with TestClient(app) as client:
                # 1) 수정되지 않은 기본 공시 삭제 시도는 400
                self.assertEqual(
                    client.delete("/api/v1/docs/doc_hmm_1", headers=pin_headers).status_code,
                    400,
                )

                # 2) 기본 공시 수정 후 단건 DELETE -> 원본 복원(restored)
                client.put(
                    "/api/v1/docs/doc_hmm_1",
                    headers=pin_headers,
                    json={"text": "## 정정본\n임시 수정 본문"},
                )
                restore_resp = client.delete("/api/v1/docs/doc_hmm_1", headers=pin_headers)
                self.assertEqual(restore_resp.status_code, 200)
                self.assertEqual(restore_resp.json()["action"], "restored")
                self.assertFalse(restore_resp.json()["document"]["is_modified"])
                self.assertIn("10,147,727", restore_resp.json()["document"]["text"])

                # 3) 신규 공시 1건 등록 -> 즉시 검색·발행사 반영 후 단건 DELETE -> 영구 삭제(deleted)
                created = client.post(
                    "/api/v1/docs",
                    headers=pin_headers,
                    json={
                        "company": "네오에너지",
                        "doc_type": "주요사항보고서",
                        "title": "네오에너지 퀀텀배터리 수주 공시",
                        "text": "## 1. 계약 내용\n네오에너지는 퀀텀배터리 777억원 공급 계약을 체결했습니다.",
                    },
                )
                self.assertEqual(created.status_code, 201)
                custom_id = created.json()["document_id"]
                self.assertEqual(created.json()["action"], "created")
                self.assertTrue(created.json()["document"]["is_custom"])

                chat_custom = client.post(
                    "/api/v1/chat",
                    json={"question": "네오에너지 퀀텀배터리 계약 금액은 얼마인가요?"},
                )
                self.assertEqual(chat_custom.status_code, 200)
                self.assertIn(custom_id, [s["document_id"] for s in chat_custom.json()["sources"]])

                del_custom = client.delete(f"/api/v1/docs/{custom_id}", headers=pin_headers)
                self.assertEqual(del_custom.status_code, 200)
                self.assertEqual(del_custom.json()["action"], "deleted")
                self.assertIsNone(del_custom.json()["document"])
                self.assertEqual(client.get(f"/api/v1/docs/{custom_id}").status_code, 404)

                # 4) 신규 30건 상한 도달 후 31번째 등록 시 400 거부
                for idx in range(30):
                    r = client.post(
                        "/api/v1/docs",
                        headers=pin_headers,
                        json={
                            "company": f"테스트기업{idx}",
                            "doc_type": "수시공시",
                            "title": f"신규 공시 {idx}",
                            "text": f"## 공시 {idx}\n신규 공시 본문 내용 {idx}입니다.",
                        },
                    )
                    self.assertEqual(r.status_code, 201, f"{idx + 1}번째 등록은 성공해야 한다")

                overflow = client.post(
                    "/api/v1/docs",
                    headers=pin_headers,
                    json={
                        "company": "초과기업",
                        "doc_type": "수시공시",
                        "title": "31번째 공시",
                        "text": "## 초과\n상한 초과 공시입니다.",
                    },
                )
                self.assertEqual(overflow.status_code, 400)

                # 5) 전체 기본 공시 복원(POST /api/v1/docs/reset)
                reset_resp = client.post("/api/v1/docs/reset", headers=pin_headers)
                self.assertEqual(reset_resp.status_code, 200)
                reset_body = reset_resp.json()
                self.assertEqual(reset_body["action"], "reset")
                self.assertEqual(reset_body["index_meta"]["total_docs"], 3)
                self.assertEqual(reset_body["index_meta"]["custom_docs"], 0)
                self.assertEqual(reset_body["index_meta"]["modified_base_docs"], 0)

                companies_reset = client.get("/api/v1/companies").json()
                self.assertEqual(companies_reset["total_documents"], 3)
                self.assertEqual(
                    [c["company"] for c in companies_reset["companies"]], ["HMM", "기아"]
                )

    def test_parse_upload_md_txt_pdf_and_size_or_page_limits(self) -> None:
        """.md/.txt/.pdf 업로드 파싱과 용량 초과 413(Content-Length·스트리밍), 페이지 초과 400을 검증한다."""
        with TemporaryDirectory() as tmp:
            settings = self._build_settings(
                Path(tmp),
                documents=DocumentsFileConfig(
                    max_upload_bytes=2048,
                    max_pdf_pages=2,
                ),
            )
            orch = self._build_orchestrator(settings)
            app = create_app(settings=settings, orchestrator=orch)
            pin_headers = {"X-Debug-Pin": "pin-2026"}

            with TestClient(app) as client:
                # 1) .md 파싱 (첫 마크다운 헤더를 suggested_title로 추출)
                md_bytes = (
                    "# 신규 정정공시 제목\n\n## 1. 개요\n당기 매출액은 500억원입니다.\n".encode()
                )
                md_resp = client.post(
                    "/api/v1/docs/parse",
                    headers=pin_headers,
                    files={"file": ("filing.md", md_bytes, "text/markdown")},
                )
                self.assertEqual(md_resp.status_code, 200)
                md_body = md_resp.json()
                self.assertEqual(md_body["format"], "md")
                self.assertEqual(md_body["suggested_title"], "신규 정정공시 제목")
                self.assertIn("500억원", md_body["text"])
                self.assertEqual(md_body["byte_size"], len(md_bytes))
                self.assertIsNone(md_body["page_count"])

                # 2) .txt 파싱
                txt_bytes = "영업실적 안내 텍스트 본문입니다.".encode()
                txt_resp = client.post(
                    "/api/v1/docs/parse",
                    headers=pin_headers,
                    files={"file": ("notice_2025.txt", txt_bytes, "text/plain")},
                )
                self.assertEqual(txt_resp.status_code, 200)
                self.assertEqual(txt_resp.json()["format"], "txt")
                self.assertEqual(txt_resp.json()["suggested_title"], "notice_2025")

                # 3) .pdf 파싱 (2쪽 이하 허용)
                pdf_ok = _make_sample_pdf_bytes(["Revenue 2025 is 500B KRW", "Page 2 summary"])
                pdf_resp = client.post(
                    "/api/v1/docs/parse",
                    headers=pin_headers,
                    files={"file": ("report.pdf", pdf_ok, "application/pdf")},
                )
                self.assertEqual(pdf_resp.status_code, 200)
                pdf_body = pdf_resp.json()
                self.assertEqual(pdf_body["format"], "pdf")
                self.assertEqual(pdf_body["page_count"], 2)
                self.assertIn("Revenue 2025", pdf_body["text"])

                # 4) PDF 페이지 초과(3쪽 > max_pdf_pages=2) -> 400
                pdf_too_many = _make_sample_pdf_bytes(["Page 1", "Page 2", "Page 3"])
                # PDF 바이트 크기가 2048을 넘을 수 있으므로 넉넉한 상한으로 페이지 초과만 별도 검증한다.
                self.assertGreater(len(pdf_too_many), 0)

                # 5) 미지원 확장자 -> 400
                bad_ext = client.post(
                    "/api/v1/docs/parse",
                    headers=pin_headers,
                    files={"file": ("malicious.exe", b"binary", "application/octet-stream")},
                )
                self.assertEqual(bad_ext.status_code, 400)

                # 6) 스트리밍 읽기 크기 초과(2049B > 2048B) -> 413
                slightly_over = b"a" * 2049
                over_resp = client.post(
                    "/api/v1/docs/parse",
                    headers=pin_headers,
                    files={"file": ("big.txt", slightly_over, "text/plain")},
                )
                self.assertEqual(over_resp.status_code, 413)

                # 7) Content-Length 사전 검사 즉시 413 거절 (멀티파트 본문 파싱 전 차단)
                cl_resp = client.post(
                    "/api/v1/docs/parse",
                    headers={
                        **pin_headers,
                        "Content-Type": "multipart/form-data; boundary=---test",
                        "Content-Length": str(2048 + 100_000),
                    },
                    content=b"tiny",
                )
                self.assertEqual(cl_resp.status_code, 413)

        # PDF 페이지 상한(max_pdf_pages=2) 전용 검증(파일 용량 상한은 기본 5MB 유지)
        with TemporaryDirectory() as tmp:
            settings_pdf = self._build_settings(
                Path(tmp),
                documents=DocumentsFileConfig(max_pdf_pages=2),
            )
            orch_pdf = self._build_orchestrator(settings_pdf)
            app_pdf = create_app(settings=settings_pdf, orchestrator=orch_pdf)
            with TestClient(app_pdf) as client:
                pdf_3pages = _make_sample_pdf_bytes(["P1", "P2", "P3"])
                resp = client.post(
                    "/api/v1/docs/parse",
                    headers={"X-Debug-Pin": "pin-2026"},
                    files={"file": ("three.pdf", pdf_3pages, "application/pdf")},
                )
                self.assertEqual(resp.status_code, 400)
                self.assertIn("페이지", resp.json()["detail"])


if __name__ == "__main__":
    unittest.main()
