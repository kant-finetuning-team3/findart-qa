import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  RagDocClientError,
  extractDistinctSectionPreview,
  formatDocumentCountLabel,
  formatDocumentSummaryPreview,
  readPortalViewFromUrl,
  readThreadIdFromUrl,
  resolveStudioViewForInitialDocId,
  writePortalViewToUrl,
  writeThreadIdToUrl,
} from "../components/rag/index.ts";
import {
  FINDART_DEBUG_PIN_HEADER,
  createFindartDoc,
  deleteOrRestoreFindartDoc,
  fetchFindartDocDetail,
  listFindartDocs,
  parseFindartDocFile,
  resetFindartDocs,
  toggleFindartDocStatus,
  updateFindartDoc,
} from "./rag-api.ts";

function makeJsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeFakeWindow(initialSearch = "") {
  let currentUrl = `/${initialSearch}`;
  const location = {
    pathname: "/",
    get search(): string {
      const idx = currentUrl.indexOf("?");
      if (idx === -1) return "";
      const hashIdx = currentUrl.indexOf("#", idx);
      return hashIdx === -1 ? currentUrl.slice(idx) : currentUrl.slice(idx, hashIdx);
    },
    hash: "",
  };
  const history = {
    replaceState(_data: unknown, _unused: string, url?: string | URL | null) {
      if (typeof url === "string") {
        currentUrl = url;
      }
    },
  };
  return {
    location,
    history,
    getUrl: () => currentUrl,
  };
}

describe("Findart 공시 문서 API 클라이언트", () => {
  it("listFindartDocs는 발행사·공시유형·키워드·상태·페이징 필터를 직렬화하고 응답을 매핑한다", async () => {
    let capturedUrl = "";
    let capturedCredentials: RequestCredentials | undefined;
    const fakeFetch: typeof fetch = async (input, init) => {
      capturedUrl = String(input);
      capturedCredentials = init?.credentials;
      return makeJsonResponse({
        items: [
          {
            document_id: "doc-samsung-2024",
            company: "삼성전자",
            doc_type: "사업보고서",
            title: "삼성전자 2024 사업보고서",
            status: "published",
            version: 1,
            updated_at: "2026-04-01T12:00:00Z",
            is_custom: false,
            is_modified: false,
            summary: "배당 정책 및 재무 현황",
            line_count: 120,
            section_count: 3,
            sections: ["요약", "재무제표", "배당"],
          },
        ],
        total: 1,
        offset: 20,
        limit: 10,
        companies: ["삼성전자", "SK하이닉스"],
        doc_types: ["사업보고서", "기업지배구조보고서"],
        index_meta: {
          corpus_rev: 2,
          total_docs: 905,
          published_docs: 904,
          withdrawn_docs: 1,
          base_docs: 905,
          custom_docs: 0,
          modified_base_docs: 1,
          max_custom_docs: 30,
          last_updated_at: "2026-04-01T12:00:00Z",
        },
        write_enabled: true,
        auth_required: true,
      });
    };

    const result = await listFindartDocs(
      {
        company: "삼성전자",
        docType: "사업보고서",
        q: "배당",
        status: "published",
        offset: 20,
        limit: 10,
      },
      { fetchImpl: fakeFetch },
    );

    const parsedUrl = new URL(capturedUrl, "http://localhost");
    assert.equal(parsedUrl.pathname, "/api/v1/docs");
    assert.equal(parsedUrl.searchParams.get("company"), "삼성전자");
    assert.equal(parsedUrl.searchParams.get("doc_type"), "사업보고서");
    assert.equal(parsedUrl.searchParams.get("q"), "배당");
    assert.equal(parsedUrl.searchParams.get("status"), "published");
    assert.equal(parsedUrl.searchParams.get("offset"), "20");
    assert.equal(parsedUrl.searchParams.get("limit"), "10");
    assert.equal(capturedCredentials, "same-origin");

    assert.equal(result.total, 1);
    assert.deepEqual(result.companies, ["삼성전자", "SK하이닉스"]);
    assert.deepEqual(result.docTypes, ["사업보고서", "기업지배구조보고서"]);
    assert.equal(result.items[0]?.id, "doc-samsung-2024");
    assert.equal(result.items[0]?.category, "사업보고서");
    assert.equal(result.items[0]?.department, "삼성전자");
    assert.equal(result.items[0]?.version, "v1");
    assert.equal(result.items[0]?.updated, "2026-04-01");
    assert.equal(result.indexMeta.publishedDocs, 904);
    assert.equal(result.indexMeta.revisionCount, 1);
  });

  it("fetchFindartDocDetail은 404 시 null을 반환하고 성공 시 RagPortalDoc으로 변환한다", async () => {
    const notFoundFetch: typeof fetch = async () => makeJsonResponse({ detail: "not found" }, 404);
    const missing = await fetchFindartDocDetail("missing-id", { fetchImpl: notFoundFetch });
    assert.equal(missing, null);

    const okFetch: typeof fetch = async () =>
      makeJsonResponse({
        document_id: "doc-1",
        company: "현대자동차",
        doc_type: "사업보고서",
        title: "현대자동차 사업보고서",
        text: "# 개요\n매출 100조원",
        line_count: 2,
        outline: [{ section_id: 1, title: "개요", level: 1, start_line: 1, end_line: 2 }],
        source_references: [],
        status: "published",
        version: 2,
        updated_at: "2026-04-02T09:00:00Z",
        is_custom: true,
        is_modified: false,
        summary: "매출 요약",
      });
    const detail = await fetchFindartDocDetail("doc-1", { fetchImpl: okFetch });
    assert.ok(detail);
    assert.equal(detail.id, "doc-1");
    assert.equal(detail.department, "현대자동차");
    assert.equal(detail.category, "사업보고서");
    assert.equal(detail.markdown, "# 개요\n매출 100조원");
    assert.equal(detail.isCustom, true);
    assert.equal(detail.sections.length, 1);
  });

  it("쓰기 API는 X-Debug-Pin 헤더와 same-origin을 첨부하고 403을 forbidden 오류로 매핑한다", async () => {
    let seenHeaders: Record<string, string> = {};
    let seenMethod = "";
    let seenCredentials: RequestCredentials | undefined;

    const okFetch: typeof fetch = async (_input, init) => {
      seenMethod = init?.method ?? "";
      seenCredentials = init?.credentials;
      seenHeaders = (init?.headers ?? {}) as Record<string, string>;
      return makeJsonResponse({
        action: "created",
        document_id: "custom-1",
        document: {
          document_id: "custom-1",
          company: "테스트기업",
          doc_type: "사업보고서",
          title: "신규 공시",
          text: "# 신규 공시\n내용입니다.",
          line_count: 2,
          outline: [],
          source_references: [],
          status: "published",
          version: 1,
          updated_at: "2026-04-03T00:00:00Z",
          is_custom: true,
          is_modified: false,
          summary: "내용입니다.",
        },
        index_meta: {
          corpus_rev: 1,
          total_docs: 906,
          published_docs: 906,
          withdrawn_docs: 0,
          base_docs: 905,
          custom_docs: 1,
          modified_base_docs: 0,
          max_custom_docs: 30,
          last_updated_at: "2026-04-03T00:00:00Z",
        },
        message: "등록됨",
      }, 201);
    };

    const created = await createFindartDoc(
      {
        company: "테스트기업",
        docType: "사업보고서",
        title: "신규 공시",
        text: "# 신규 공시\n내용입니다.",
      },
      { debugPin: "9999", fetchImpl: okFetch },
    );
    assert.equal(seenMethod, "POST");
    assert.equal(seenCredentials, "same-origin");
    assert.equal(seenHeaders[FINDART_DEBUG_PIN_HEADER], "9999");
    assert.equal(created.action, "created");
    assert.equal(created.docId, "custom-1");

    const forbiddenFetch: typeof fetch = async () =>
      makeJsonResponse({ detail: "점검 모드 비밀번호가 올바르지 않습니다." }, 403);

    await assert.rejects(
      () =>
        updateFindartDoc(
          "custom-1",
          { title: "수정 제목" },
          { debugPin: "wrong", fetchImpl: forbiddenFetch },
        ),
      (err: unknown) => {
        assert.ok(err instanceof RagDocClientError);
        assert.equal(err.status, 403);
        assert.equal(err.code, "forbidden");
        return true;
      },
    );

    await assert.rejects(
      () =>
        toggleFindartDocStatus("custom-1", "withdrawn", {
          debugPin: "wrong",
          fetchImpl: forbiddenFetch,
        }),
      (err: unknown) => err instanceof RagDocClientError && err.status === 403,
    );

    await assert.rejects(
      () => deleteOrRestoreFindartDoc("custom-1", { debugPin: "wrong", fetchImpl: forbiddenFetch }),
      (err: unknown) => err instanceof RagDocClientError && err.status === 403,
    );

    await assert.rejects(
      () => resetFindartDocs({ debugPin: "wrong", fetchImpl: forbiddenFetch }),
      (err: unknown) => err instanceof RagDocClientError && err.status === 403,
    );
  });

  it("parseFindartDocFile은 FormData(file)와 X-Debug-Pin을 전송하고 파싱 결과를 반환한다", async () => {
    let capturedBody: BodyInit | null | undefined;
    let capturedHeaders: Record<string, string> = {};
    const fakeFetch: typeof fetch = async (_input, init) => {
      capturedBody = init?.body;
      capturedHeaders = (init?.headers ?? {}) as Record<string, string>;
      return makeJsonResponse({
        filename: "report.md",
        format: "md",
        suggested_title: "2026 신규 공시",
        text: "# 2026 신규 공시\n본문 텍스트입니다.",
        char_count: 24,
        line_count: 2,
        page_count: null,
        byte_size: 48,
      });
    };

    const blob = new Blob(["# 2026 신규 공시\n본문 텍스트입니다."], { type: "text/markdown" });
    const parsed = await parseFindartDocFile(blob, {
      filename: "report.md",
      debugPin: "1234",
      fetchImpl: fakeFetch,
    });

    assert.ok(capturedBody instanceof FormData);
    const fileEntry = capturedBody.get("file");
    assert.ok(fileEntry instanceof Blob);
    assert.equal(capturedHeaders[FINDART_DEBUG_PIN_HEADER], "1234");
    assert.equal(capturedHeaders["Content-Type"], undefined);
    assert.equal(parsed.title, "2026 신규 공시");
    assert.equal(parsed.markdown, "# 2026 신규 공시\n본문 텍스트입니다.");
    assert.equal(parsed.format, "md");
  });

  it("?view=docs(&doc=<id>)와 ?thread=<id> URL 쿼리가 서로 덮어쓰지 않고 공존한다", () => {
    const win = makeFakeWindow("?thread=thread-abc123");

    writePortalViewToUrl("documents", { docId: "doc-samsung", windowLike: win });
    assert.equal(readThreadIdFromUrl("thread", win.location), "thread-abc123");
    assert.deepEqual(readPortalViewFromUrl({ locationLike: win.location }), {
      view: "documents",
      docId: "doc-samsung",
    });

    writeThreadIdToUrl("thread-xyz789", { windowLike: win });
    assert.equal(readThreadIdFromUrl("thread", win.location), "thread-xyz789");
    assert.deepEqual(readPortalViewFromUrl({ locationLike: win.location }), {
      view: "documents",
      docId: "doc-samsung",
    });

    writePortalViewToUrl("chat", { windowLike: win });
    assert.equal(readThreadIdFromUrl("thread", win.location), "thread-xyz789");
    assert.deepEqual(readPortalViewFromUrl({ locationLike: win.location }), {
      view: "chat",
      docId: null,
    });
  });

  it("resolveStudioViewForInitialDocId는 동일 문서 edit 상태를 보존하고 외부 문서 변경 시 read로 전환한다", () => {
    const editing = { kind: "edit" as const, docId: "doc-1" };
    assert.deepEqual(resolveStudioViewForInitialDocId(editing, "doc-1"), editing);
    assert.deepEqual(resolveStudioViewForInitialDocId(editing, "  doc-1  "), editing);
    assert.deepEqual(resolveStudioViewForInitialDocId(editing, null), editing);
    assert.deepEqual(resolveStudioViewForInitialDocId(editing, ""), editing);

    assert.deepEqual(resolveStudioViewForInitialDocId(editing, "doc-2"), {
      kind: "read",
      docId: "doc-2",
    });
    assert.deepEqual(resolveStudioViewForInitialDocId({ kind: "list" }, "doc-1"), {
      kind: "read",
      docId: "doc-1",
    });
  });

  it("formatDocumentSummaryPreview는 마크다운 원시 기호와 HTML br 태그를 정제한다", () => {
    assert.equal(
      formatDocumentSummaryPreview("**종속회사명**: S<br/>\n## 요약\n> [상세](https://example.com) `코드`"),
      "종속회사명: S 요약 상세 코드",
    );
    assert.equal(formatDocumentSummaryPreview("**굵게** *기울임* ~~취소선~~"), "굵게 기울임 취소선");
    assert.equal(formatDocumentSummaryPreview(null), "");
    assert.equal(formatDocumentSummaryPreview("가나다라마바사", 4), "가나다라");
  });

  it("formatDocumentCountLabel은 필터 활성·비활성 상태에 따라 문서 건수 라벨을 포맷한다", () => {
    assert.equal(
      formatDocumentCountLabel({
        visibleTotal: 12,
        publishedDocs: 905,
        isFiltered: true,
      }),
      "검색 결과 12건 / 전체 게시 905건",
    );
    assert.equal(
      formatDocumentCountLabel({
        visibleTotal: 905,
        publishedDocs: 905,
        publishedSections: 0,
        isFiltered: false,
      }),
      "게시 중 905건",
    );
    assert.equal(
      formatDocumentCountLabel({
        visibleTotal: 905,
        publishedDocs: 905,
        publishedSections: 1200,
        isFiltered: false,
      }),
      "게시 중 905건 · 검색 구간 1,200개",
    );
  });

  it("extractDistinctSectionPreview는 제목 중복·범용 헤딩(서문/본문)을 건너뛰고 대표 섹션 또는 summary 폴백을 반환한다", () => {
    assert.equal(
      extractDistinctSectionPreview({
        title: "HMM 사업보고서",
        sections: [
          "HMM 사업보고서",
          "서문",
          "HMM 사업보고서 · **가. 주요 제품 등의 현황**",
          "나. 주요 제품 등의 가격변동추이",
          "다. 주요 원재료에 관한 사항",
        ],
        summary: "기본 요약",
      }),
      "가. 주요 제품 등의 현황 · 나. 주요 제품 등의 가격변동추이",
    );

    assert.equal(
      extractDistinctSectionPreview({
        title: "HMM 사업보고서",
        sections: ["HMM 사업보고서", "본문"],
        summary: "## 당사는 **종합해운물류기업**입니다.",
      }),
      "당사는 종합해운물류기업입니다.",
    );
  });
});
