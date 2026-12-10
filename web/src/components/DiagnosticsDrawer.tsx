import { useState } from "react";
import {
  Activity,
  AlertCircle,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  Info,
  Layers,
  Loader2,
  RefreshCw,
} from "lucide-react";
import type { RagAnswerStatus } from "@/components/rag/types";
import type { ChatDiagnostics } from "@/lib/rag-api";
import { LatencyDetails } from "./LatencyDetails";

export type DiagnosticsFetchStatus = "ready" | "loading" | "unavailable" | "error";

export interface DiagnosticsDrawerProps {
  diagnostics?: ChatDiagnostics | null;
  diagnosticsStatus?: DiagnosticsFetchStatus;
  onRetryFetch?: () => void;
  answerStatus?: RagAnswerStatus | null;
  statusLabel?: string | null;
  thinkingText?: string | null;
  traceId?: string | null;
  langfuseTraceUrl?: string | null;
  profile?: string | null;
  modelVersion?: string | null;
  latencyMs?: number | null;
  errorCode?: string | null;
}

/** 응답 판정 상태에 맞는 고대비(>= 4.5:1) 라이트·다크 배지 스타일을 반환한다. */
function getAnswerStatusBadgeClass(
  status: RagAnswerStatus | null | undefined,
  label: string,
): string {
  if (label === "응답 중단" || label === "답변 중단") {
    return "border border-amber-200 bg-[#fffbeb] text-[#b45309] dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300";
  }
  switch (status) {
    case "answered":
      return "border border-emerald-200 bg-[#f0fdf4] text-[#15803d] dark:border-emerald-500/35 dark:bg-emerald-500/15 dark:text-emerald-300";
    case "general":
      return "border border-[#1d4354]/25 bg-[#e9f2f6] text-[#1d4354] dark:border-[#56a8c8]/35 dark:bg-[rgba(86,168,200,0.16)] dark:text-[#7cc4df]";
    case "needs_clarification":
      return "border border-amber-200 bg-[#fffbeb] text-[#b45309] dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300";
    case "insufficient":
      return "border border-slate-200 bg-[#f1f5f9] text-[#475569] dark:border-[#334457] dark:bg-[#16202b] dark:text-[#cbd5e1]";
    case "blocked":
    case "error":
      return "border border-red-200 bg-[#fef2f2] text-[#b91c1c] dark:border-red-500/35 dark:bg-red-500/15 dark:text-red-300";
    default:
      return "border border-slate-200 bg-[#f1f5f9] text-[#475569] dark:border-[#334457] dark:bg-[#16202b] dark:text-[#cbd5e1]";
  }
}

function formatMs(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return `${Math.round(value).toLocaleString()} ms`;
}

function formatScore(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value.toFixed(4);
}

export function DiagnosticsDrawer({
  diagnostics,
  diagnosticsStatus,
  onRetryFetch,
  answerStatus,
  statusLabel,
  thinkingText,
  traceId,
  langfuseTraceUrl,
  profile,
  modelVersion,
  latencyMs,
  errorCode,
}: DiagnosticsDrawerProps) {
  const [expanded, setExpanded] = useState(false);
  const [thinkingOpen, setThinkingOpen] = useState(false);
  const [copiedTrace, setCopiedTrace] = useState(false);

  const effectiveStatus: DiagnosticsFetchStatus = diagnostics
    ? "ready"
    : (diagnosticsStatus ?? "unavailable");
  const effectiveStatusLabel = (statusLabel ?? "").trim();
  const effectiveTraceId = diagnostics?.trace_id ?? traceId ?? null;
  const effectiveLangfuseUrl = diagnostics?.langfuse_trace_url ?? langfuseTraceUrl ?? null;
  const effectiveThinking = (thinkingText || diagnostics?.thinking_text || "").trim();
  const effectiveProfile = diagnostics?.profile ?? profile ?? null;
  const effectiveModel = diagnostics?.model_version ?? modelVersion ?? null;
  const effectiveTotalMs = diagnostics?.latency_breakdown?.total_ms ?? latencyMs ?? null;
  const effectiveThinkingMode = diagnostics?.effective_thinking_mode ?? null;
  const thinkingFallbackReason = diagnostics?.thinking_fallback_reason ?? null;
  const maxTokensClamped = Boolean(diagnostics?.max_tokens_clamped);
  const effectiveMaxTokens = diagnostics?.effective_max_tokens ?? null;
  const coldStartRetries = diagnostics?.cold_start_retries ?? 0;

  if (
    !diagnostics &&
    !effectiveThinking &&
    !effectiveTraceId &&
    !errorCode &&
    !effectiveStatusLabel
  ) {
    return null;
  }

  const slotEntries = Object.entries(diagnostics?.tracked_slots ?? {}).filter(
    ([, val]) => val !== null && val !== undefined && String(val).trim() !== "",
  );

  async function handleCopyTraceId() {
    if (!effectiveTraceId) return;
    try {
      await navigator.clipboard.writeText(effectiveTraceId);
      setCopiedTrace(true);
      window.setTimeout(() => setCopiedTrace(false), 1800);
    } catch {
      // 클립보드 접근 불가 환경에서는 조용히 무시한다.
    }
  }

  return (
    <section
      aria-label="점검 진단 정보"
      className="mt-1 rounded-xl border border-slate-200 bg-[#f8fafb] text-xs text-slate-700 dark:border-[#243242] dark:bg-[#111922] dark:text-[#cbd5e1]"
    >
      {/* 요약 헤더 바 */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 px-2.5 py-1.5">
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
          className="inline-flex min-h-6 cursor-pointer flex-wrap items-center gap-1.5 rounded-md px-1 py-0.5 font-semibold text-slate-800 transition-colors hover:bg-slate-200/60 focus-visible:outline-2 focus-visible:outline-offset-2 dark:text-[#e6edf3] dark:hover:bg-[#16202b]"
        >
          {expanded ? (
            <ChevronDown className="size-3.5 text-slate-500 dark:text-[#94a3b8]" aria-hidden="true" />
          ) : (
            <ChevronRight className="size-3.5 text-slate-500 dark:text-[#94a3b8]" aria-hidden="true" />
          )}
          <Activity className="size-3.5 text-[#1d4354] dark:text-[#56a8c8]" aria-hidden="true" />
          <span>진단 정보</span>
          {effectiveStatusLabel ? (
            <span
              data-answer-status={answerStatus ?? undefined}
              className={`inline-flex items-center rounded-full px-2 py-0.5 text-[11px] font-semibold leading-none ${getAnswerStatusBadgeClass(
                answerStatus,
                effectiveStatusLabel,
              )}`}
            >
              {effectiveStatusLabel}
            </span>
          ) : null}
          {effectiveProfile ? (
            <span className="rounded bg-[#e9f2f6] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#1d4354] dark:bg-[rgba(86,168,200,0.16)] dark:text-[#7cc4df]">
              {effectiveProfile}
            </span>
          ) : null}
          {errorCode ? (
            <span className="rounded border border-red-200 bg-[#fef2f2] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#b91c1c] dark:border-red-500/35 dark:bg-red-500/15 dark:text-red-300">
              {errorCode}
            </span>
          ) : null}
          {diagnostics?.crag_action ? (
            <span className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[11px] text-slate-700 dark:bg-[#16202b] dark:text-[#cbd5e1]">
              {diagnostics.crag_action}
            </span>
          ) : null}
          {effectiveThinkingMode ? (
            <span
              className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                thinkingFallbackReason
                  ? "border border-amber-200 bg-[#fffbeb] text-[#b45309] dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300"
                  : "bg-slate-200/80 text-slate-700 dark:bg-[#16202b] dark:text-[#cbd5e1]"
              }`}
            >
              {effectiveThinkingMode}
            </span>
          ) : null}
          {maxTokensClamped ? (
            <span className="rounded border border-amber-200 bg-[#fffbeb] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#b45309] tabular-nums dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300">
              {effectiveMaxTokens !== null
                ? `clamped: ${effectiveMaxTokens}`
                : "max_tokens clamped"}
            </span>
          ) : null}
          {coldStartRetries > 0 ? (
            <span className="rounded border border-slate-200 bg-white px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-700 tabular-nums dark:border-[#243242] dark:bg-[#16202b] dark:text-[#cbd5e1]">
              cold-start ×{coldStartRetries}
            </span>
          ) : null}
          {effectiveTotalMs !== null ? (
            <span className="font-mono text-[11px] text-slate-500 tabular-nums dark:text-[#94a3b8]">
              {formatMs(effectiveTotalMs)}
            </span>
          ) : null}
          {effectiveStatus === "loading" ? (
            <span className="inline-flex items-center gap-1 rounded bg-slate-200/80 px-1.5 py-0.5 text-[11px] font-medium text-slate-600 dark:bg-[#16202b] dark:text-[#94a3b8]">
              <Loader2 className="size-3 animate-spin" aria-hidden="true" />
              <span>불러오는 중…</span>
            </span>
          ) : null}
        </button>

        <div className="flex flex-wrap items-center gap-1.5">
          {effectiveTraceId ? (
            <button
              type="button"
              onClick={() => void handleCopyTraceId()}
              title={`Trace ID 복사: ${effectiveTraceId}`}
              className="inline-flex min-h-6 cursor-pointer items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-600 transition-colors hover:border-slate-300 hover:text-slate-950 focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#94a3b8] dark:hover:border-[#334457] dark:hover:text-[#e6edf3]"
            >
              {copiedTrace ? (
                <>
                  <Check className="size-3 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                  <span className="font-sans text-emerald-700 dark:text-emerald-300">복사됨</span>
                </>
              ) : (
                <>
                  <Copy className="size-3" aria-hidden="true" />
                  <span className="tabular-nums">{effectiveTraceId.slice(0, 12)}</span>
                </>
              )}
            </button>
          ) : null}

          {effectiveLangfuseUrl ? (
            <a
              href={effectiveLangfuseUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex min-h-6 cursor-pointer items-center gap-1 rounded-md border border-[#1d4354]/30 bg-[#e9f2f6] px-2 py-0.5 text-[11px] font-semibold text-[#1d4354] transition-colors hover:bg-[#dceaf0] focus-visible:outline-2 focus-visible:outline-offset-2 dark:border-[#56a8c8]/40 dark:bg-[rgba(86,168,200,0.16)] dark:text-[#7cc4df] dark:hover:bg-[rgba(86,168,200,0.24)]"
            >
              <span>Langfuse에서 열기</span>
              <ExternalLink className="size-3" aria-hidden="true" />
            </a>
          ) : null}
        </div>
      </div>

      {/* 접이식 상세 진단 패널 */}
      {expanded ? (
        <div className="grid gap-2 border-t border-slate-200 bg-white px-3 py-2 dark:border-[#243242] dark:bg-[#0e151e]">
          {diagnostics ? (
            <>
              {/* 1. 라우팅 & 슬롯 & 모델 요약 */}
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 p-2 dark:border-[#243242] dark:bg-[#111922]">
                  <p className="text-[11px] font-semibold text-slate-500 dark:text-[#94a3b8]">라우팅 &amp; 제어</p>
                  <dl className="mt-1 grid gap-0.5 text-[11.5px] leading-snug">
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-slate-500 dark:text-[#94a3b8]">routing_action</dt>
                      <dd className="font-mono font-semibold text-slate-900 dark:text-[#e6edf3]">
                        {diagnostics.routing_action ?? "—"}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-slate-500 dark:text-[#94a3b8]">adaptive_skip</dt>
                      <dd className="font-mono font-semibold text-slate-900 dark:text-[#e6edf3]">
                        {diagnostics.adaptive_skip === null ||
                        diagnostics.adaptive_skip === undefined
                          ? "—"
                          : diagnostics.adaptive_skip
                            ? "true"
                            : "false"}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-slate-500 dark:text-[#94a3b8]">crag_action</dt>
                      <dd className="font-mono font-semibold text-slate-900 dark:text-[#e6edf3]">
                        {diagnostics.crag_action ?? "—"}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-slate-500 dark:text-[#94a3b8]">margin_gap</dt>
                      <dd className="font-mono font-semibold text-slate-900 tabular-nums dark:text-[#e6edf3]">
                        {formatScore(diagnostics.margin_gap)}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-slate-500 dark:text-[#94a3b8]">model_version</dt>
                      <dd className="truncate font-mono text-[11px] font-medium text-slate-800 dark:text-[#cbd5e1]">
                        {effectiveModel ?? "—"}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-slate-500 dark:text-[#94a3b8]">effective_thinking_mode</dt>
                      <dd className="font-mono text-[11px] font-semibold text-slate-900 dark:text-[#e6edf3]">
                        {effectiveThinkingMode ?? "—"}
                      </dd>
                    </div>
                    {diagnostics.thinking_mode_requested &&
                    diagnostics.thinking_mode_requested !== effectiveThinkingMode ? (
                      <div className="flex items-center justify-between gap-2">
                        <dt className="text-slate-500 dark:text-[#94a3b8]">requested_thinking_mode</dt>
                        <dd className="font-mono text-[11px] text-slate-600 dark:text-[#94a3b8]">
                          {diagnostics.thinking_mode_requested}
                        </dd>
                      </div>
                    ) : null}
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-slate-500 dark:text-[#94a3b8]">effective_max_tokens</dt>
                      <dd className="inline-flex items-center gap-1.5 font-mono text-[11px] font-semibold text-slate-900 tabular-nums dark:text-[#e6edf3]">
                        <span>{effectiveMaxTokens !== null ? effectiveMaxTokens : "—"}</span>
                        {maxTokensClamped ? (
                          <span className="rounded border border-amber-200 bg-[#fffbeb] px-1 py-0.5 text-[10px] font-semibold text-[#b45309] dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300">
                            clamped
                          </span>
                        ) : null}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-slate-500 dark:text-[#94a3b8]">cold_start_retries</dt>
                      <dd className="font-mono font-semibold text-slate-900 tabular-nums dark:text-[#e6edf3]">
                        {coldStartRetries}
                      </dd>
                    </div>
                    {thinkingFallbackReason ? (
                      <div className="mt-1 rounded border border-amber-200 bg-[#fffbeb] px-2 py-1 text-[11px] text-[#b45309] dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300">
                        Thinking Fallback: {thinkingFallbackReason}
                      </div>
                    ) : null}
                    {diagnostics.fallback_used ? (
                      <div className="mt-1 rounded border border-amber-200 bg-[#fffbeb] px-2 py-1 text-[11px] text-[#b45309] dark:border-amber-500/35 dark:bg-amber-500/15 dark:text-amber-300">
                        Fallback 사용: {diagnostics.fallback_reason || "상세 사유 없음"}
                      </div>
                    ) : null}
                  </dl>
                </div>

                <LatencyDetails
                  breakdown={diagnostics.latency_breakdown}
                  totalMs={effectiveTotalMs}
                />
              </div>

              {/* 2. Standalone Query & Tracked Slots */}
              {diagnostics.standalone_query || slotEntries.length > 0 ? (
                <div className="grid gap-1 rounded-lg border border-slate-200/80 bg-slate-50/70 p-2 dark:border-[#243242] dark:bg-[#111922]">
                  {diagnostics.standalone_query ? (
                    <div>
                      <span className="text-[11px] font-semibold text-slate-500 dark:text-[#94a3b8]">
                        standalone_query
                      </span>
                      <p className="mt-0.5 text-[11.5px] font-medium leading-snug text-slate-900 break-words dark:text-[#e6edf3]">
                        {diagnostics.standalone_query}
                      </p>
                    </div>
                  ) : null}
                  {slotEntries.length > 0 ? (
                    <div>
                      <span className="text-[11px] font-semibold text-slate-500 dark:text-[#94a3b8]">
                        tracked_slots
                      </span>
                      <div className="mt-1 flex flex-wrap gap-1">
                        {slotEntries.map(([k, v]) => (
                          <span
                            key={k}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-1.5 py-0.5 text-[11px] dark:border-[#243242] dark:bg-[#16202b]"
                          >
                            <span className="font-mono text-slate-500 dark:text-[#94a3b8]">{k}:</span>
                            <span className="font-semibold text-slate-900 dark:text-[#e6edf3]">{String(v)}</span>
                          </span>
                        ))}
                      </div>
                    </div>
                  ) : null}
                </div>
              ) : null}

              {/* 3. Top-k 검색 후보 테이블 */}
              {diagnostics.candidates && diagnostics.candidates.length > 0 ? (
                <div className="grid gap-1">
                  <p className="inline-flex items-center gap-1 text-[11px] font-semibold text-slate-500 dark:text-[#94a3b8]">
                    <Layers className="size-3" aria-hidden="true" />
                    <span>Top-k 검색 후보 ({diagnostics.candidates.length}건)</span>
                  </p>
                  <div className="max-w-full overflow-x-auto rounded-lg border border-slate-200 dark:border-[#243242]">
                    <table className="w-full min-w-[420px] border-collapse text-left text-[11px] leading-tight">
                      <thead>
                        <tr className="border-b border-slate-200 bg-slate-50 font-semibold text-slate-600 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#94a3b8]">
                          <th className="px-2 py-1 tabular-nums">#</th>
                          <th className="px-2 py-1">기업 · 공시</th>
                          <th className="px-2 py-1 font-mono">doc_id</th>
                          <th className="px-2 py-1 text-right tabular-nums">RRF</th>
                          <th className="px-2 py-1 text-right tabular-nums">BM25</th>
                          <th className="px-2 py-1 text-right tabular-nums">Dense</th>
                          <th className="px-2 py-1 text-center">채택</th>
                        </tr>
                      </thead>
                      <tbody>
                        {diagnostics.candidates.map((cand) => (
                          <tr
                            key={`${cand.rank}-${cand.document_id}`}
                            className={`border-b border-slate-100 last:border-b-0 dark:border-[#243242]/70 ${
                              cand.selected
                                ? "bg-[#e9f2f6]/50 dark:bg-[rgba(86,168,200,0.12)]"
                                : "bg-white dark:bg-[#111922]"
                            }`}
                          >
                            <td className="px-2 py-1 font-mono font-semibold text-slate-700 tabular-nums dark:text-[#cbd5e1]">
                              {cand.rank}
                            </td>
                            <td className="px-2 py-1 text-slate-800 dark:text-[#e6edf3]">
                              <span className="font-semibold">{cand.company || "—"}</span>
                              {cand.doc_type ? (
                                <span className="ml-1 text-slate-500 dark:text-[#94a3b8]">· {cand.doc_type}</span>
                              ) : null}
                            </td>
                            <td
                              title={cand.document_id}
                              className="px-2 py-1 font-mono text-slate-500 tabular-nums dark:text-[#94a3b8]"
                            >
                              {cand.document_id.slice(0, 8)}
                            </td>
                            <td className="px-2 py-1 text-right font-mono text-slate-800 tabular-nums dark:text-[#e6edf3]">
                              {formatScore(cand.rrf_score)}
                            </td>
                            <td className="px-2 py-1 text-right font-mono text-slate-600 tabular-nums dark:text-[#cbd5e1]">
                              {cand.bm25_rank ?? "—"}
                            </td>
                            <td className="px-2 py-1 text-right font-mono text-slate-600 tabular-nums dark:text-[#cbd5e1]">
                              {cand.dense_rank ?? "—"}
                            </td>
                            <td className="px-2 py-1 text-center">
                              {cand.selected ? (
                                <span className="inline-flex rounded bg-[#f0fdf4] px-1.5 py-0.5 text-[10px] font-bold text-[#15803d] dark:bg-emerald-500/15 dark:text-emerald-300">
                                  선정
                                </span>
                              ) : (
                                <span className="text-slate-400 dark:text-[#64748b]">—</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : null}
            </>
          ) : (
            <div className="grid gap-1.5 rounded-lg border border-slate-200/80 bg-slate-50/70 p-2.5 dark:border-[#243242] dark:bg-[#111922]">
              {effectiveStatus === "loading" ? (
                <div className="flex items-center gap-2 text-[12px] text-slate-700 dark:text-[#cbd5e1]">
                  <Loader2 className="size-3.5 shrink-0 animate-spin text-[#1d4354] dark:text-[#56a8c8]" aria-hidden="true" />
                  <span>저장된 상세 진단 정보를 불러오고 있습니다…</span>
                </div>
              ) : effectiveStatus === "error" ? (
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-[12px] text-[#b45309] dark:text-amber-300">
                    <AlertCircle className="size-3.5 shrink-0" aria-hidden="true" />
                    <span>상세 진단 정보를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.</span>
                  </div>
                  {onRetryFetch ? (
                    <button
                      type="button"
                      onClick={onRetryFetch}
                      className="inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-md border border-[#1d4354]/30 bg-white px-2.5 text-[11px] font-semibold text-[#1d4354] transition-colors hover:bg-[#e9f2f6] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] dark:border-[#56a8c8]/40 dark:bg-[#16202b] dark:text-[#7cc4df] dark:hover:bg-[rgba(86,168,200,0.16)] dark:focus-visible:outline-[#56a8c8]"
                    >
                      <RefreshCw className="size-3" aria-hidden="true" />
                      <span>다시 시도</span>
                    </button>
                  ) : null}
                </div>
              ) : (
                <div className="flex items-start gap-2 text-[12px] text-slate-600 dark:text-[#94a3b8]">
                  <Info className="mt-0.5 size-3.5 shrink-0 text-slate-500 dark:text-[#94a3b8]" aria-hidden="true" />
                  <span>
                    저장된 상세 진단 정보가 없습니다. 보관 기한(24시간)이 만료되었거나, 중단된
                    응답 또는 이전 기록입니다.
                  </span>
                </div>
              )}

              {effectiveModel || effectiveTotalMs !== null || effectiveProfile || errorCode ? (
                <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-200/80 pt-2 dark:border-[#243242]">
                  {effectiveModel ? (
                    <span className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] dark:border-[#243242] dark:bg-[#16202b]">
                      <span className="font-mono text-slate-500 dark:text-[#94a3b8]">model_version:</span>
                      <span className="font-mono font-semibold text-slate-800 dark:text-[#e6edf3]">{effectiveModel}</span>
                    </span>
                  ) : null}
                  {effectiveTotalMs !== null ? (
                    <span className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] dark:border-[#243242] dark:bg-[#16202b]">
                      <span className="font-mono text-slate-500 dark:text-[#94a3b8]">total:</span>
                      <span className="font-mono font-semibold text-[#1d4354] tabular-nums dark:text-[#7cc4df]">
                        {formatMs(effectiveTotalMs)}
                      </span>
                    </span>
                  ) : null}
                  {effectiveProfile ? (
                    <span className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] dark:border-[#243242] dark:bg-[#16202b]">
                      <span className="font-mono text-slate-500 dark:text-[#94a3b8]">profile:</span>
                      <span className="font-mono font-semibold text-slate-800 dark:text-[#e6edf3]">
                        {effectiveProfile}
                      </span>
                    </span>
                  ) : null}
                  {errorCode ? (
                    <span className="inline-flex items-center gap-1 rounded-md border border-red-200 bg-[#fef2f2] px-2 py-0.5 text-[11px] dark:border-red-500/35 dark:bg-red-500/15">
                      <span className="font-mono text-[#b91c1c] dark:text-red-300">error_code:</span>
                      <span className="font-mono font-semibold text-[#b91c1c] dark:text-red-300">{errorCode}</span>
                    </span>
                  ) : null}
                </div>
              ) : null}
            </div>
          )}

          {/* 4. 접이식 <think> 추론 텍스트 */}
          {effectiveThinking ? (
            <div className="rounded-lg border border-slate-200/90 bg-slate-50/70 dark:border-[#243242] dark:bg-[#111922]">
              <button
                type="button"
                aria-expanded={thinkingOpen}
                onClick={() => setThinkingOpen((prev) => !prev)}
                className="flex w-full cursor-pointer items-center justify-between gap-2 px-2.5 py-1.5 text-left text-[11px] font-semibold text-slate-700 hover:bg-slate-100/80 dark:text-[#cbd5e1] dark:hover:bg-[#16202b]"
              >
                <span className="inline-flex items-center gap-1.5">
                  <Brain className="size-3.5 text-[#1d4354] dark:text-[#56a8c8]" aria-hidden="true" />
                  <span>모델 추론 과정 (&lt;think&gt;)</span>
                </span>
                {thinkingOpen ? (
                  <ChevronDown className="size-3.5 text-slate-500 dark:text-[#94a3b8]" aria-hidden="true" />
                ) : (
                  <ChevronRight className="size-3.5 text-slate-500 dark:text-[#94a3b8]" aria-hidden="true" />
                )}
              </button>
              {thinkingOpen ? (
                <pre className="max-h-52 overflow-auto whitespace-pre-wrap border-t border-slate-200 bg-white px-2.5 py-2 font-mono text-[11px] leading-relaxed text-slate-700 dark:border-[#243242] dark:bg-[#0b1117] dark:text-[#cbd5e1]">
                  {effectiveThinking}
                </pre>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
