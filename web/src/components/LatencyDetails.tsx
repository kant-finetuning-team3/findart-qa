import { Timer } from "lucide-react";
import type { LatencyBreakdown } from "@/lib/rag-api";

const milliseconds = new Intl.NumberFormat("ko-KR", { maximumFractionDigits: 0 });
const percent = new Intl.NumberFormat("ko-KR", { style: "percent", maximumFractionDigits: 1 });

function measured(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
}

export function LatencyDetails({
  breakdown,
  totalMs,
}: {
  breakdown: LatencyBreakdown;
  totalMs: number | null;
}) {
  const total = measured(totalMs);
  const routing = measured(breakdown.routing_ms);
  const retrieval = measured(breakdown.retrieval_ms);
  const luna = measured(breakdown.luna_ms);
  const generation = measured(breakdown.generation_ms);
  const ttft = measured(breakdown.ttft_ms);
  const decode = generation !== null && ttft !== null && ttft <= generation
    ? generation - ttft
    : null;
  const other = total !== null && retrieval !== null && generation !== null
    ? total - retrieval - generation
    : 0;

  function time(value: number | null, showShare = false) {
    if (value === null) return "—";
    const share = showShare && total !== null && total > 0
      ? ' (' + percent.format(value / total) + ')'
      : "";
    return milliseconds.format(value) + ' ms' + share;
  }

  function row(label: string, value: number | null, showShare = false) {
    return (
      <span className="flex items-baseline justify-between gap-2">
        <span>{label}</span>
        <span className="shrink-0 whitespace-nowrap font-mono font-semibold tabular-nums">
          {time(value, showShare)}
        </span>
      </span>
    );
  }

  return (
    <section
      aria-label="지연 시간 분해"
      className="rounded-lg border border-slate-200/80 bg-slate-50/70 p-2 dark:border-[#243242] dark:bg-[#111922]"
    >
      <h3 className="inline-flex items-center gap-1 text-[11px] font-semibold text-slate-500 dark:text-[#94a3b8]">
        <Timer className="size-3" aria-hidden="true" />
        지연 시간 분해
      </h3>
      <div className="mt-1 text-[11.5px] font-semibold leading-snug text-[#1d4354] dark:text-[#7cc4df]">
        {row("전체", total, true)}
      </div>
      <ul className="mt-1 space-y-1 border-t border-slate-200 pt-1 text-[11.5px] leading-snug text-slate-800 dark:border-[#243242] dark:text-[#e6edf3]">
        <li>
          {row("검색", retrieval, true)}
          {routing !== null || luna !== null ? (
            <ul className="ml-1 space-y-1 border-l border-slate-300 pl-2 text-slate-600 dark:border-[#334457] dark:text-[#94a3b8]">
              {routing !== null ? <li>{row("질의 분석(라우팅)", routing)}</li> : null}
              {luna !== null ? <li>{row("Luna", luna)}</li> : null}
            </ul>
          ) : null}
        </li>
        <li>
          {row("답변 생성", generation, true)}
          {ttft !== null ? (
            <ul className="ml-1 space-y-0.5 border-l border-slate-300 pl-2 text-slate-600 dark:border-[#334457] dark:text-[#94a3b8]">
              <li>{row("TTFT · 첫 답변 토큰까지", ttft)}</li>
              <li>{row("Decode · 첫 답변 토큰 이후", decode)}</li>
            </ul>
          ) : null}
        </li>
        {other >= 1 ? <li>{row("기타 처리", other, true)}</li> : null}
      </ul>
    </section>
  );
}
