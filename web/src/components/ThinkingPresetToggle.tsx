import { Brain } from "lucide-react";
import type { PublicThinkingPreset } from "@/lib/rag-api";

export interface ThinkingPresetToggleProps {
  value: PublicThinkingPreset;
  onChange: (preset: PublicThinkingPreset) => void;
}

/** 일반 모드 채팅 입력창에서 Thinking(단계별 검산) ON/OFF를 전환하는 알약 칩 스위치. */
export function ThinkingPresetToggle({ value, onChange }: ThinkingPresetToggleProps) {
  const enabled = value === "postthink_b512g";

  return (
    <button
      type="button"
      role="switch"
      aria-checked={enabled}
      aria-label="Thinking 모드"
      data-preset={value}
      title={
        enabled
          ? "Thinking 켜짐 · 공시 근거를 단계적으로 검산해 정확도를 높입니다"
          : "Thinking 꺼짐 · 핵심 근거를 바탕으로 빠르게 답변합니다"
      }
      onClick={() => onChange(enabled ? "p0lock" : "postthink_b512g")}
      className={`inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition-colors select-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] dark:focus-visible:outline-[#56a8c8] sm:min-h-8 ${
        enabled
          ? "border-[#1d4354]/30 bg-[#e9f2f6] text-[#1d4354] hover:border-[#1d4354]/45 hover:bg-[#dfecf2] dark:border-[#56a8c8]/40 dark:bg-[rgba(86,168,200,0.16)] dark:text-[#7cc4df] dark:hover:border-[#56a8c8]/55 dark:hover:bg-[rgba(86,168,200,0.22)]"
          : "border-slate-200/90 bg-transparent text-slate-500 hover:border-slate-300 hover:bg-slate-50 hover:text-slate-800 dark:border-[#243242] dark:text-[#94a3b8] dark:hover:border-[#334457] dark:hover:bg-[#1e2b3a] dark:hover:text-[#e6edf3]"
      }`}
    >
      <Brain
        className={`size-3.5 shrink-0 transition-colors ${
          enabled
            ? "text-[#1d4354] dark:text-[#7cc4df]"
            : "text-slate-400 dark:text-[#8b9cb0]"
        }`}
        aria-hidden="true"
      />
      <span>Thinking</span>
      <span
        aria-hidden="true"
        className={`size-1.5 shrink-0 rounded-full transition-colors ${
          enabled
            ? "bg-[#1d4354] dark:bg-[#56a8c8]"
            : "bg-slate-300 dark:bg-[#334457]"
        }`}
      />
    </button>
  );
}
