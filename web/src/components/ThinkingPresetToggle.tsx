import type { PublicThinkingPreset } from "@/lib/rag-api";

export interface ThinkingPresetToggleProps {
  value: PublicThinkingPreset;
  onChange: (preset: PublicThinkingPreset) => void;
}

const PRESET_ITEMS: ReadonlyArray<{
  value: PublicThinkingPreset;
  label: string;
  title: string;
}> = [
  {
    value: "postthink_b512g",
    label: "정밀 분석",
    title: "공시 근거를 단계적으로 검산해 정확도를 높입니다",
  },
  {
    value: "p0lock",
    label: "빠른 답변",
    title: "핵심 근거를 바탕으로 빠르게 답변합니다",
  },
];

/** 일반 모드 채팅 입력창에서 정밀 분석/빠른 답변 안전 프리셋을 전환하는 세그먼트 토글. */
export function ThinkingPresetToggle({ value, onChange }: ThinkingPresetToggleProps) {
  return (
    <div
      role="group"
      aria-label="답변 방식 선택"
      className="inline-flex max-w-full items-center rounded-lg border border-slate-200 bg-[#f4f7f9] p-0.5"
    >
      {PRESET_ITEMS.map((item) => {
        const active = value === item.value;
        return (
          <button
            key={item.value}
            type="button"
            data-preset={item.value}
            aria-pressed={active}
            title={item.title}
            onClick={() => onChange(item.value)}
            className={`inline-flex min-h-9 cursor-pointer items-center justify-center rounded-[6px] px-2.5 text-xs transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] ${
              active
                ? "bg-[#1d4354] font-semibold text-white"
                : "font-medium text-slate-600 hover:bg-white/80 hover:text-slate-900"
            }`}
          >
            {item.label}
          </button>
        );
      })}
    </div>
  );
}
