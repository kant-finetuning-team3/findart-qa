import { useEffect, useRef, type RefObject } from "react";
import { X } from "lucide-react";

interface RagUsageGuideDialogProps {
  brandName: string;
  scopeSummary: string;
  enableDocumentManager?: boolean;
  triggerRef: RefObject<HTMLButtonElement | null>;
  onClose: () => void;
}

export function RagUsageGuideDialog({
  brandName,
  scopeSummary,
  triggerRef,
  onClose,
}: RagUsageGuideDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const trigger = triggerRef.current;
    if (!dialog.open) dialog.showModal();
    closeRef.current?.focus({ preventScroll: true });
    return () => {
      if (dialog.open) dialog.close();
      queueMicrotask(() => {
        if (trigger?.isConnected) trigger.focus({ preventScroll: true });
      });
    };
  }, [triggerRef]);

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="rag-usage-guide-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className="m-auto w-[min(520px,calc(100%-32px))] max-h-[88dvh] overflow-hidden rounded-2xl border border-slate-300 bg-white p-0 text-slate-900 shadow-2xl backdrop:bg-slate-950/50 open:flex open:flex-col dark:border-[#334457] dark:bg-[#111922] dark:text-[#e6edf3] dark:shadow-black/60 dark:backdrop:bg-black/70"
    >
      <header className="flex items-center justify-between gap-4 border-b border-slate-200 px-4 py-3 dark:border-[#243242]">
        <h2
          id="rag-usage-guide-title"
          className="text-[15px] font-semibold text-slate-900 dark:text-[#e6edf3]"
        >
          사용 안내
        </h2>
        <button
          ref={closeRef}
          type="button"
          onClick={onClose}
          aria-label="사용 안내 닫기"
          className="inline-flex min-h-9 min-w-9 cursor-pointer items-center justify-center rounded-lg text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-950 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--kit-primary)] sm:min-h-8 sm:min-w-8 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
        >
          <X className="size-4" aria-hidden="true" />
        </button>
      </header>

      <div className="grid gap-4 overflow-y-auto px-4 py-4 text-[14px] leading-[1.65] text-slate-700 dark:text-[#cbd5e1]">
        <section className="grid gap-1">
          <h3 className="text-[13px] font-semibold text-slate-900 dark:text-[#e6edf3]">
            질문할 수 있는 범위
          </h3>
          <p>
            {brandName}에 수록된 기업 공시 문서를 바탕으로{" "}
            <strong className="font-semibold text-slate-900 dark:text-[#f1f5f9]">
              {scopeSummary}
            </strong>{" "}
            항목의 사실과 수치를 근거 원문과 함께 안내합니다.
          </p>
        </section>

        <section className="grid gap-1">
          <h3 className="text-[13px] font-semibold text-slate-900 dark:text-[#e6edf3]">
            더 정확하게 묻는 방법
          </h3>
          <p>기업명, 공시 종류, 기준 연도나 지표 이름을 함께 적어 주시면 원하는 항목을 더 정확히 찾아드립니다.</p>
          <p className="rounded-lg border border-transparent bg-slate-50 px-3 py-2 text-xs text-slate-600 dark:border-[#243242] dark:bg-[#16202b] dark:text-[#cbd5e1]">
            예: “삼성전자의 최근 공시된 주주환원 및 배당 정책 핵심 내용을 알려주세요.”
          </p>
        </section>

        <section className="grid gap-1">
          <h3 className="text-[13px] font-semibold text-slate-900 dark:text-[#e6edf3]">
            알아두실 점
          </h3>
          <ul className="list-disc space-y-1.5 pl-5 text-[13px] leading-[1.6]">
            <li>답변 하단의 ‘참고한 원문’ 카드를 누르면 오른쪽에서 해당 공시 원문과 근거 구간을 바로 확인할 수 있습니다.</li>
            <li>이전 대화 맥락을 이어서 후속 질문을 할 수 있으며, 왼쪽 목록에서 언제든 새 대화를 시작할 수 있습니다.</li>
            <li>주민등록번호, 전화번호, 계좌번호, 카드번호 등 개인정보는 입력하지 마세요.</li>
            <li>본 서비스는 공시 사실 확인을 돕는 참고 도구이며 투자 자문이나 매매 추천을 제공하지 않습니다.</li>
          </ul>
        </section>
      </div>
    </dialog>
  );
}
