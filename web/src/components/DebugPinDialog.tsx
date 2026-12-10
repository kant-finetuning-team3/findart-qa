import { useEffect, useRef, useState } from "react";
import { Lock, X } from "lucide-react";
import { RagApiError, verifyDebugPin } from "@/lib/rag-api";

export interface DebugPinDialogProps {
  onVerified: (pin: string) => void;
  onClose: () => void;
}

export function DebugPinDialog({ onVerified, onClose }: DebugPinDialogProps) {
  const [pin, setPin] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = pin.trim();
    if (!trimmed) {
      setErrorMessage("비밀번호를 입력해 주세요.");
      inputRef.current?.focus();
      return;
    }

    setSubmitting(true);
    setErrorMessage("");
    try {
      const res = await verifyDebugPin(trimmed);
      if (res.ok) {
        onVerified(trimmed);
      } else {
        setErrorMessage("비밀번호가 일치하지 않습니다. 다시 확인해 주세요.");
        inputRef.current?.select();
      }
    } catch (err) {
      if (err instanceof RagApiError && err.status === 403) {
        setErrorMessage("비밀번호가 일치하지 않습니다. 다시 확인해 주세요.");
      } else if (err instanceof RagApiError && err.status === 429) {
        setErrorMessage("비밀번호 입력 시도가 너무 많습니다. 잠시 후 다시 시도해 주세요.");
      } else {
        setErrorMessage("확인 중 일시적인 오류가 발생했습니다. 다시 시도해 주세요.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="debug-pin-dialog-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/40 px-4 dark:bg-black/65"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-[360px] rounded-xl border border-slate-200 bg-white p-4 shadow-lg dark:border-[#243242] dark:bg-[#111922]">
        <div className="flex items-start justify-between gap-2.5">
          <div className="flex items-center gap-2">
            <span className="grid size-7 shrink-0 place-items-center rounded-lg bg-[#e9f2f6] text-[#1d4354] dark:bg-[rgba(86,168,200,0.16)] dark:text-[#7cc4df]">
              <Lock className="size-3.5" aria-hidden="true" />
            </span>
            <div>
              <h2 id="debug-pin-dialog-title" className="text-[13.5px] font-bold leading-snug text-slate-950 dark:text-[#e6edf3]">
                점검 모드 활성화
              </h2>
              <p className="text-[11.5px] leading-snug text-slate-500 dark:text-[#94a3b8]">
                운영자 비밀번호를 입력하면 진단 정보와 프로파일 전환이 열립니다.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="닫기"
            className="inline-flex min-h-7 min-w-7 shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900 focus-visible:outline-2 focus-visible:outline-offset-2 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-3.5 grid gap-2.5">
          <div>
            <label htmlFor="findart-debug-pin" className="sr-only">
              점검 모드 비밀번호
            </label>
            <input
              id="findart-debug-pin"
              ref={inputRef}
              type="password"
              autoComplete="off"
              value={pin}
              onChange={(e) => {
                setPin(e.target.value);
                if (errorMessage) setErrorMessage("");
              }}
              placeholder="비밀번호 입력"
              className="h-9 w-full rounded-lg border border-slate-300 bg-white px-3 text-[13px] text-slate-900 placeholder:text-slate-400 focus:border-[#1d4354] focus:outline-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] dark:border-[#334457] dark:bg-[#16202b] dark:text-[#e6edf3] dark:placeholder:text-[#64748b] dark:focus:border-[#56a8c8] dark:focus-visible:outline-[#56a8c8]"
            />
            {errorMessage ? (
              <p role="alert" className="mt-1.5 text-[11.5px] font-medium text-[#b91c1c] dark:text-red-300">
                {errorMessage}
              </p>
            ) : null}
          </div>

          <div className="flex items-center justify-end gap-1.5">
            <button
              type="button"
              onClick={onClose}
              className="inline-flex h-8 cursor-pointer items-center rounded-lg px-3 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 focus-visible:outline-2 focus-visible:outline-offset-2 dark:text-[#94a3b8] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]"
            >
              취소
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex h-8 cursor-pointer items-center rounded-lg bg-[#1d4354] px-3.5 text-xs font-semibold text-white transition-colors hover:bg-[#14303d] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1d4354] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-[#21536a] dark:hover:bg-[#296580] dark:focus-visible:outline-[#56a8c8]"
            >
              {submitting ? "확인 중…" : "활성화"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
