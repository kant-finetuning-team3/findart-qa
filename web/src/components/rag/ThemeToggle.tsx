import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type RefObject,
} from "react";
import { Check, Monitor, Moon, Sun } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  THEME_STORAGE_KEY,
  getResolvedThemeLabel,
  getThemeModeLabel,
  useThemeMode,
  type ResolvedTheme,
  type ThemeMode,
} from "./themeMode";

export interface ThemeMenuOption {
  value: ThemeMode;
  label: string;
}

/** 테마 팝오버 3옵션 목록 */
export const THEME_MENU_OPTIONS: readonly ThemeMenuOption[] = [
  { value: "system", label: "시스템 설정" },
  { value: "light", label: "라이트" },
  { value: "dark", label: "다크" },
] as const;

/** 메뉴 키보드 탐색 시 다음 포커스 인덱스를 계산한다. */
export function getNextThemeMenuIndex(
  currentIndex: number,
  key: string,
  total: number,
): number | null {
  if (total <= 0) return null;
  switch (key) {
    case "ArrowDown":
      return (currentIndex + 1 + total) % total;
    case "ArrowUp":
      return (currentIndex - 1 + total) % total;
    case "Home":
      return 0;
    case "End":
      return total - 1;
    default:
      return null;
  }
}

export interface ThemeToggleMenuProps {
  id: string;
  mode: ThemeMode;
  align: "start" | "end";
  onSelect: (mode: ThemeMode) => void;
  onKeyDown: (event: ReactKeyboardEvent<HTMLDivElement>) => void;
  registerItemRef: (index: number, element: HTMLButtonElement | null) => void;
}

function OptionIcon({ mode }: { mode: ThemeMode }) {
  switch (mode) {
    case "system":
      return <Monitor className="size-4 shrink-0" aria-hidden="true" />;
    case "light":
      return <Sun className="size-4 shrink-0" aria-hidden="true" />;
    case "dark":
      return <Moon className="size-4 shrink-0" aria-hidden="true" />;
  }
}

/** 테마 선택 팝오버 메뉴(role="menu" / role="menuitemradio") */
export function ThemeToggleMenu({
  id,
  mode,
  align,
  onSelect,
  onKeyDown,
  registerItemRef,
}: ThemeToggleMenuProps) {
  return (
    <div
      id={id}
      role="menu"
      aria-label="화면 테마 선택"
      onKeyDown={onKeyDown}
      className={cn(
        "absolute top-full z-50 mt-2 min-w-[160px] rounded-xl border border-slate-200 bg-white p-1 text-slate-800 shadow-lg dark:border-[#243242] dark:bg-[#16202b] dark:text-[#e6edf3] dark:shadow-black/40",
        align === "start" ? "left-0" : "right-0",
      )}
    >
      {THEME_MENU_OPTIONS.map((option, index) => {
        const checked = mode === option.value;
        return (
          <button
            key={option.value}
            ref={(el) => registerItemRef(index, el)}
            type="button"
            role="menuitemradio"
            data-theme-option={option.value}
            aria-checked={checked}
            onClick={() => onSelect(option.value)}
            className={cn(
              "flex w-full cursor-pointer items-center justify-between gap-3 rounded-lg px-3 py-2 text-left text-sm transition-colors focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[var(--kit-primary)]",
              checked
                ? "bg-[#e9f2f6] font-semibold text-[#1d4354] dark:bg-[rgba(86,168,200,0.14)] dark:text-[#56a8c8]"
                : "text-slate-700 hover:bg-slate-100 hover:text-slate-950 dark:text-[#e6edf3] dark:hover:bg-[#1e2b3a] dark:hover:text-white",
            )}
          >
            <span className="inline-flex items-center gap-2.5">
              <OptionIcon mode={option.value} />
              <span>{option.label}</span>
            </span>
            <Check
              className={cn(
                "size-4 shrink-0 transition-opacity",
                checked ? "opacity-100" : "opacity-0",
              )}
              aria-hidden="true"
            />
          </button>
        );
      })}
    </div>
  );
}

export interface ThemeToggleViewProps {
  mode: ThemeMode;
  resolvedTheme: ResolvedTheme;
  open: boolean;
  menuId: string;
  align: "start" | "end";
  className?: string;
  onToggle: () => void;
  onSelect: (mode: ThemeMode) => void;
  onTriggerKeyDown: (event: ReactKeyboardEvent<HTMLButtonElement>) => void;
  onMenuKeyDown: (event: ReactKeyboardEvent<HTMLDivElement>) => void;
  containerRef?: RefObject<HTMLDivElement | null>;
  triggerRef?: RefObject<HTMLButtonElement | null>;
  registerItemRef: (index: number, element: HTMLButtonElement | null) => void;
}

/** 트리거 버튼과 팝오버 메뉴를 렌더하는 순수 프레젠테이션 뷰 */
export function ThemeToggleView({
  mode,
  resolvedTheme,
  open,
  menuId,
  align,
  className,
  onToggle,
  onSelect,
  onTriggerKeyDown,
  onMenuKeyDown,
  containerRef,
  triggerRef,
  registerItemRef,
}: ThemeToggleViewProps) {
  const currentSummary =
    mode === "system"
      ? `${getThemeModeLabel(mode)} · ${getResolvedThemeLabel(resolvedTheme)}`
      : getThemeModeLabel(mode);
  const triggerLabel = `화면 테마 변경 (현재: ${currentSummary})`;

  return (
    <div ref={containerRef} className="relative inline-flex">
      <button
        ref={triggerRef}
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        aria-label={triggerLabel}
        title={triggerLabel}
        data-theme-mode={mode}
        data-resolved-theme={resolvedTheme}
        onClick={onToggle}
        onKeyDown={onTriggerKeyDown}
        className={cn(
          "inline-flex min-h-9 min-w-9 cursor-pointer items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-950 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--kit-primary)] dark:border-[#243242] dark:bg-[#111922] dark:text-[#e6edf3] dark:hover:bg-[#16202b] dark:hover:text-white",
          className,
        )}
      >
        {resolvedTheme === "dark" ? (
          <Moon className="size-4" aria-hidden="true" />
        ) : (
          <Sun className="size-4" aria-hidden="true" />
        )}
      </button>

      {open ? (
        <ThemeToggleMenu
          id={menuId}
          mode={mode}
          align={align}
          onSelect={onSelect}
          onKeyDown={onMenuKeyDown}
          registerItemRef={registerItemRef}
        />
      ) : null}
    </div>
  );
}

export interface ThemeToggleProps {
  /** 외부 제어 모드(생략 시 useThemeMode로 자동 관리) */
  mode?: ThemeMode;
  /** 외부 제어 적용 밝기 */
  resolvedTheme?: ResolvedTheme;
  /** 모드 변경 콜백 */
  onModeChange?: (mode: ThemeMode) => void;
  /** 초기 메뉴 열림 여부(기본 false) */
  defaultOpen?: boolean;
  /** 팝오버 정렬 방향(기본 "end") */
  align?: "start" | "end";
  /** 트리거 버튼 추가 클래스 */
  className?: string;
  /** localStorage 키(기본 THEME_STORAGE_KEY) */
  storageKey?: string;
}

/**
 * 헤더 우측 끝에 배치되는 테마 전환 팝오버 버튼.
 * 현재 적용 밝기 아이콘(Sun/Moon)을 표시하고 클릭 시
 * 시스템 설정 / 라이트 / 다크 3옵션 메뉴를 연다.
 */
export function ThemeToggle({
  mode: controlledMode,
  resolvedTheme: controlledResolvedTheme,
  onModeChange,
  defaultOpen = false,
  align = "end",
  className,
  storageKey = THEME_STORAGE_KEY,
}: ThemeToggleProps = {}) {
  const internal = useThemeMode(storageKey);
  const mode = controlledMode ?? internal.mode;
  const resolvedTheme =
    controlledResolvedTheme ??
    (controlledMode !== undefined && controlledMode !== "system"
      ? controlledMode
      : internal.resolvedTheme);

  const [open, setOpen] = useState(defaultOpen);
  const menuId = useId();
  const containerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const pendingFocusIndexRef = useRef<number | null>(null);

  const closeMenu = useCallback((restoreFocus: boolean) => {
    setOpen(false);
    if (restoreFocus) {
      queueMicrotask(() => {
        if (triggerRef.current?.isConnected) {
          triggerRef.current.focus({ preventScroll: true });
        }
      });
    }
  }, []);

  const handleSelect = useCallback(
    (nextMode: ThemeMode) => {
      if (controlledMode === undefined) {
        internal.setMode(nextMode);
      }
      onModeChange?.(nextMode);
      closeMenu(true);
    },
    [closeMenu, controlledMode, internal, onModeChange],
  );

  // 메뉴 열림 시 선택된 항목(또는 지정된 인덱스)에 포커스 이동
  useEffect(() => {
    if (!open) return;
    const requestedIndex = pendingFocusIndexRef.current;
    pendingFocusIndexRef.current = null;
    const activeIndex = THEME_MENU_OPTIONS.findIndex((opt) => opt.value === mode);
    const targetIndex =
      requestedIndex !== null ? requestedIndex : activeIndex >= 0 ? activeIndex : 0;
    const target = itemRefs.current[targetIndex];
    target?.focus({ preventScroll: true });
  }, [open, mode]);

  // 외부 클릭 및 전역 Escape 처리
  useEffect(() => {
    if (!open || typeof document === "undefined") return;

    const handlePointerDown = (event: MouseEvent | PointerEvent) => {
      const target = event.target as Node | null;
      if (!target) return;
      if (containerRef.current && !containerRef.current.contains(target)) {
        closeMenu(false);
      }
    };

    const handleDocumentKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeMenu(true);
      }
    };

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleDocumentKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleDocumentKeyDown);
    };
  }, [closeMenu, open]);

  const handleTriggerKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      pendingFocusIndexRef.current = 0;
      setOpen(true);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      pendingFocusIndexRef.current = THEME_MENU_OPTIONS.length - 1;
      setOpen(true);
    } else if (event.key === "Escape" && open) {
      event.preventDefault();
      closeMenu(true);
    }
  };

  const handleMenuKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      closeMenu(true);
      return;
    }
    if (event.key === "Tab") {
      closeMenu(false);
      return;
    }

    const activeElement =
      typeof document !== "undefined" ? document.activeElement : null;
    const currentIndex = Math.max(
      0,
      itemRefs.current.findIndex((el) => el === activeElement),
    );
    const nextIndex = getNextThemeMenuIndex(
      currentIndex,
      event.key,
      THEME_MENU_OPTIONS.length,
    );
    if (nextIndex !== null) {
      event.preventDefault();
      itemRefs.current[nextIndex]?.focus({ preventScroll: true });
    }
  };

  return (
    <ThemeToggleView
      mode={mode}
      resolvedTheme={resolvedTheme}
      open={open}
      menuId={menuId}
      align={align}
      className={className}
      onToggle={() => setOpen((prev) => !prev)}
      onSelect={handleSelect}
      onTriggerKeyDown={handleTriggerKeyDown}
      onMenuKeyDown={handleMenuKeyDown}
      containerRef={containerRef}
      triggerRef={triggerRef}
      registerItemRef={(index, el) => {
        itemRefs.current[index] = el;
      }}
    />
  );
}
