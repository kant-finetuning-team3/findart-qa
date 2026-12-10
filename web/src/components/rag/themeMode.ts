import { useCallback, useEffect, useState } from "react";

/** 사용자가 선택할 수 있는 테마 모드 */
export type ThemeMode = "system" | "light" | "dark";

/** 실제로 화면에 적용되는 해석된 테마 */
export type ResolvedTheme = "light" | "dark";

/** localStorage 호환 최소 인터페이스 */
export interface ThemeStorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

/** matchMedia 반환 객체 최소 인터페이스 */
export interface ThemeMediaQueryListLike {
  matches: boolean;
  addEventListener?: (
    type: "change",
    listener: (event: { matches: boolean }) => void,
  ) => void;
  removeEventListener?: (
    type: "change",
    listener: (event: { matches: boolean }) => void,
  ) => void;
  addListener?: (listener: (event: { matches: boolean }) => void) => void;
  removeListener?: (listener: (event: { matches: boolean }) => void) => void;
}

/** document.documentElement 호환 최소 인터페이스 */
export interface ThemeDocumentElementLike {
  classList: {
    toggle(token: string, force?: boolean): boolean;
    contains?(token: string): boolean;
  };
  dataset: Record<string, string | undefined>;
  style: {
    colorScheme: string;
  };
}

export const THEME_STORAGE_KEY = "kit-theme-mode";
export const DEFAULT_THEME_MODE: ThemeMode = "system";
export const DARK_MEDIA_QUERY = "(prefers-color-scheme: dark)";

const sameTabListeners = new Map<string, Set<(mode: ThemeMode) => void>>();

function notifySameTab(storageKey: string, mode: ThemeMode): void {
  const listeners = sameTabListeners.get(storageKey);
  if (!listeners) return;
  for (const listener of listeners) {
    listener(mode);
  }
}

function subscribeSameTab(
  storageKey: string,
  listener: (mode: ThemeMode) => void,
): () => void {
  let listeners = sameTabListeners.get(storageKey);
  if (!listeners) {
    listeners = new Set();
    sameTabListeners.set(storageKey, listeners);
  }
  listeners.add(listener);
  return () => {
    listeners?.delete(listener);
    if (listeners && listeners.size === 0) {
      sameTabListeners.delete(storageKey);
    }
  };
}

function getDefaultStorage(): ThemeStorageLike | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function getDefaultMatchMedia():
  | ((query: string) => ThemeMediaQueryListLike)
  | null {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return null;
  }
  return (query: string) => window.matchMedia(query);
}

function getDefaultRoot(): ThemeDocumentElementLike | null {
  if (typeof document === "undefined") return null;
  return document.documentElement;
}

/** 값이 유효한 ThemeMode인지 판별한다. */
export function isThemeMode(value: unknown): value is ThemeMode {
  return value === "system" || value === "light" || value === "dark";
}

/** 유효하지 않은 입력은 기본값("system")으로 정규화한다. */
export function normalizeThemeMode(value: unknown): ThemeMode {
  return isThemeMode(value) ? value : DEFAULT_THEME_MODE;
}

/** 스토리지에서 저장된 테마 모드를 안전하게 읽는다. */
export function readStoredThemeMode(
  storage: ThemeStorageLike | null | undefined = getDefaultStorage(),
  key: string = THEME_STORAGE_KEY,
): ThemeMode {
  if (!storage) return DEFAULT_THEME_MODE;
  try {
    return normalizeThemeMode(storage.getItem(key));
  } catch {
    return DEFAULT_THEME_MODE;
  }
}

/** 스토리지에 테마 모드를 안전하게 저장한다. */
export function writeStoredThemeMode(
  mode: ThemeMode,
  storage: ThemeStorageLike | null | undefined = getDefaultStorage(),
  key: string = THEME_STORAGE_KEY,
): boolean {
  if (!storage) return false;
  try {
    storage.setItem(key, normalizeThemeMode(mode));
    return true;
  } catch {
    return false;
  }
}

/** 현재 OS의 prefers-color-scheme 설정을 조회한다. */
export function getSystemTheme(
  matchMediaFn:
    | ((query: string) => ThemeMediaQueryListLike)
    | null
    | undefined = getDefaultMatchMedia(),
): ResolvedTheme {
  if (!matchMediaFn) return "light";
  try {
    return matchMediaFn(DARK_MEDIA_QUERY).matches ? "dark" : "light";
  } catch {
    return "light";
  }
}

/** 선택된 모드와 OS 테마를 결합해 실제 적용 테마를 계산한다. */
export function resolveTheme(
  mode: ThemeMode,
  systemTheme: ResolvedTheme,
): ResolvedTheme {
  return mode === "system" ? systemTheme : mode;
}

function runWithoutTransitions(
  root: ThemeDocumentElementLike,
  fn: () => void,
): void {
  if (
    typeof document === "undefined" ||
    root !== document.documentElement ||
    !document.head ||
    typeof document.createElement !== "function"
  ) {
    fn();
    return;
  }

  const style = document.createElement("style");
  style.textContent = "*, *::before, *::after { transition: none !important; }";
  document.head.appendChild(style);
  try {
    fn();
    if (typeof window !== "undefined" && typeof window.getComputedStyle === "function") {
      void window.getComputedStyle(document.body || document.documentElement).opacity;
    }
  } finally {
    const cleanup = () => {
      style.remove();
    };
    if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(() => cleanup());
    } else {
      cleanup();
    }
  }
}

/** <html> 루트 요소에 .dark 클래스, data 속성, color-scheme을 동기화한다. */
export function applyThemeToDocument(
  mode: ThemeMode,
  resolvedTheme: ResolvedTheme,
  root: ThemeDocumentElementLike | null | undefined = getDefaultRoot(),
): void {
  if (!root) return;
  const nextIsDark = resolvedTheme === "dark";
  const wasDark =
    typeof root.classList.contains === "function"
      ? root.classList.contains("dark")
      : null;

  const apply = () => {
    root.classList.toggle("dark", nextIsDark);
    root.dataset.themeMode = mode;
    root.dataset.resolvedTheme = resolvedTheme;
    root.style.colorScheme = resolvedTheme;
  };

  if (wasDark !== null && wasDark !== nextIsDark) {
    runWithoutTransitions(root, apply);
  } else {
    apply();
  }
}

/** 테마 모드의 한국어 표시명을 반환한다. */
export function getThemeModeLabel(mode: ThemeMode): string {
  switch (mode) {
    case "system":
      return "시스템 설정";
    case "light":
      return "라이트";
    case "dark":
      return "다크";
  }
}

/** 해석된 테마의 한국어 표시명을 반환한다. */
export function getResolvedThemeLabel(theme: ResolvedTheme): string {
  return theme === "dark" ? "다크" : "라이트";
}

export interface UseThemeModeResult {
  mode: ThemeMode;
  resolvedTheme: ResolvedTheme;
  systemTheme: ResolvedTheme;
  setMode: (nextMode: ThemeMode) => void;
}

/**
 * OS prefers-color-scheme 실시간 변경과 localStorage(다중 탭 포함)를
 * 동기화하는 테마 상태 훅.
 */
export function useThemeMode(
  storageKey: string = THEME_STORAGE_KEY,
): UseThemeModeResult {
  const [mode, setModeState] = useState<ThemeMode>(() =>
    readStoredThemeMode(getDefaultStorage(), storageKey),
  );
  const [systemTheme, setSystemTheme] = useState<ResolvedTheme>(() =>
    getSystemTheme(getDefaultMatchMedia()),
  );

  const resolvedTheme = resolveTheme(mode, systemTheme);

  // DOM 루트 요소 동기화
  useEffect(() => {
    applyThemeToDocument(mode, resolvedTheme);
  }, [mode, resolvedTheme]);

  // OS 테마 실시간 변경 구독
  useEffect(() => {
    const matchMediaFn = getDefaultMatchMedia();
    if (!matchMediaFn) return;
    const mediaQuery = matchMediaFn(DARK_MEDIA_QUERY);
    const syncFromMedia = (event: { matches: boolean }) => {
      setSystemTheme(event.matches ? "dark" : "light");
    };
    setSystemTheme(mediaQuery.matches ? "dark" : "light");

    if (typeof mediaQuery.addEventListener === "function") {
      mediaQuery.addEventListener("change", syncFromMedia);
      return () => {
        mediaQuery.removeEventListener?.("change", syncFromMedia);
      };
    }
    if (typeof mediaQuery.addListener === "function") {
      mediaQuery.addListener(syncFromMedia);
      return () => {
        mediaQuery.removeListener?.(syncFromMedia);
      };
    }
    return undefined;
  }, []);

  // 같은 탭 내 다른 인스턴스 및 다른 탭 storage 이벤트 동기화
  useEffect(() => {
    const unsubscribeSameTab = subscribeSameTab(storageKey, (nextMode) => {
      setModeState(nextMode);
    });
    if (typeof window === "undefined") {
      return unsubscribeSameTab;
    }
    const handleStorage = (event: StorageEvent) => {
      if (event.key !== null && event.key !== storageKey) return;
      setModeState(readStoredThemeMode(getDefaultStorage(), storageKey));
    };
    window.addEventListener("storage", handleStorage);
    return () => {
      unsubscribeSameTab();
      window.removeEventListener("storage", handleStorage);
    };
  }, [storageKey]);

  const setMode = useCallback(
    (nextMode: ThemeMode) => {
      const normalized = normalizeThemeMode(nextMode);
      const nextResolved = resolveTheme(
        normalized,
        getSystemTheme(getDefaultMatchMedia()),
      );
      writeStoredThemeMode(normalized, getDefaultStorage(), storageKey);
      applyThemeToDocument(normalized, nextResolved);
      setModeState(normalized);
      notifySameTab(storageKey, normalized);
    },
    [storageKey],
  );

  return {
    mode,
    resolvedTheme,
    systemTheme,
    setMode,
  };
}
