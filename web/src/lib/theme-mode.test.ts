import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_THEME_MODE,
  RAG_THEME_PRESETS,
  THEME_STORAGE_KEY,
  ThemeToggle,
  applyThemeToDocument,
  buildRagThemeScopeVars,
  getSystemTheme,
  isThemeMode,
  normalizeThemeMode,
  readStoredThemeMode,
  resolveTheme,
  useThemeMode,
  writeStoredThemeMode,
  type RagThemeConfig,
  type ThemeDocumentElementLike,
  type ThemeStorageLike,
} from "@/components/rag";

function createMemoryStorage(initial: Record<string, string> = {}): ThemeStorageLike & {
  store: Map<string, string>;
} {
  const store = new Map<string, string>(Object.entries(initial));
  return {
    store,
    getItem(key) {
      return store.has(key) ? (store.get(key) ?? null) : null;
    },
    setItem(key, value) {
      store.set(key, value);
    },
  };
}

function createFakeRoot(): ThemeDocumentElementLike & { classes: Set<string> } {
  const classes = new Set<string>();
  return {
    classes,
    classList: {
      toggle(token: string, force?: boolean) {
        if (force === undefined) {
          if (classes.has(token)) {
            classes.delete(token);
            return false;
          }
          classes.add(token);
          return true;
        }
        if (force) {
          classes.add(token);
          return true;
        }
        classes.delete(token);
        return false;
      },
      contains(token: string) {
        return classes.has(token);
      },
    },
    dataset: {},
    style: { colorScheme: "" },
  };
}

test("기본 테마 모드는 system이며 유효하지 않은 값은 system으로 폴백한다", () => {
  assert.equal(DEFAULT_THEME_MODE, "system");
  assert.equal(THEME_STORAGE_KEY, "kit-theme-mode");

  assert.equal(isThemeMode("system"), true);
  assert.equal(isThemeMode("light"), true);
  assert.equal(isThemeMode("dark"), true);
  assert.equal(isThemeMode("auto"), false);
  assert.equal(isThemeMode(null), false);

  assert.equal(normalizeThemeMode("dark"), "dark");
  assert.equal(normalizeThemeMode("light"), "light");
  assert.equal(normalizeThemeMode("system"), "system");
  assert.equal(normalizeThemeMode("invalid"), "system");
  assert.equal(normalizeThemeMode(undefined), "system");
});

test("resolveTheme는 system 모드에서 OS 설정을 추종하고 수동 모드에서는 선택값을 우선한다", () => {
  assert.equal(resolveTheme("system", "dark"), "dark");
  assert.equal(resolveTheme("system", "light"), "light");
  assert.equal(resolveTheme("light", "dark"), "light");
  assert.equal(resolveTheme("dark", "light"), "dark");
});

test("getSystemTheme는 matchMedia 결과에 따라 dark 또는 light를 반환하고 미지원 시 light로 폴백한다", () => {
  assert.equal(
    getSystemTheme(() => ({ matches: true })),
    "dark",
  );
  assert.equal(
    getSystemTheme(() => ({ matches: false })),
    "light",
  );
  assert.equal(getSystemTheme(null), "light");
});

test("스토리지 읽기·쓰기는 유효 값 저장 및 예외·손상 값 발생 시 안전하게 system으로 폴백한다", () => {
  const memory = createMemoryStorage();
  assert.equal(readStoredThemeMode(memory), "system");

  assert.equal(writeStoredThemeMode("dark", memory), true);
  assert.equal(memory.store.get(THEME_STORAGE_KEY), "dark");
  assert.equal(readStoredThemeMode(memory), "dark");

  const corrupted = createMemoryStorage({ [THEME_STORAGE_KEY]: "sepia" });
  assert.equal(readStoredThemeMode(corrupted), "system");

  const throwingStorage: ThemeStorageLike = {
    getItem() {
      throw new Error("SecurityError");
    },
    setItem() {
      throw new Error("QuotaExceededError");
    },
  };
  assert.equal(readStoredThemeMode(throwingStorage), "system");
  assert.equal(writeStoredThemeMode("light", throwingStorage), false);
});

test("applyThemeToDocument는 html .dark 클래스, data 속성, color-scheme을 일관되게 동기화한다", () => {
  const root = createFakeRoot();

  applyThemeToDocument("system", "dark", root);
  assert.equal(root.classes.has("dark"), true);
  assert.equal(root.dataset.themeMode, "system");
  assert.equal(root.dataset.resolvedTheme, "dark");
  assert.equal(root.style.colorScheme, "dark");

  applyThemeToDocument("light", "light", root);
  assert.equal(root.classes.has("dark"), false);
  assert.equal(root.dataset.themeMode, "light");
  assert.equal(root.dataset.resolvedTheme, "light");
  assert.equal(root.style.colorScheme, "light");
});

test("RAG_THEME_PRESETS와 rag 배럴은 navy·forest 다크 쌍 및 테마 심볼을 공개한다", () => {
  assert.equal(typeof ThemeToggle, "function");
  assert.equal(typeof useThemeMode, "function");

  for (const preset of [RAG_THEME_PRESETS.navy, RAG_THEME_PRESETS.forest]) {
    assert.ok(preset.accentFill);
    assert.ok(preset.dark);
    assert.ok(preset.dark.accent);
    assert.ok(preset.dark.accentFill);
    assert.ok(preset.dark.accentHover);
    assert.ok(preset.dark.accentSoft);
    assert.ok(preset.dark.userBubbleBg);
    assert.ok(preset.dark.canvasBg);
    assert.notEqual(preset.dark.canvasBg, preset.canvasBg);
    assert.notEqual(preset.dark.accent, preset.accent);
  }
});

test("buildRagThemeScopeVars는 라이트·다크 CSS 변수 스코프와 accentFill 폴백을 생성한다", () => {
  const navy = RAG_THEME_PRESETS.navy;
  const navyVars = buildRagThemeScopeVars(navy);
  assert.equal(navyVars["--rag-light-accent"], navy.accent);
  assert.equal(navyVars["--rag-light-accent-fill"], navy.accentFill);
  assert.equal(navyVars["--rag-light-canvas"], navy.canvasBg);
  assert.equal(navyVars["--rag-dark-accent"], navy.dark?.accent);
  assert.equal(navyVars["--rag-dark-accent-fill"], navy.dark?.accentFill);
  assert.equal(navyVars["--rag-dark-accent-hover"], navy.dark?.accentHover);
  assert.equal(navyVars["--rag-dark-accent-soft"], navy.dark?.accentSoft);
  assert.equal(navyVars["--rag-dark-user-bubble"], navy.dark?.userBubbleBg);
  assert.equal(navyVars["--rag-dark-canvas"], navy.dark?.canvasBg);

  const customTheme: RagThemeConfig = {
    accent: "#224466",
    accentHover: "#1a334d",
    accentSoft: "#e6eef5",
    userBubbleBg: "#edf3f7",
    canvasBg: "#f6f8fa",
  };
  const customVars = buildRagThemeScopeVars(customTheme);
  assert.equal(customVars["--rag-light-accent-fill"], "#224466");
  assert.equal(customVars["--rag-dark-accent"], "#224466");
  assert.equal(customVars["--rag-dark-accent-fill"], "#224466");
});
