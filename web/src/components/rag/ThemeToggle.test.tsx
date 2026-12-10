import test from "node:test";
import assert from "node:assert/strict";
import { isValidElement, type ReactElement, type ReactNode } from "react";
import {
  THEME_MENU_OPTIONS,
  ThemeToggleMenu,
  ThemeToggleView,
  getNextThemeMenuIndex,
} from "./ThemeToggle";
import type { ThemeMode } from "./themeMode";

type ElementWithProps = ReactElement<{
  role?: string;
  "aria-haspopup"?: string;
  "aria-expanded"?: boolean;
  "aria-controls"?: string;
  "aria-label"?: string;
  "aria-checked"?: boolean;
  "data-theme-mode"?: ThemeMode;
  "data-resolved-theme"?: "light" | "dark";
  "data-theme-option"?: ThemeMode;
  title?: string;
  onClick?: () => void;
  children?: ReactNode;
}>;

function findElements(
  node: ReactNode,
  predicate: (el: ElementWithProps) => boolean,
): ElementWithProps[] {
  if (Array.isArray(node)) return node.flatMap((child) => findElements(child, predicate));
  if (!isValidElement<{ children?: ReactNode }>(node)) return [];
  const el = node as ElementWithProps;
  const self = predicate(el) ? [el] : [];
  return [...self, ...findElements(el.props.children, predicate)];
}

function collectText(node: ReactNode): string {
  if (Array.isArray(node)) return node.map(collectText).join("");
  if (isValidElement<{ children?: ReactNode }>(node)) return collectText(node.props.children);
  return typeof node === "string" ? node : "";
}

test("ThemeToggleView 닫힘 상태에서 트리거 버튼의 ARIA 계약과 현재 적용 밝기를 노출한다", () => {
  let toggled = 0;
  const darkTree = ThemeToggleView({
    mode: "system",
    resolvedTheme: "dark",
    open: false,
    menuId: "theme-menu-1",
    align: "end",
    onToggle: () => {
      toggled += 1;
    },
    onSelect: () => {},
    onTriggerKeyDown: () => {},
    onMenuKeyDown: () => {},
    registerItemRef: () => {},
  });

  const buttons = findElements(darkTree, (el) => el.type === "button");
  assert.equal(buttons.length, 1);
  const trigger = buttons[0];
  assert.ok(trigger);
  assert.equal(trigger.props["aria-haspopup"], "menu");
  assert.equal(trigger.props["aria-expanded"], false);
  assert.equal(trigger.props["aria-controls"], undefined);
  assert.equal(trigger.props["aria-label"], "화면 테마 변경 (현재: 시스템 설정 · 다크)");
  assert.equal(trigger.props["data-theme-mode"], "system");
  assert.equal(trigger.props["data-resolved-theme"], "dark");
  assert.doesNotMatch(
    `${trigger.props["aria-label"] ?? ""} ${trigger.props.title ?? ""}`,
    /DOM|CSS|localStorage|prefers-color-scheme/i,
  );

  trigger.props.onClick?.();
  assert.equal(toggled, 1);

  const lightTree = ThemeToggleView({
    mode: "light",
    resolvedTheme: "light",
    open: false,
    menuId: "theme-menu-2",
    align: "end",
    onToggle: () => {},
    onSelect: () => {},
    onTriggerKeyDown: () => {},
    onMenuKeyDown: () => {},
    registerItemRef: () => {},
  });
  const [lightTrigger] = findElements(lightTree, (el) => el.type === "button");
  assert.equal(lightTrigger?.props["aria-label"], "화면 테마 변경 (현재: 라이트)");
});

test("ThemeToggleView 열림 상태에서 aria-expanded/aria-controls와 팝오버 메뉴를 연결한다", () => {
  const openTree = ThemeToggleView({
    mode: "dark",
    resolvedTheme: "dark",
    open: true,
    menuId: "theme-menu-open",
    align: "end",
    onToggle: () => {},
    onSelect: () => {},
    onTriggerKeyDown: () => {},
    onMenuKeyDown: () => {},
    registerItemRef: () => {},
  });

  const [trigger] = findElements(openTree, (el) => el.type === "button");
  assert.equal(trigger?.props["aria-expanded"], true);
  assert.equal(trigger?.props["aria-controls"], "theme-menu-open");

  const menuNodes = findElements(openTree, (el) => el.type === ThemeToggleMenu);
  assert.equal(menuNodes.length, 1);
});

test("ThemeToggleMenu는 role=menu와 3개 menuitemradio(시스템 설정/라이트/다크)를 렌더하고 선택을 전달한다", () => {
  const selected: ThemeMode[] = [];
  const tree = ThemeToggleMenu({
    id: "theme-menu",
    mode: "system",
    align: "end",
    onSelect: (next) => selected.push(next),
    onKeyDown: () => {},
    registerItemRef: () => {},
  });

  const menus = findElements(tree, (el) => el.props.role === "menu");
  assert.equal(menus.length, 1);
  assert.equal(menus[0]?.props["aria-label"], "화면 테마 선택");

  const items = findElements(tree, (el) => el.props.role === "menuitemradio");
  assert.equal(items.length, THEME_MENU_OPTIONS.length);
  assert.deepEqual(
    items.map((item) => ({
      option: item.props["data-theme-option"],
      checked: item.props["aria-checked"],
      label: collectText(item),
    })),
    [
      { option: "system", checked: true, label: "시스템 설정" },
      { option: "light", checked: false, label: "라이트" },
      { option: "dark", checked: false, label: "다크" },
    ],
  );

  items[2]?.props.onClick?.();
  items[1]?.props.onClick?.();
  assert.deepEqual(selected, ["dark", "light"]);
});

test("키보드 ArrowDown/ArrowUp/Home/End 인덱스 계산이 순환 탐색 규칙을 따른다", () => {
  assert.equal(getNextThemeMenuIndex(0, "ArrowDown", 3), 1);
  assert.equal(getNextThemeMenuIndex(2, "ArrowDown", 3), 0);
  assert.equal(getNextThemeMenuIndex(0, "ArrowUp", 3), 2);
  assert.equal(getNextThemeMenuIndex(2, "ArrowUp", 3), 1);
  assert.equal(getNextThemeMenuIndex(1, "Home", 3), 0);
  assert.equal(getNextThemeMenuIndex(1, "End", 3), 2);
  assert.equal(getNextThemeMenuIndex(1, "Enter", 3), null);
});
