import test from "node:test";
import assert from "node:assert/strict";
import type { ReactElement, ReactNode } from "react";
import { ThinkingPresetToggle } from "./ThinkingPresetToggle";
import type { PublicThinkingPreset } from "@/lib/rag-api";

interface SwitchButtonProps {
  type?: string;
  role?: string;
  "aria-checked"?: boolean;
  "aria-label"?: string;
  "data-preset"?: PublicThinkingPreset;
  className?: string;
  title?: string;
  onClick?: () => void;
  children?: ReactNode;
}

/** React 엘리먼트 트리에서 사용자에게 표시되는 텍스트를 수집한다. */
function extractText(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") {
    return String(node);
  }
  if (Array.isArray(node)) {
    return node.map(extractText).join(" ").trim();
  }
  if (node && typeof node === "object" && "props" in node) {
    const el = node as ReactElement<{ children?: ReactNode }>;
    return extractText(el.props.children);
  }
  return "";
}

test("ThinkingPresetToggle renders accessible Thinking switch pill and toggles presets", () => {
  const clicked: PublicThinkingPreset[] = [];
  const treeOn = ThinkingPresetToggle({
    value: "postthink_b512g",
    onChange: (preset) => clicked.push(preset),
  }) as ReactElement<SwitchButtonProps>;

  assert.equal(treeOn.type, "button");
  assert.equal(treeOn.props.type, "button");
  assert.equal(treeOn.props.role, "switch");
  assert.equal(treeOn.props["aria-checked"], true);
  assert.equal(treeOn.props["data-preset"], "postthink_b512g");
  assert.equal(extractText(treeOn.props.children), "Thinking");

  // 사용자 노출 텍스트 및 툴팁에 개발자 내부 은어가 포함되지 않아야 한다.
  const visibleOn = `${extractText(treeOn.props.children)} ${treeOn.props.title ?? ""}`;
  assert.doesNotMatch(visibleOn, /b512g|p0lock|postthink|CRAG|BM25|RRF/i);

  // ON 상태에서 클릭하면 빠른 직답(p0lock)으로 전환한다.
  treeOn.props.onClick?.();
  assert.deepEqual(clicked, ["p0lock"]);

  // OFF 상태(p0lock)에서는 aria-checked=false이고 클릭 시 다시 Thinking(postthink_b512g)을 켠다.
  const treeOff = ThinkingPresetToggle({
    value: "p0lock",
    onChange: (preset) => clicked.push(preset),
  }) as ReactElement<SwitchButtonProps>;

  assert.equal(treeOff.props.role, "switch");
  assert.equal(treeOff.props["aria-checked"], false);
  assert.equal(treeOff.props["data-preset"], "p0lock");
  assert.equal(extractText(treeOff.props.children), "Thinking");

  const visibleOff = `${extractText(treeOff.props.children)} ${treeOff.props.title ?? ""}`;
  assert.doesNotMatch(visibleOff, /b512g|p0lock|postthink|CRAG|BM25|RRF/i);

  treeOff.props.onClick?.();
  assert.deepEqual(clicked, ["p0lock", "postthink_b512g"]);
});
