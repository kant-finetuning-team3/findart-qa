import test from "node:test";
import assert from "node:assert/strict";
import type { ReactElement } from "react";
import { ThinkingPresetToggle } from "./ThinkingPresetToggle";
import type { PublicThinkingPreset } from "@/lib/rag-api";

interface ButtonProps {
  type?: string;
  "data-preset"?: PublicThinkingPreset;
  "aria-pressed"?: boolean;
  className?: string;
  title?: string;
  onClick?: () => void;
  children?: string;
}

interface GroupProps {
  role?: string;
  "aria-label"?: string;
  children?: Array<ReactElement<ButtonProps>>;
}

test("ThinkingPresetToggle renders accessible Korean segmented toggle with DESIGN tokens and invokes onChange", () => {
  const clicked: PublicThinkingPreset[] = [];
  const treePrecision = ThinkingPresetToggle({
    value: "postthink_b512g",
    onChange: (preset) => clicked.push(preset),
  }) as ReactElement<GroupProps>;

  assert.equal(treePrecision.props.role, "group");
  assert.equal(treePrecision.props["aria-label"], "답변 방식 선택");

  const buttons = treePrecision.props.children ?? [];
  assert.equal(buttons.length, 2);

  const [precisionBtn, fastBtn] = buttons;
  assert.ok(precisionBtn && fastBtn);

  assert.equal(precisionBtn.props["data-preset"], "postthink_b512g");
  assert.equal(precisionBtn.props["aria-pressed"], true);
  assert.equal(precisionBtn.props.children, "정밀 분석");
  assert.match(precisionBtn.props.className ?? "", /min-h-9/);
  assert.match(precisionBtn.props.className ?? "", /#1d4354/);

  assert.equal(fastBtn.props["data-preset"], "p0lock");
  assert.equal(fastBtn.props["aria-pressed"], false);
  assert.equal(fastBtn.props.children, "빠른 답변");
  assert.match(fastBtn.props.className ?? "", /min-h-9/);

  // 사용자 노출 텍스트 및 title에 개발자 은어가 포함되지 않아야 한다.
  for (const btn of buttons) {
    const visibleText = `${btn.props.children ?? ""} ${btn.props.title ?? ""}`;
    assert.doesNotMatch(visibleText, /b512g|p0lock|postthink|CRAG|BM25|RRF/i);
  }

  // 빠른 답변 버튼 클릭 시 p0lock 프리셋을 전달한다.
  fastBtn.props.onClick?.();
  assert.deepEqual(clicked, ["p0lock"]);

  // value="p0lock" 전환 시 aria-pressed가 반전된다.
  const treeFast = ThinkingPresetToggle({
    value: "p0lock",
    onChange: () => {},
  }) as ReactElement<GroupProps>;
  const fastButtons = treeFast.props.children ?? [];
  assert.equal(fastButtons[0]?.props["aria-pressed"], false);
  assert.equal(fastButtons[1]?.props["aria-pressed"], true);
});
