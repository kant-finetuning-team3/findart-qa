import test from "node:test";
import assert from "node:assert/strict";
import { isValidElement, type ReactElement, type ReactNode } from "react";
import {
  RagClarificationOptions,
  RagQueryNoticeBar,
  dispatchClarificationSelection,
  getTurnCopyText,
  shouldShowClarificationOptions,
  type RagChatTurn,
  type RagClarificationOption,
  type RagQueryNotice,
} from "./index";

type ElementWithProps = ReactElement<{
  role?: string;
  type?: string;
  disabled?: boolean;
  title?: string;
  "aria-label"?: string;
  "data-rag-query-notice"?: string;
  "data-rag-clarification-options"?: string;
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

function makeTurn(overrides: Partial<RagChatTurn> = {}): RagChatTurn {
  return {
    id: "turn-1",
    question: "매출 알려줘",
    answer: "2024년 매출은 100조원입니다.",
    status: "answered",
    statusLabel: "답변 완료",
    running: false,
    citations: [],
    escalation: null,
    ...overrides,
  };
}

test("RagQueryNoticeBar는 corrected/inherited/info 안내 문구를 렌더링하고 빈 값은 숨긴다", () => {
  assert.equal(RagQueryNoticeBar({ notice: null }), null);
  assert.equal(
    RagQueryNoticeBar({ notice: { kind: "info", text: "   " } }),
    null,
  );

  const notices: RagQueryNotice[] = [
    {
      kind: "corrected",
      text: "‘심숭전자’를 ‘삼성전자’로 보정해 조회했습니다.",
      originalText: "심숭전자",
      resolvedLabel: "삼성전자",
    },
    {
      kind: "inherited",
      text: "이전 대화의 ‘삼성전자’ 문맥을 이어 조회했습니다.",
      resolvedLabel: "삼성전자",
    },
    {
      kind: "info",
      text: "보류된 질문으로 이어서 조회했습니다.",
    },
  ];

  for (const notice of notices) {
    const tree = RagQueryNoticeBar({ notice });
    assert.ok(tree);
    const containers = findElements(
      tree,
      (el) => el.props["data-rag-query-notice"] === notice.kind,
    );
    assert.equal(containers.length, 1);
    assert.equal(containers[0]?.props.role, "note");
    assert.ok(collectText(tree).includes(notice.text));
  }
});

test("복사 본문 추출(getTurnCopyText)은 queryNotice가 있어도 순수 turn.answer만 반환한다", () => {
  const turn = makeTurn({
    answer: "2024년 연결 기준 매출액은 300조원입니다.",
    queryNotice: {
      kind: "corrected",
      text: "‘심숭전자’를 ‘삼성전자’로 보정해 조회했습니다.",
      originalText: "심숭전자",
      resolvedLabel: "삼성전자",
    },
  });

  const copied = getTurnCopyText(turn);
  assert.equal(copied, turn.answer);
  assert.equal(copied.includes("보정해 조회"), false);
});

test("shouldShowClarificationOptions는 최신 완료 턴에만 true를 반환하고 과거 턴·실행 중·빈 목록은 숨긴다", () => {
  const options: RagClarificationOption[] = [
    { label: "항목 A", value: "항목 A" },
    { label: "항목 B", value: "항목 B" },
  ];

  const latestCompleted = makeTurn({
    status: "needs_clarification",
    running: false,
    clarificationOptions: options,
  });
  const latestRunning = makeTurn({
    status: "needs_clarification",
    running: true,
    clarificationOptions: options,
  });
  const emptyOptions = makeTurn({
    status: "needs_clarification",
    running: false,
    clarificationOptions: [],
  });

  assert.equal(shouldShowClarificationOptions(latestCompleted, true), true);
  assert.equal(shouldShowClarificationOptions(latestCompleted, false), false);
  assert.equal(shouldShowClarificationOptions(latestRunning, true), false);
  assert.equal(shouldShowClarificationOptions(emptyOptions, true), false);
});

test("RagClarificationOptions는 접근성 그룹과 후보 칩 버튼을 렌더링하고 클릭/비활성을 처리한다", () => {
  const options: RagClarificationOption[] = [
    { label: "옵션 1", value: "option-1", description: "첫 번째 후보" },
    { label: "옵션 2", value: "option-2" },
  ];
  const clicked: RagClarificationOption[] = [];

  const enabledTree = RagClarificationOptions({
    options,
    disabled: false,
    onSelect: (opt) => clicked.push(opt),
  });
  const groups = findElements(enabledTree, (el) => el.props.role === "group");
  assert.equal(groups.length, 1);
  assert.ok((groups[0]?.props["aria-label"] ?? "").length > 0);

  const buttons = findElements(enabledTree, (el) => el.type === "button");
  assert.equal(buttons.length, 2);
  assert.equal(buttons[0]?.props.type, "button");
  assert.equal(buttons[0]?.props.disabled, false);
  assert.equal(buttons[0]?.props.title, "첫 번째 후보");
  assert.equal(collectText(buttons[0]), "옵션 1");
  assert.equal(collectText(buttons[1]), "옵션 2");

  buttons[0]?.props.onClick?.();
  assert.deepEqual(clicked, [options[0]]);

  // disabled 상태에서는 클릭 콜백이 실행되지 않아야 한다
  const disabledTree = RagClarificationOptions({
    options,
    disabled: true,
    onSelect: (opt) => clicked.push(opt),
  });
  const disabledButtons = findElements(disabledTree, (el) => el.type === "button");
  assert.equal(disabledButtons[0]?.props.disabled, true);
  disabledButtons[0]?.props.onClick?.();
  assert.equal(clicked.length, 1);
});

test("dispatchClarificationSelection은 커스텀 콜백 우선, 기본 onSendQuestion 폴백, 실행·비활성·과거 턴 중복 클릭 차단을 보장한다", () => {
  const option: RagClarificationOption = { label: "항목 A", value: "항목 A 선택" };
  const turn = makeTurn({
    status: "needs_clarification",
    running: false,
    clarificationOptions: [option],
  });

  const sentQuestions: string[] = [];
  const customCalls: Array<{ option: RagClarificationOption; turnId: string }> = [];

  // 1) onSelectClarificationOption 제공 시 우선 호출
  const handledCustom = dispatchClarificationSelection({
    option,
    turn,
    isLatestTurn: true,
    isRunning: false,
    submitDisabled: false,
    onSelectClarificationOption: (opt, t) =>
      customCalls.push({ option: opt, turnId: t.id }),
    onSendQuestion: (q) => sentQuestions.push(q),
  });
  assert.equal(handledCustom, true);
  assert.equal(customCalls.length, 1);
  assert.deepEqual(customCalls[0], { option, turnId: "turn-1" });
  assert.equal(sentQuestions.length, 0);

  // 2) onSelectClarificationOption 미제공 시 onSendQuestion(option.value) 폴백
  const handledFallback = dispatchClarificationSelection({
    option,
    turn,
    isLatestTurn: true,
    isRunning: false,
    submitDisabled: false,
    onSendQuestion: (q) => sentQuestions.push(q),
  });
  assert.equal(handledFallback, true);
  assert.deepEqual(sentQuestions, ["항목 A 선택"]);

  // 3) 실행 중 / 제출 비활성 / 과거 턴 / 턴 실행 중 모두 차단
  assert.equal(
    dispatchClarificationSelection({
      option,
      turn,
      isLatestTurn: true,
      isRunning: true,
      submitDisabled: false,
      onSendQuestion: (q) => sentQuestions.push(q),
    }),
    false,
  );
  assert.equal(
    dispatchClarificationSelection({
      option,
      turn,
      isLatestTurn: true,
      isRunning: false,
      submitDisabled: true,
      onSendQuestion: (q) => sentQuestions.push(q),
    }),
    false,
  );
  assert.equal(
    dispatchClarificationSelection({
      option,
      turn,
      isLatestTurn: false,
      isRunning: false,
      submitDisabled: false,
      onSendQuestion: (q) => sentQuestions.push(q),
    }),
    false,
  );
  assert.equal(
    dispatchClarificationSelection({
      option,
      turn: makeTurn({ running: true, clarificationOptions: [option] }),
      isLatestTurn: true,
      isRunning: false,
      submitDisabled: false,
      onSendQuestion: (q) => sentQuestions.push(q),
    }),
    false,
  );
  assert.equal(sentQuestions.length, 1);
});
