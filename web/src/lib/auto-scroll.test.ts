import test from "node:test";
import assert from "node:assert/strict";
import {
  SCROLL_TO_LATEST_THRESHOLD_PX,
  SCROLLABLE_OVERFLOW_EPSILON_PX,
  decideAutoScroll,
  resolveFollowModeAfterScroll,
  resolveFollowModeOnUpwardIntent,
  shouldShowScrollToLatest,
} from "@/components/rag/autoScroll";

test("decideAutoScroll scrolls immediately on thread open/reload and resets pinned when idle", () => {
  const res = decideAutoScroll({
    mode: "pinned",
    isRunning: false,
    distanceFromBottom: 1400,
    pendingIntent: "instant",
  });
  assert.equal(res.shouldScroll, true);
  assert.equal(res.behavior, "auto");
  assert.equal(res.nextMode, "auto");
  assert.equal(res.nextIntent, null);
});

test("decideAutoScroll uses smooth on send/retry then auto during streaming deltas", () => {
  // 1) 질문 전송 직후 맨 위(distance=1200)에서도 smooth로 바닥 이동, 스트리밍 중 pinned 유지
  const onSend = decideAutoScroll({
    mode: "pinned",
    isRunning: true,
    distanceFromBottom: 1200,
    pendingIntent: "smooth",
  });
  assert.equal(onSend.shouldScroll, true);
  assert.equal(onSend.behavior, "smooth");
  assert.equal(onSend.nextMode, "pinned");
  assert.equal(onSend.nextIntent, null);

  // 2) 후속 스트리밍 토큰은 애니메이션 떨림 없이 auto로 추종
  const onDelta = decideAutoScroll({
    mode: onSend.nextMode,
    isRunning: true,
    distanceFromBottom: 320,
    pendingIntent: onSend.nextIntent,
  });
  assert.equal(onDelta.shouldScroll, true);
  assert.equal(onDelta.behavior, "auto");
  assert.equal(onDelta.nextMode, "pinned");

  // 3) 스트리밍 종료 시 마지막 1회 바닥까지 맞춘 뒤 auto 모드로 전환
  const onDone = decideAutoScroll({
    mode: onDelta.nextMode,
    isRunning: false,
    distanceFromBottom: 240,
    pendingIntent: null,
  });
  assert.equal(onDone.shouldScroll, true);
  assert.equal(onDone.behavior, "auto");
  assert.equal(onDone.nextMode, "auto");
});

test("detached mode stops scroll fighting even within 180px of bottom during streaming", () => {
  // 사용자가 스트리밍 중 휠을 살짝 위로 돌려 바닥에서 90px(< 180px) 떨어졌을 때
  const detached = resolveFollowModeOnUpwardIntent({
    mode: "pinned",
    isRunning: true,
  });
  assert.equal(detached, "detached");

  const duringStream = decideAutoScroll({
    mode: detached,
    isRunning: true,
    distanceFromBottom: 90,
    pendingIntent: null,
  });
  assert.equal(duringStream.shouldScroll, false);
  assert.equal(duringStream.nextMode, "detached");

  // 스트리밍 완료 시에도 강제로 끌어내리지 않고 auto 모드로만 복귀
  const afterDone = decideAutoScroll({
    mode: duringStream.nextMode,
    isRunning: false,
    distanceFromBottom: 90,
    pendingIntent: null,
  });
  assert.equal(afterDone.shouldScroll, false);
  assert.equal(afterDone.nextMode, "auto");
});

test("resolveFollowModeAfterScroll detaches on upward drag and reattaches near bottom while running", () => {
  // 스크롤바 위로 드래그(1000 -> 960) 시 즉시 detached
  assert.equal(
    resolveFollowModeAfterScroll({
      mode: "pinned",
      isRunning: true,
      prevScrollTop: 1000,
      nextScrollTop: 960,
      distanceFromBottom: 40,
    }),
    "detached",
  );

  // 미세 상향 휠(3px, < 8px) 직후 바닥 근처(<= 40px)여도 detached가 pinned로 되돌아가지 않는다.
  assert.equal(
    resolveFollowModeAfterScroll({
      mode: "detached",
      isRunning: true,
      prevScrollTop: 1000,
      nextScrollTop: 997,
      distanceFromBottom: 3,
    }),
    "detached",
  );

  // 스트리밍 중 다시 아래로 스크롤해 맨 아래(<= 40px)까지 내려오면 pinned 재부착
  assert.equal(
    resolveFollowModeAfterScroll({
      mode: "detached",
      isRunning: true,
      prevScrollTop: 900,
      nextScrollTop: 980,
      distanceFromBottom: 20,
    }),
    "pinned",
  );

  // 비실행 상태(idle)에서 위쪽 답변 열람 중에는 기존 180px 규칙 유지
  const idleFar = decideAutoScroll({
    mode: "auto",
    isRunning: false,
    distanceFromBottom: 300,
    pendingIntent: null,
  });
  assert.equal(idleFar.shouldScroll, false);

  const idleNear = decideAutoScroll({
    mode: "auto",
    isRunning: false,
    distanceFromBottom: 120,
    pendingIntent: null,
  });
  assert.equal(idleNear.shouldScroll, true);
  assert.equal(idleNear.behavior, "smooth");
});

test("shouldShowScrollToLatest hides when unscrollable or within threshold and tracks expand/collapse transitions", () => {
  assert.equal(SCROLL_TO_LATEST_THRESHOLD_PX, 160);
  assert.equal(SCROLLABLE_OVERFLOW_EPSILON_PX, 2);

  // 스크롤 불가(scrollHeight <= clientHeight) 및 2px 이하 서브픽셀 오차는 항상 false
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 620, clientHeight: 620, scrollTop: 0 }),
    false,
  );
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 622, clientHeight: 620, scrollTop: 0 }),
    false,
  );
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 400, clientHeight: 620, scrollTop: 0 }),
    false,
  );

  // 비정상 수치 방어
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 1200, clientHeight: 0, scrollTop: 0 }),
    false,
  );
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: Number.NaN, clientHeight: 620, scrollTop: 0 }),
    false,
  );

  // 160px 임계 경계: 이하(false) vs 초과(true)
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 780, clientHeight: 620, scrollTop: 0 }),
    false,
  );
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 781, clientHeight: 620, scrollTop: 0 }),
    true,
  );

  // 진단 정보 펼침(오버플로 발생) -> 스크롤 없이 다시 접힘(scrollTop=0 유지) 시 true -> false
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 1400, clientHeight: 620, scrollTop: 0 }),
    true,
  );
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 620, clientHeight: 620, scrollTop: 0 }),
    false,
  );

  // 하단 근처까지 내려오면 숨김
  assert.equal(
    shouldShowScrollToLatest({ scrollHeight: 1400, clientHeight: 620, scrollTop: 620 }),
    false,
  );
});
