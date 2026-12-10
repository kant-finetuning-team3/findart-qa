export const AUTO_SCROLL_NEAR_BOTTOM_PX = 180;
export const AUTO_SCROLL_REATTACH_PX = 40;
export const AUTO_SCROLL_UPWARD_DELTA_PX = 8;
export const SCROLL_TO_LATEST_THRESHOLD_PX = 160;
export const SCROLLABLE_OVERFLOW_EPSILON_PX = 2;

export type AutoScrollFollowMode = "pinned" | "auto" | "detached";
export type AutoScrollIntent = "instant" | "smooth" | null;

export interface AutoScrollDecision {
  shouldScroll: boolean;
  behavior: ScrollBehavior;
  nextMode: AutoScrollFollowMode;
  nextIntent: AutoScrollIntent;
}

/** 턴·실행 상태 변화 시 자동 스크롤 여부, 스크롤 방식 및 다음 추종 모드를 계산한다. */
export function decideAutoScroll(params: {
  mode: AutoScrollFollowMode;
  isRunning: boolean;
  distanceFromBottom: number;
  pendingIntent: AutoScrollIntent;
}): AutoScrollDecision {
  const { mode, isRunning, distanceFromBottom, pendingIntent } = params;

  if (mode === "detached") {
    return {
      shouldScroll: false,
      behavior: "auto",
      nextMode: isRunning ? "detached" : "auto",
      nextIntent: null,
    };
  }

  const shouldScroll =
    mode === "pinned" || distanceFromBottom < AUTO_SCROLL_NEAR_BOTTOM_PX;

  let behavior: ScrollBehavior;
  if (pendingIntent === "smooth") {
    behavior = "smooth";
  } else if (pendingIntent === "instant") {
    behavior = "auto";
  } else if (isRunning || mode === "pinned") {
    behavior = "auto";
  } else {
    behavior = "smooth";
  }

  return {
    shouldScroll,
    behavior,
    nextMode: isRunning ? mode : "auto",
    nextIntent: null,
  };
}

/** 사용자가 휠·터치로 명시적인 상향 스크롤을 시작했을 때 추종 모드를 갱신한다. */
export function resolveFollowModeOnUpwardIntent(params: {
  mode: AutoScrollFollowMode;
  isRunning: boolean;
}): AutoScrollFollowMode {
  if (params.isRunning) {
    return "detached";
  }
  return params.mode === "pinned" ? "auto" : params.mode;
}

/** 뷰포트 스크롤 이벤트 발생 시 상향 이동 이탈 및 하단 도달 재부착을 판정한다. */
export function resolveFollowModeAfterScroll(params: {
  mode: AutoScrollFollowMode;
  isRunning: boolean;
  prevScrollTop: number;
  nextScrollTop: number;
  distanceFromBottom: number;
}): AutoScrollFollowMode {
  const { mode, isRunning, prevScrollTop, nextScrollTop, distanceFromBottom } = params;

  if (nextScrollTop < prevScrollTop - AUTO_SCROLL_UPWARD_DELTA_PX) {
    return isRunning ? "detached" : "auto";
  }
  if (
    mode === "detached" &&
    isRunning &&
    nextScrollTop > prevScrollTop &&
    distanceFromBottom <= AUTO_SCROLL_REATTACH_PX
  ) {
    return "pinned";
  }
  return mode;
}

/** 뷰포트 오버플로와 하단 거리를 기준으로 "최신 답변" 점프 버튼 노출 여부를 계산한다. */
export function shouldShowScrollToLatest(params: {
  scrollHeight: number;
  clientHeight: number;
  scrollTop: number;
  thresholdPx?: number;
}): boolean {
  const {
    scrollHeight,
    clientHeight,
    scrollTop,
    thresholdPx = SCROLL_TO_LATEST_THRESHOLD_PX,
  } = params;
  if (
    !Number.isFinite(scrollHeight) ||
    !Number.isFinite(clientHeight) ||
    !Number.isFinite(scrollTop) ||
    clientHeight <= 0
  ) {
    return false;
  }
  const maxScrollTop = Math.max(0, scrollHeight - clientHeight);
  if (maxScrollTop <= SCROLLABLE_OVERFLOW_EPSILON_PX) {
    return false;
  }
  const distanceFromBottom = Math.max(0, scrollHeight - scrollTop - clientHeight);
  return distanceFromBottom > thresholdPx;
}
