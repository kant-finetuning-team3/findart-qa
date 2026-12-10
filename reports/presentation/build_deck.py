"""FinDart QA 16:9 발표자료(HTML/SVG + PDF) 생성 스크립트.

DESIGN.md의 FinDart Navy 클린 에디토리얼 팔레트를 기반으로
SCQA 도입부 + 5막 서사 구조의 본편 17장 + Q&A 부록 5장(총 22장)
1280x720 HTML/SVG 슬라이드를 생성하고, Playwright Chromium으로 PDF를 렌더링한다.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
DEFAULT_HTML = OUT_DIR / "deck.html"
DEFAULT_PDF = OUT_DIR / "findart-qa-presentation.pdf"

# 단계 리본 정의 (SCQA 도입 + 5막 스토리 흐름)
STAGES: tuple[tuple[str, str], ...] = (
    ("01", "문제·결론"),
    ("02", "데이터·평가"),
    ("03", "SFT 돌파"),
    ("04", "RAG 채택"),
    ("05", "서비스·시연"),
    ("06", "회고·협업"),
)

# 디자인 토큰 (DESIGN.md FinDart Navy 팔레트)
NAVY = "#1d4354"
NAVY_DARK = "#14303d"
NAVY_SOFT = "#e9f2f6"
NAVY_MID = "#2c5f76"
CANVAS = "#f6f8fa"
SURFACE = "#ffffff"
TEXT = "#0f172a"
MUTED = "#475569"
LIGHT = "#64748b"
BORDER = "#e2e8f0"
BORDER_STRONG = "#cbd5e1"
GREEN = "#15803d"
GREEN_SOFT = "#f0fdf4"
GREEN_BORDER = "#bbf7d0"
AMBER = "#b45309"
AMBER_SOFT = "#fffbeb"
AMBER_BORDER = "#fde68a"
RED = "#b91c1c"
RED_SOFT = "#fef2f2"
RED_BORDER = "#fecaca"
SLATE_SOFT = "#f1f5f9"


def esc(text: str) -> str:
    """HTML 특수문자를 안전하게 이스케이프한다."""
    return html.escape(text, quote=True)


def stage_ribbon(active_code: str) -> str:
    """슬라이드 상단 6단계 시간순 진행 리본 HTML을 반환한다."""
    items: list[str] = []
    for idx, (code, label) in enumerate(STAGES):
        cls = "st-pill active" if code == active_code else "st-pill"
        items.append(f'<span class="{cls}"><span class="mono">{code}</span> {esc(label)}</span>')
        if idx < len(STAGES) - 1:
            items.append('<span class="st-sep">›</span>')
    return '<div class="stage-ribbon">' + "".join(items) + "</div>"


def badges_html(spotlight: str | None = None) -> str:
    """우상단 핵심 차별화 배지 HTML을 생성한다."""
    if not spotlight:
        return '<div class="header-badges"></div>'
    return (
        f'<div class="header-badges"><span class="badge badge-star">★ {esc(spotlight)}</span></div>'
    )


def slide_shell(
    *,
    stage_code: str | None,
    page_label: str,
    action_title_html: str,
    body_html: str,
    source_note: str,
    spotlight: str | None = None,
    appendix_tag: str | None = None,
    bridge: tuple[str, str] | None = None,
    extra_cls: str = "",
) -> str:
    """표준 콘텐츠 슬라이드(1280x720) 레이아웃을 조립한다."""
    if appendix_tag:
        left_chrome = (
            f'<div class="stage-ribbon">'
            f'<span class="st-pill active"><span class="mono">{esc(appendix_tag)}</span> '
            f"Q&amp;A 방어용 부록</span></div>"
        )
    else:
        left_chrome = stage_ribbon(stage_code or "01")

    right_chrome = badges_html(spotlight=spotlight)
    bridge_block = ""
    if bridge:
        b_tag, b_text = bridge
        bridge_block = (
            f'<div class="story-bridge">'
            f'<span class="sb-tag mono">{esc(b_tag)}</span>'
            f'<span class="sb-text">{b_text}</span>'
            f"</div>"
        )

    return f"""
<section class="slide {extra_cls}">
  <header class="slide-topbar">
    {left_chrome}
    {right_chrome}
  </header>
  <h1 class="action-title">{action_title_html}</h1>
  {bridge_block}
  <div class="slide-body">
    {body_html}
  </div>
  <footer class="slide-footer">
    <span class="footer-left"><strong>FinDart QA</strong> · KANT LLM 1기 4차 프로젝트 3팀 삼강오륜 &nbsp;|&nbsp; {esc(source_note)}</span>
    <span class="footer-right mono">{esc(page_label)}</span>
  </footer>
</section>
"""


# ---------------------------------------------------------------------------
# SVG 차트 · 다이어그램 생성 헬퍼 (픽셀 정확도 보장)
# ---------------------------------------------------------------------------


def svg_horizontal_bars(
    rows: list[tuple[str, float, str, str, str]],
    *,
    width: int = 560,
    max_val: float = 100.0,
    label_w: int = 190,
    val_w: int = 105,
    row_h: int = 38,
    bar_h: int = 20,
    ref_line: tuple[float, str] | None = None,
) -> str:
    """수평 막대 차트 SVG를 생성한다.

    rows: [(label, value, display_text, fill_color, sub_note), ...]
    """
    pad_top = 18 if ref_line else 6
    pad_bot = 14
    plot_w = width - label_w - val_w - 16
    height = pad_top + len(rows) * row_h + pad_bot
    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="auto" '
        f'style="display:block;max-height:{height}px;" xmlns="http://www.w3.org/2000/svg">'
    ]

    # 기준선 (예: P0 기준선 73)
    if ref_line is not None:
        ref_v, ref_txt = ref_line
        rx = label_w + (ref_v / max_val) * plot_w
        parts.append(
            f'<line x1="{rx:.1f}" y1="{pad_top - 4}" x2="{rx:.1f}" y2="{height - 4}" '
            f'stroke="{RED}" stroke-width="1.5" stroke-dasharray="4 3"/>'
        )
        parts.append(
            f'<text x="{rx:.1f}" y="11" text-anchor="middle" fill="{RED}" '
            f'font-size="10.5" font-weight="700">{esc(ref_txt)}</text>'
        )

    for idx, (label, val, disp, fill, sub) in enumerate(rows):
        cy = pad_top + idx * row_h
        by = cy + (row_h - bar_h) / 2
        bw = max(2.0, (val / max_val) * plot_w)
        is_highlight = fill in (NAVY, GREEN)
        lw_weight = "700" if is_highlight else "500"
        l_color = TEXT if is_highlight else MUTED

        # 트랙 배경
        parts.append(
            f'<rect x="{label_w}" y="{by:.1f}" width="{plot_w:.1f}" height="{bar_h}" '
            f'rx="5" fill="#edf2f7"/>'
        )
        # 값 막대
        parts.append(
            f'<rect x="{label_w}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" '
            f'rx="5" fill="{fill}"/>'
        )
        # 좌측 라벨
        parts.append(
            f'<text x="{label_w - 10}" y="{by + bar_h * 0.68:.1f}" text-anchor="end" '
            f'fill="{l_color}" font-size="12.5" font-weight="{lw_weight}">{esc(label)}</text>'
        )
        # 우측 값
        vx = label_w + plot_w + 10
        parts.append(
            f'<text x="{vx:.1f}" y="{by + bar_h * 0.68:.1f}" text-anchor="start" '
            f'fill="{fill if is_highlight else TEXT}" font-size="12.5" font-weight="700" '
            f'class="mono-svg">{esc(disp)}</text>'
        )
        if sub:
            parts.append(
                f'<text x="{label_w + bw - 6 if bw > 95 else label_w + bw + 6:.1f}" '
                f'y="{by + bar_h * 0.68:.1f}" '
                f'text-anchor="{"end" if bw > 95 else "start"}" '
                f'fill="{"#ffffff" if bw > 95 else MUTED}" '
                f'font-size="10.5" font-weight="600">{esc(sub)}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


def svg_riddlerio_ablation() -> str:
    """Slide 06: Dev 418 4대 오류 단독/조합 SFT 제어 실험 비교 SVG."""
    data = [
        ("P0 기준선", 289, "#64748b", "69.1%"),
        ("① 누락 교정", 301, NAVY_MID, "72.0% · 누락 68→41"),
        ("④ 단위 교정", 299, NAVY_MID, "71.5% · 단위 16→8"),
        ("③ 대상·기간", 289, "#94a3b8", "69.1% · 효과 미미"),
        ("② 계산·방향", 286, RED, "68.4% · 오류 27→38 악화"),
        ("①+④ 조합", 290, AMBER, "69.4% · 신호 희석·환각 25"),
        ("① 1ep 축소", 310, NAVY, "74.2% · p=0.024 유의"),
        ("최소수정 2-Stage", 322, GREEN, "77.0% · 잘림 0 · p<0.001"),
    ]
    w, h = 560, 266
    label_w, plot_w = 104, 290
    min_v, max_v = 265, 332  # 줌 축(차이 선명화)
    row_h = 30
    bar_h = 18
    top = 18

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="display:block;width:100%;height:auto;max-height:{h}px;" xmlns="http://www.w3.org/2000/svg">'
    ]
    ref_x = label_w + ((289 - min_v) / (max_v - min_v)) * plot_w
    parts.append(
        f'<line x1="{ref_x:.1f}" y1="{top - 4}" x2="{ref_x:.1f}" y2="{top + len(data) * row_h}" '
        f'stroke="#64748b" stroke-width="1.3" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<text x="{ref_x:.1f}" y="11" text-anchor="middle" fill="{MUTED}" '
        f'font-size="10" font-weight="700">P0 = 289/418</text>'
    )
    for i, (name, val, col, note) in enumerate(data):
        y = top + i * row_h
        by = y + (row_h - bar_h) / 2
        bw = max(8.0, ((val - min_v) / (max_v - min_v)) * plot_w)
        bold = col in (GREEN, NAVY, RED)
        parts.append(
            f'<rect x="{label_w}" y="{by:.1f}" width="{plot_w}" height="{bar_h}" rx="4" fill="#f1f5f9"/>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{col}"/>'
        )
        parts.append(
            f'<text x="{label_w - 8}" y="{by + 13:.1f}" text-anchor="end" '
            f'fill="{TEXT if bold else MUTED}" font-size="11.5" '
            f'font-weight="{"700" if bold else "500"}">{esc(name)}</text>'
        )
        parts.append(
            f'<text x="{label_w + bw - 6:.1f}" y="{by + 13:.1f}" text-anchor="end" '
            f'fill="#ffffff" font-size="11" font-weight="700" class="mono-svg">{val}</text>'
        )
        parts.append(
            f'<text x="{label_w + plot_w + 8}" y="{by + 13:.1f}" text-anchor="start" '
            f'fill="{col if col in (RED, GREEN, AMBER, NAVY) else MUTED}" '
            f'font-size="11" font-weight="{"700" if bold else "500"}">{esc(note)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_test200_waterfall() -> str:
    """Slide 11: test-200 H0 → H5 p0lock → H5 b512g 워터폴 차트 SVG."""
    w, h = 1160, 152
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="display:block;width:100%;height:auto;max-height:{h}px;" xmlns="http://www.w3.org/2000/svg">'
    ]
    # 3단계 수평 진화 카드 + 점프 화살표 (워터폴 느낌)
    steps = [
        (
            20,
            290,
            "기존 BM25 Top-3 + 직답 (H0)",
            "84 / 200",
            "42.0% (보류 제외 43.3%)",
            "입력 6,344 tok · 8,192 초과 66건(실패 6)",
            "#64748b",
            SLATE_SOFT,
            BORDER_STRONG,
        ),
        (
            425,
            305,
            "정밀 발췌 RAG + 직답 (빠른 답변)",
            "114 / 200",
            "57.0% (보류 제외 60.6%)",
            "입력 1,737 tok · 실패 0건 · 1인 체감 6–8초",
            NAVY,
            NAVY_SOFT,
            "#b8d4e0",
        ),
        (
            845,
            295,
            "정밀 발췌 RAG + 2-Stage (메인 채택)",
            "125 / 200",
            "62.5% (보류 제외 66.5%)",
            "독해 73.8% · 무환각 거절 80.0% · 핵심환각 -43.5%",
            GREEN,
            GREEN_SOFT,
            GREEN_BORDER,
        ),
    ]
    for x, bw, title, big, sub1, sub2, accent, bg, bdr in steps:
        parts.append(
            f'<rect x="{x}" y="12" width="{bw}" height="128" rx="10" '
            f'fill="{bg}" stroke="{bdr}" stroke-width="1.5"/>'
        )
        parts.append(f'<rect x="{x}" y="12" width="6" height="128" rx="3" fill="{accent}"/>')
        parts.append(
            f'<text x="{x + 18}" y="35" fill="{accent}" font-size="12" font-weight="700">{esc(title)}</text>'
        )
        parts.append(
            f'<text x="{x + 18}" y="76" fill="{TEXT}" font-size="30" font-weight="800" '
            f'class="mono-svg">{esc(big)}</text>'
        )
        parts.append(
            f'<text x="{x + 18}" y="100" fill="{accent}" font-size="12.5" font-weight="700">{esc(sub1)}</text>'
        )
        parts.append(
            f'<text x="{x + 18}" y="122" fill="{MUTED}" font-size="11.2">{esc(sub2)}</text>'
        )

    # 화살표 1: +30 (+15.0%p)
    arrows = [
        (314, 421, "+30문항", "+15.0%p · p=5.2e-5", "정밀 발췌 RAG 효과", NAVY),
        (734, 841, "+11문항", "+5.5%p · 보류제외 +12", "2-Stage <think> 효과", GREEN),
    ]
    for x1, x2, top_t, mid_t, bot_t, col in arrows:
        mx = (x1 + x2) / 2
        parts.append(
            f'<line x1="{x1 + 6}" y1="74" x2="{x2 - 12}" y2="74" stroke="{col}" stroke-width="2.5"/>'
        )
        parts.append(f'<polygon points="{x2 - 4},74 {x2 - 14},68 {x2 - 14},80" fill="{col}"/>')
        parts.append(
            f'<text x="{mx:.1f}" y="52" text-anchor="middle" fill="{col}" '
            f'font-size="14" font-weight="800" class="mono-svg">{esc(top_t)}</text>'
        )
        parts.append(
            f'<text x="{mx:.1f}" y="66" text-anchor="middle" fill="{col}" '
            f'font-size="10" font-weight="600">{esc(mid_t)}</text>'
        )
        parts.append(
            f'<text x="{mx:.1f}" y="94" text-anchor="middle" fill="{MUTED}" '
            f'font-size="10.2" font-weight="600">{esc(bot_t)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_base_vs_v14_m1_chart() -> str:
    """Slide 14: M1_hybrid_wide_top3 (10,800자 장문) Base vs v14 p0lock vs v14 b512g 비교 SVG."""
    w, h = 540, 148
    bars = [
        ("Base (p0lock)", 118, "#64748b", "59.3% · 누락 적음"),
        ("v14 (p0lock)", 107, RED, "53.8% (-11) · 누락 45건"),
        ("v14 (b512g)", 125, GREEN, "62.8% (+18 역전) · 독해 72.3%"),
    ]
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="display:block;width:100%;height:auto;max-height:{h}px;" xmlns="http://www.w3.org/2000/svg">'
    ]
    label_w, plot_w = 108, 228
    min_v, max_v = 80, 132
    for i, (lbl, val, col, note) in enumerate(bars):
        y = 10 + i * 44
        bw = ((val - min_v) / (max_v - min_v)) * plot_w
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{plot_w}" height="26" rx="6" fill="#f1f5f9"/>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{bw:.1f}" height="26" rx="6" fill="{col}"/>'
        )
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 18}" text-anchor="end" fill="{TEXT}" '
            f'font-size="12" font-weight="700">{esc(lbl)}</text>'
        )
        parts.append(
            f'<text x="{label_w + bw - 8:.1f}" y="{y + 18}" text-anchor="end" fill="#ffffff" '
            f'font-size="12" font-weight="800" class="mono-svg">{val}</text>'
        )
        parts.append(
            f'<text x="{label_w + plot_w + 10}" y="{y + 18}" fill="{col}" '
            f'font-size="11.5" font-weight="700">{esc(note)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_v14_loss_curve() -> str:
    """Appendix A4: v14 RunPod A100 학습 CE Loss 곡선(0.9293 → 0.3084, 134 step) 도식 SVG."""
    w, h = 520, 185
    # 기록된 시작/중간/종료 경향(0.9293 -> 0.3084, 134 step, 1.4ep)
    pts = [
        (0, 0.9293),
        (15, 0.68),
        (35, 0.52),
        (60, 0.43),
        (95, 0.36),
        (134, 0.3084),
    ]
    px0, py0, pw, ph = 56, 20, 430, 125

    def sx(step: float) -> float:
        return px0 + (step / 140.0) * pw

    def sy(loss: float) -> float:
        return py0 + (1.0 - (loss - 0.2) / 0.85) * ph

    poly = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in pts)
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="display:block;width:100%;height:auto;max-height:{h}px;" xmlns="http://www.w3.org/2000/svg">'
    ]
    # 그리드
    for lv in (0.3, 0.5, 0.7, 0.9):
        yy = sy(lv)
        parts.append(
            f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" '
            f'stroke="{BORDER}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="{LIGHT}" '
            f'font-size="10.5" class="mono-svg">{lv:.1f}</text>'
        )
    # 1.0 epoch 기준선 (step 96)
    ex = sx(96)
    parts.append(
        f'<line x1="{ex:.1f}" y1="{py0}" x2="{ex:.1f}" y2="{py0 + ph}" '
        f'stroke="{AMBER}" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<text x="{ex:.1f}" y="{py0 - 5}" text-anchor="middle" fill="{AMBER}" '
        f'font-size="10" font-weight="700">1.0 Epoch (Step 96)</text>'
    )
    # 축
    parts.append(
        f'<line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" '
        f'stroke="{BORDER_STRONG}" stroke-width="1.4"/>'
    )
    # 곡선
    parts.append(
        f'<polyline fill="none" stroke="{NAVY}" stroke-width="3" stroke-linecap="round" '
        f'stroke-linejoin="round" points="{poly}"/>'
    )
    # 시작/끝 강조 점
    for s, v, anchor, dx, dy in (
        (0, 0.9293, "start", 8, -4),
        (134, 0.3084, "end", -6, -10),
    ):
        parts.append(f'<circle cx="{sx(s):.1f}" cy="{sy(v):.1f}" r="5" fill="{NAVY}"/>')
        parts.append(
            f'<text x="{sx(s) + dx:.1f}" y="{sy(v) + dy:.1f}" text-anchor="{anchor}" '
            f'fill="{NAVY}" font-size="11.5" font-weight="800" class="mono-svg">{v:.4f}</text>'
        )
    for st in (0, 40, 80, 120, 134):
        parts.append(
            f'<text x="{sx(st):.1f}" y="{py0 + ph + 18}" text-anchor="middle" '
            f'fill="{LIGHT}" font-size="10.5" class="mono-svg">{st}</text>'
        )
    parts.append(
        f'<text x="{px0 + pw / 2:.1f}" y="{h - 4}" text-anchor="middle" fill="{MUTED}" '
        f'font-size="10.5" font-weight="600">Optimizer Steps (batch=1 × grad_accum=8, lr=7e-5, 1.4 Epochs)</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 본편 16장 + 부록 5장 콘텐츠 조립
# ---------------------------------------------------------------------------


def build_slides() -> list[str]:
    """22장(본편 17 + 부록 5) 슬라이드 HTML 리스트를 반환한다."""
    slides: list[str] = []

    # ── SLIDE 01: MINIMAL KEYNOTE COVER ──────────────────────────────────────
    slides.append(
        """
<section class="slide slide-cover">
  <div class="cover-top">
    <span class="cover-pill">KANT LLM 1기 · 4차 실전 프로젝트 (Fine-tuning) · 3팀 삼강오륜</span>
    <span class="cover-date mono">2026-12-11</span>
  </div>
  <div class="cover-main">
    <div class="cover-kicker">DART 한국어 기업 공시 질의응답 서비스</div>
    <h1 class="cover-title">FinDart QA</h1>
    <p class="cover-sub">
      정확한 재무 수치와 원문 근거로 답하는 한국어 기업 공시 AI<br/>
      <strong>문제 발견부터 실패 · 돌파 · 실배포까지, 14일간의 정량 의사결정 여정</strong>
    </p>
    <div class="cover-journey">
      <div class="cj-node">
        <span class="cj-num mono">01</span>
        <div>
          <div class="cj-title">데이터 포렌식</div>
          <div class="cj-sub">오염·유실 격리 · 평가 신뢰성</div>
        </div>
      </div>
      <div class="cj-arrow">→</div>
      <div class="cj-node">
        <span class="cj-num mono">02</span>
        <div>
          <div class="cj-title">Post-Think SFT</div>
          <div class="cj-sub">추론 보존 · 답변 습관 교정</div>
        </div>
      </div>
      <div class="cj-arrow">→</div>
      <div class="cj-node">
        <span class="cj-num mono">03</span>
        <div>
          <div class="cj-title">정밀 발췌 RAG</div>
          <div class="cj-sub">실배포 8,192 한도 돌파</div>
        </div>
      </div>
      <div class="cj-arrow">→</div>
      <div class="cj-node cj-accent">
        <span class="cj-num mono">04</span>
        <div>
          <div class="cj-title">라이브 서비스</div>
          <div class="cj-sub">실시간 증분 · Langfuse 관측</div>
        </div>
      </div>
    </div>
  </div>
  <div class="cover-bottom">
    <div class="cover-team-flat">
      <strong>3팀 삼강오륜</strong>
      <span class="team-sep">|</span>
      <span>최재선 · 김경민 · 권오륜 · 김찬영</span>
    </div>
    <div class="cover-url mono">findart.29232923.xyz · aicampusLLM/team03</div>
  </div>
</section>
"""
    )

    # ── SLIDE 02: SCQA OPENING HOOK — SITUATION · COMPLICATION · QUESTION ───
    s2_bars = svg_horizontal_bars(
        [
            ("마크다운 표 포함 공시", 76.8, "76.8%", NAVY, "2단 서브헤더 18.3%"),
            ("질문에 회사명 완전 누락", 65.9, "65.9%", RED, "전체 풀 72.7%"),
            ("공시 본문 내 회사명 부재", 54.4, "54.4%", NAVY_MID, "공시 유형 부재 88.9%"),
            ("표 상단 (단위: …) 분리", 52.9, "52.9%", AMBER, "단위 누락·100배 오기 유발"),
        ],
        width=540,
        max_val=100.0,
        label_w=166,
        val_w=64,
        row_h=40,
        bar_h=21,
    )
    slides.append(
        slide_shell(
            stage_code="01",
            page_label="02 / 17",
            action_title_html=(
                '"LG디스플레이 매출 2,661조 원?!" — <span>표·단위 분리·회사명 누락</span> 때문에 '
                "공시 QA는 쉽게 무너진다"
            ),
            source_note="FinDartBench (14,444문항 · 905공시) · Q494 실제 Base 모델 오답 사례",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 0.96fr 1.04fr;">
  <div class="col-stack">
    <div class="card hook-card">
      <div class="card-title">실제 오답 훅 — 일반 LLM에 기업 공시를 그대로 맡기면 벌어지는 일</div>
      <div class="hook-q"><strong>Q (실제 평가 문항 <code>Q494</code>):</strong> LG디스플레이의 2024년말 매출액과 당기순이익은?</div>
      <div class="hook-src">
        <strong>공시 원문 표:</strong> 표 바깥 상단 <code>(단위: 백만원)</code> · 매출액 <code>26,615,347</code> (= <strong>26.6조 원</strong>)
      </div>
      <div class="hook-fail">
        <div class="hf-badge">파인튜닝 전 Base 모델(Qwen3-14B) 실제 답변</div>
        <div class="hf-quote">"2024년말 매출액은 <strong>26,615,347억원</strong> … 당기순이익은 <strong>-2,409,300억원</strong>"</div>
        <div class="hf-why">→ 표 상단 <code>백만원</code>을 <code>억원</code>으로 <strong>100배 치명 오기</strong> (26.6조 기업이 2,661조 원으로 둔갑!)</div>
      </div>
      <div class="hook-teaser">※ 이 치명적 오답이 어떻게 해결되었는지는 Act 3(Slide 12)에서 원문 대조로 회수합니다.</div>
    </div>

    <div class="card">
      <div class="card-title">프로젝트 목표 및 실배포 환경 제약</div>
      <div class="kv-list">
        <div><span class="kv-k">대상 사용자</span><span class="kv-v">재무 수치·변동 원인을 공시 원문과 대조 검증하는 애널리스트·실무자</span></div>
        <div><span class="kv-k">모델 · 서빙 제약</span><span class="kv-v"><code>Qwen3-14B</code> 4-bit (Unsloth) · <code>NVIDIA L4</code> · <strong>실배포 <code>8,192토큰</code> 한도</strong></span></div>
        <div><span class="kv-k">서비스 완결 범위</span><span class="kv-v">FastAPI 검색 + HF 학습 모델 호출 + 원문 하이라이트 + Langfuse 관측</span></div>
      </div>
    </div>
  </div>

  <div class="col-stack">
    <div class="card">
      <div class="card-title">왜 이런 오류가 반복되나? — FinDartBench 4대 도메인 난제 (12,016문항)</div>
      {s2_bars}
      <p class="small-note" style="margin-top:8px;">
        단위(천원·백만원·억원), 연결·별도 범위, 음수 괄호 <code>(100)</code>, 각주 예외를 한 글자만 놓쳐도 의사결정 치명 오류로 직결되며, 단순 Top-3 검색은 공시 표가 길어 8,192 한도를 빈번히 초과함.
      </p>
    </div>

    <div class="card question-box">
      <div class="qb-kicker mono">CORE QUESTION</div>
      <div class="qb-title">표·단위가 분리되고 회사명마저 빠진 905개 DART 공시에서,<br/>실배포 8,192토큰 한도 안에 정확한 수치와 원문 근거를 반환하려면?</div>
      <p class="qb-sub">단순 프롬프트나 일반 SFT·BM25만으로는 풀리지 않는 이 질문에 대한 저희 팀의 해답부터 먼저 말씀드립니다.</p>
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 03: SCQA ANSWER — CONCLUSION FIRST + CLEAR BASELINES + STORY MAP
    slides.append(
        slide_shell(
            stage_code="01",
            page_label="03 / 17",
            spotlight="결론 선제시 · 전체 여정",
            action_title_html=(
                "[결론 선제시] <span>'지식은 정밀 발췌 RAG, 습관은 Post-Think SFT'</span> — "
                "3대 정량 돌파와 전체 여정"
            ),
            source_note="sft-test-200(N=200) · test-200(N=200) · HF Dedicated vLLM(8,192) 실측 기준",
            body_html=f"""
<div class="card card-accent" style="padding:11px 16px; margin-bottom:10px;">
  <div class="dual-pill-grid" style="gap:14px;">
    <div class="mini-box" style="display:flex; gap:10px; align-items:flex-start;">
      <span class="tag tag-navy" style="margin-top:2px;">RAG · 지식</span>
      <p class="mini-p"><strong>공시 수치는 암기시키지 않고 정밀 발췌로 공급:</strong> 표 머리글·상단 단위줄·각주가 살아 있는 원문 줄만 <code>8,192</code> 한도 안에 투입</p>
    </div>
    <div class="mini-box" style="display:flex; gap:10px; align-items:flex-start;">
      <span class="tag tag-green" style="margin-top:2px;">SFT · 습관</span>
      <p class="mini-p"><strong>추론은 지키고 답변 습관만 교정:</strong> Base의 <code>&lt;think&gt;</code> 추론 분포는 보존하고, 누락·단위 오기·환각만 2단계로 정밀 교정</p>
    </div>
  </div>
</div>

<div class="exec-kpi-grid">
  <div class="exec-kpi">
    <div class="ek-top">
      <span class="tag tag-navy">Act 2 · SFT 단독 검증</span>
      <span class="ek-ctx mono">sft-test-200 (지정 원문 200문항)</span>
    </div>
    <div class="ek-compare">
      <div class="ek-side ek-before">
        <span class="ek-cap">Before · 파인튜닝 전 Base 직답</span>
        <strong class="mono">73 / 200</strong>
        <span class="ek-pct mono">36.5%</span>
      </div>
      <div class="ek-arrow">→</div>
      <div class="ek-side ek-after">
        <span class="ek-cap">After · 최종 v14 2-Stage 추론</span>
        <strong class="mono">118 / 200</strong>
        <span class="ek-pct ek-delta mono">59.0% (+22.5%p)</span>
      </div>
    </div>
    <div class="ek-foot">단일 어댑터로 직답(105)·추론(118) 모두 1위 · 기정답 <strong>95.7%</strong> 유지</div>
  </div>

  <div class="exec-kpi">
    <div class="ek-top">
      <span class="tag tag-green">Act 3 · 실배포 RAG 검증</span>
      <span class="ek-ctx mono">test-200 (실배포 8,192 · 200문항)</span>
    </div>
    <div class="ek-compare">
      <div class="ek-side ek-before">
        <span class="ek-cap">Before · 기존 BM25 직답</span>
        <strong class="mono">84 / 200</strong>
        <span class="ek-pct mono">42.0%</span>
      </div>
      <div class="ek-arrow">→</div>
      <div class="ek-side ek-after">
        <span class="ek-cap">After · 정밀 발췌 RAG + 2-Stage</span>
        <strong class="mono">125 / 200</strong>
        <span class="ek-pct ek-delta mono">62.5% (+41문항)</span>
      </div>
    </div>
    <div class="ek-foot">순수 1턴 · 보류 제외 <strong>66.5%</strong> · 독해 73.8% · 무환각 거절 <strong>80.0%</strong></div>
  </div>

  <div class="exec-kpi">
    <div class="ek-top">
      <span class="tag tag-amber">Act 3~4 · 실배포 안정성</span>
      <span class="ek-ctx mono">test-200 (HF vLLM 8,192 한도)</span>
    </div>
    <div class="ek-compare">
      <div class="ek-side ek-before">
        <span class="ek-cap">Before · 기존 BM25 (9,867자)</span>
        <strong class="mono">66 / 200건</strong>
        <span class="ek-pct mono" style="color:{RED};">33% 한도 초과</span>
      </div>
      <div class="ek-arrow">→</div>
      <div class="ek-side ek-after">
        <span class="ek-cap">After · 정밀 발췌 RAG (2,475자)</span>
        <strong class="mono">0 / 200건</strong>
        <span class="ek-pct ek-delta mono">입력 -74.9%</span>
      </div>
    </div>
    <div class="ek-foot">호출 실패 <strong>0건</strong> · 빠른 답변(6–8초) / 정밀 분석 2모드 라이브 운영</div>
  </div>
</div>

<div class="story-map">
  <div class="sm-head">지금부터 이 결론에 도달한 <strong>14일간의 5막 의사결정 스토리</strong>를 시간순으로 따라갑니다</div>
  <div class="sm-steps">
    <div class="sm-step"><span class="sm-num mono">Act 1</span><strong>데이터·평가 토대</strong><span>포렌식 · Judge · 기준선 (04–06)</span></div>
    <div class="sm-arr">→</div>
    <div class="sm-step"><span class="sm-num mono">Act 2</span><strong>SFT 실패→돌파</strong><span>4대 오류 · Post-Think (07–09)</span></div>
    <div class="sm-arr">→</div>
    <div class="sm-step"><span class="sm-num mono">Act 3</span><strong>RAG 채택 · 회수</strong><span>8,192 돌파 · 4후보 A/B (10–12)</span></div>
    <div class="sm-arr">→</div>
    <div class="sm-step"><span class="sm-num mono">Act 4</span><strong>서비스 · 시연</strong><span>5계층 구조 · 시연 영상 (13–14)</span></div>
    <div class="sm-arr">→</div>
    <div class="sm-step"><span class="sm-num mono">Act 5</span><strong>정직한 회고</strong><span>Base 우위 · 협업 · 교훈 (15–17)</span></div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 04: DATA FORENSICS (SPOTLIGHT 1-A) ─────────────────────────────
    slides.append(
        slide_shell(
            stage_code="02",
            page_label="04 / 17",
            spotlight="핵심 차별화 ① 데이터 포렌식",
            bridge=(
                "ACT 1 · 데이터·평가 토대",
                "모델 학습 전에 먼저 원천 데이터를 해부했습니다. 겉으로 보이지 않던 치명적 중복과 유실이 숨어 있었기 때문입니다.",
            ),
            action_title_html=(
                "원천 데이터 포렌식으로 <span>'70개 중복 지문'</span>과 "
                "<span>'업로드 43분 뒤 상단 5줄 헤더 유실'</span>을 찾아 격리했다"
            ),
            source_note="scripts/prepare_findart.py · src/corpus.py · PR #4 · PR #11",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 1fr 1fr;">
  <div class="card">
    <div class="card-title">결함 ① 서로 다른 doc_id 간 동일 본문 70건 중복 → SHA-256 무누수 분할</div>
    <svg viewBox="0 0 540 182" width="540" height="182" style="display:block;width:100%;height:auto;max-height:190px;" xmlns="http://www.w3.org/2000/svg">
      <rect x="6" y="10" width="148" height="72" rx="8" fill="{SLATE_SOFT}" stroke="{BORDER_STRONG}"/>
      <text x="80" y="34" text-anchor="middle" fill="{TEXT}" font-size="12" font-weight="800">원본 FinDartBench</text>
      <text x="80" y="53" text-anchor="middle" fill="{NAVY}" font-size="13" font-weight="800" class="mono-svg">14,444 문항</text>
      <text x="80" y="70" text-anchor="middle" fill="{MUTED}" font-size="10.5">doc_id 1,291개 (충돌 117)</text>

      <line x1="156" y1="46" x2="188" y2="46" stroke="{NAVY}" stroke-width="2"/>
      <polygon points="193,46 185,41 185,51" fill="{NAVY}"/>

      <rect x="195" y="10" width="156" height="72" rx="8" fill="{NAVY_SOFT}" stroke="#b8d4e0"/>
      <text x="273" y="32" text-anchor="middle" fill="{NAVY}" font-size="11.5" font-weight="800">SHA-256 + Union-Find</text>
      <text x="273" y="51" text-anchor="middle" fill="{TEXT}" font-size="12.5" font-weight="800" class="mono-svg">고유 지문 905건</text>
      <text x="273" y="69" text-anchor="middle" fill="{RED}" font-size="10.5" font-weight="700">동일 본문 70건 중복 발견</text>

      <line x1="353" y1="30" x2="385" y2="25" stroke="{GREEN}" stroke-width="2"/>
      <line x1="353" y1="62" x2="385" y2="70" stroke="{RED}" stroke-width="2"/>

      <rect x="387" y="4" width="148" height="44" rx="7" fill="{GREEN_SOFT}" stroke="{GREEN_BORDER}"/>
      <text x="461" y="23" text-anchor="middle" fill="{GREEN}" font-size="11.5" font-weight="800">Train/Dev 12,016</text>
      <text x="461" y="39" text-anchor="middle" fill="{MUTED}" font-size="10">중복 1,129문항 제거 완료</text>

      <rect x="387" y="56" width="148" height="44" rx="7" fill="{RED_SOFT}" stroke="{RED_BORDER}"/>
      <text x="461" y="75" text-anchor="middle" fill="{RED}" font-size="11.5" font-weight="800">Test 1,299 (시드 0)</text>
      <text x="461" y="91" text-anchor="middle" fill="{RED}" font-size="10" font-weight="700">Train/Dev 겹침 0건 증명</text>

      <rect x="6" y="108" width="529" height="64" rx="8" fill="#ffffff" stroke="{BORDER}"/>
      <text x="20" y="131" fill="{NAVY}" font-size="11.5" font-weight="800">추가 원천 데이터 함정 2건 선제 차단</text>
      <text x="20" y="150" fill="{MUTED}" font-size="11">• <tspan font-weight="700" fill="{TEXT}">단순 공시유형 필터 금지:</tspan> 동일 doc_id에 복수 본문 충돌(117건, QA 17.6%) → 하드 필터 시 정답 48.6% 탈락</text>
      <text x="20" y="165" fill="{MUTED}" font-size="11">• <tspan font-weight="700" fill="{TEXT}">채점표 5문항 정정(PR #11):</tspan> 원문과 불일치하던 Q6014·10830·12242·12267·13594 직접 교정</text>
    </svg>
  </div>

  <div class="card">
    <div class="card-title">결함 ② HF 데이터셋 업로드 43분 뒤 상단 5줄 헤더 유실 발견 → <code>Clean-N</code> 도입</div>
    <div class="forensic-box">
      <div class="f-commit">
        <span class="mono f-sha">d3886382</span>
        <span class="f-time mono">2026-03-19 04:05:36Z</span>
        <span class="f-desc">최초: <code>[입력 문서] 회사 / 문서유형 / H2 제목 / 청크 k/N</code> 5줄 헤더 포함</span>
      </div>
      <div class="f-diff-arrow">↓ <strong>43분 뒤</strong> 질문·답변 재생성 없이 상단 5줄 헤더만 절단 (<code>157.6MB → 155.2MB</code>)</div>
      <div class="f-commit f-commit-bad">
        <span class="mono f-sha" style="background:{RED};color:#fff;">ec9bbc2d</span>
        <span class="f-time mono">2026-03-19 04:48Z</span>
        <span class="f-desc"><code>H2 제목 · 청크 k/N</code> 영구 유실 → 질문+본문 회사명 부재 <strong>40.67%</strong>인데 정답 <strong>21.34%</strong>가 회사명 인용</span>
      </div>
    </div>
    <div class="callout callout-amber" style="margin-top:10px;">
      <strong>원인 규명 및 해결:</strong> 응답 모델은 프롬프트 첫 줄 <code>문서 제목: &#123;회사&#125;</code>를 보고 답했는데,
      기존 Judge는 본문만 보고 <code>지문 밖 주장</code>으로 오감점(블라인드 사후 감사 173건에서 정상 답변 3건 구제).
    </div>
    <div class="pill-row" style="margin-top:10px;">
      <span class="stat-pill">유실 헤더 4문항 식별 (<code>Q5835·5838·5842·11904</code>)</span>
      <span class="stat-pill stat-pill-green">공식 200문항 유지 + 유실 제외 <strong>Clean-N</strong> 병기</span>
      <span class="stat-pill stat-pill-navy"><code>pure_judge.md</code> 헤더 인용 무감점 규칙 공용화</span>
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 05: EVALUATION & JUDGE CALIBRATION (SPOTLIGHT 1-B) ─────────────
    slides.append(
        slide_shell(
            stage_code="02",
            page_label="05 / 17",
            spotlight="핵심 차별화 ① 평가 신뢰성",
            action_title_html=(
                "13,315문항 공통 채점표와 <span>6-앵커 Pure LLM Judge(일치율 95.8%)</span>로 "
                "모든 실험을 단일 잣대로 검증했다"
            ),
            source_note="src/evaluation/ · configs/evaluation/v1/ · PR #6 · PR #18 · reports/test-results.md",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 1.05fr 0.95fr;">
  <div class="col-stack">
    <div class="card">
      <div class="card-title">5대 공식 평가 세트 완전 격리 지도 (<code>scripts/evaluate.py check-key</code>)</div>
      <table class="tbl compact">
        <thead>
          <tr><th>세트</th><th class="num">규모</th><th>용도 및 누수 방지 규칙</th></tr>
        </thead>
        <tbody>
          <tr><td><code>train-dev.json</code></td><td class="num mono">12,016</td><td>학습·개발 자유 구성 (전이 공시 그룹 단위 분리 필수)</td></tr>
          <tr><td><code>calibration.json</code></td><td class="num mono">57</td><td>Judge 보정 및 6-앵커 추출 풀 (SFT 학습 제외)</td></tr>
          <tr><td><code>최종 SFT 학습 ID</code></td><td class="num mono">529</td><td>SFT 학습 337공시 그룹 → 후속 RAG 개발셋 추출 시 완전 제외</td></tr>
          <tr class="row-tint"><td><strong><code>sft-test-200.json</code></strong></td><td class="num mono"><strong>200</strong></td><td><strong>SFT 최종 1회 전용</strong> (기준선 오류 130 + 정상 대조 70, 겹침 0)</td></tr>
          <tr class="row-tint"><td><strong><code>test-200.json</code></strong></td><td class="num mono"><strong>200</strong></td><td><strong>프롬프트·RAG 최종 전용</strong> (Test 1,299 중 시드 42 고정)</td></tr>
        </tbody>
      </table>
    </div>
    <div class="card">
      <div class="card-title">3대 등급 · 9종 공식 오류 태그 · 3단 RAG 분해 지표</div>
      <div class="mini-3col">
        <div class="metric-chip">
          <div class="mc-top">① 검색 회수율</div>
          <div class="mc-val"><strong>정답 문서 포함</strong></div>
          <div class="mc-sub">검색 후보 내 정답 공시 비율</div>
        </div>
        <div class="metric-chip">
          <div class="mc-top">② 조건부 독해율</div>
          <div class="mc-val"><strong>근거 충분 시 정답</strong></div>
          <div class="mc-sub">근거 충분 판정 대비 완전 충족률</div>
        </div>
        <div class="metric-chip">
          <div class="mc-top">③ 무환각 거절률</div>
          <div class="mc-val"><strong>근거 부족 시 거절</strong></div>
          <div class="mc-sub">근거 부재 시 환각 없이 정직 거절</div>
        </div>
      </div>
      <p class="small-note" style="margin-top:8px;">
        <strong>공통 채점표:</strong> 13,315문항 · 필수 사실 <strong>22,643개</strong> · 1-based 근거 행 · 위변조 방지 해시(<code>request_id</code>) 검증
      </p>
    </div>
  </div>

  <div class="col-stack">
    <div class="card card-accent">
      <div class="card-title"><code>hybrid</code> → <code>pure_llm</code> 6-앵커 Calibration Gate 통과 실측 (PR #18)</div>
      <p class="small-note" style="margin-bottom:10px;">
        기존 정규식 기반 <code>hybrid</code>는 한글 분절 금액(<code>4조 3,766억</code>)·동치 환산에서 오감점 발생 →
        균형 6-앵커(등급별 2건) <code>pure_llm</code>으로 전환 후 Hold-out 24문항 검증 통과
      </p>
      <div class="kpi-4grid">
        <div class="kpi-box kpi-green">
          <div class="kb-lbl">Exact Accuracy</div>
          <div class="kb-val mono">95.8%</div>
          <div class="kb-req">기준 ≥85% (23/24)</div>
        </div>
        <div class="kpi-box kpi-navy">
          <div class="kb-lbl">Cohen's κ</div>
          <div class="kb-val mono">0.920</div>
          <div class="kb-req">기준 ≥0.75</div>
        </div>
        <div class="kpi-box kpi-navy">
          <div class="kb-lbl">Weighted κ</div>
          <div class="kb-val mono">0.867</div>
          <div class="kb-req">기준 ≥0.80</div>
        </div>
        <div class="kpi-box kpi-green">
          <div class="kb-lbl">False Pass</div>
          <div class="kb-val mono">0건</div>
          <div class="kb-req">기준 0건 엄수</div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">단일 Judge 편향 방어 — Dual-Judge 교차검증 (<code>test-200</code> N=794)</div>
      <p class="small-note" style="margin-bottom:8px;">
        경량 Judge(<code>gpt-6-luna low</code>)와 고정밀 Judge(<code>gemini-4-neon high</code>) 통합 블라인드 대조
      </p>
      <div class="bar-inline-list">
        <div class="bi-row">
          <span class="bi-lbl">완전 충족 이진 일치</span>
          <div class="bi-track"><div class="bi-fill" style="width:90.4%;background:{GREEN};"></div></div>
          <span class="bi-val mono" style="color:{GREEN};">90.4% (718/794)</span>
        </div>
        <div class="bi-row">
          <span class="bi-lbl">보류 제외 3등급 일치</span>
          <div class="bi-track"><div class="bi-fill" style="width:88.4%;background:{NAVY};"></div></div>
          <span class="bi-val mono" style="color:{NAVY};">88.4% (κ=0.796)</span>
        </div>
        <div class="bi-row">
          <span class="bi-lbl">4범주 완전 일치</span>
          <div class="bi-track"><div class="bi-fill" style="width:83.8%;background:{NAVY_MID};"></div></div>
          <span class="bi-val mono">83.8% (κ=0.729)</span>
        </div>
      </div>
      <p class="small-note" style="margin-top:8px;">
        + 보류·경계 문항 <strong>240여 건 사후 사람 블라인드 교차 검수</strong> 병행으로 채점 편향 차단
      </p>
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 06: BASELINE LOCK & 4 TARGET WEAKNESSES ────────────────────────
    s5_bars = svg_horizontal_bars(
        [
            ("① 요구 항목 · 대상 행 누락", 28, "28건", RED, "항목 23 + 행 5 (최다 오류)"),
            ("② 계산 · 증감 방향 오류", 20, "20건", AMBER, "비율·증감률·부호 반전"),
            ("③ 대상 · 계정 · 기간 혼동", 13, "13건", NAVY, "계정 10 + 기간 3"),
            ("④ 단위 · 금액 환산 오류", 8, "8건", NAVY_MID, "백만원/억원·% vs %p"),
            ("(참고) 지문 밖 주장 환각", 3, "3건", "#94a3b8", "단 1.5% — 4대 습관 오류가 핵심"),
        ],
        width=550,
        max_val=32.0,
        label_w=172,
        val_w=54,
        row_h=40,
        bar_h=22,
    )
    slides.append(
        slide_shell(
            stage_code="02",
            page_label="06 / 17",
            action_title_html=(
                "초기 탐색으로 <span>단순 지시 P0 + greedy 기준선(69.5%)</span>을 고정하고, "
                "오답 52건에서 <span>'4대 약점 표적'</span>을 도출했다"
            ),
            source_note="configs/sft-baseline/v1.json · docs/sft-baseline.md · PR #7 · #12 · #13 · #14",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 1.05fr 0.95fr;">
  <div class="card">
    <div class="card-title">P0 + greedy 지정 원문(Oracle) 오답 52건 분해 → SFT 4대 약점 표적</div>
    {s5_bars}
    <div class="callout callout-navy" style="margin-top:8px;">
      <strong>핵심 진단:</strong> 지정 원문 기준 <code>초기 T=0.7(128) → P0+greedy 139/200 (69.5%)</code>.
      지문 밖 환각은 <strong>1.5%(3건)</strong>에 불과하고, 오답이 <strong>누락·계산·대상·단위 4대 표적</strong>에 집중됨.
    </div>
  </div>

  <div class="col-stack">
    <div class="card">
      <div class="card-title">SFT 전 병렬 탐색 요약 (채택 vs 기각 A/B)</div>
      <table class="tbl compact">
        <thead>
          <tr><th style="width:31%;">탐색 축</th><th>핵심 결과</th><th style="width:17%;">결정</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Oracle P0+greedy</strong></td>
            <td><code>test-200</code> <strong>139/200 (69.5%)</strong> · 잘림 0 · L4 8,192 OOM 0건</td>
            <td><span class="tag tag-green">기준선 채택</span></td>
          </tr>
          <tr>
            <td><strong>한국어 BM25 + 표 보존</strong></td>
            <td>조사 제거 바이그램 + 회사 필터 + 표 보존 (Dev 80문항: <code>22→50</code>)</td>
            <td><span class="tag tag-green">공용 승격</span></td>
          </tr>
          <tr>
            <td><strong>프롬프트 V0→V6</strong></td>
            <td>자체 검증 지시로 <code>108→122/200 (+7%p)</code>, 단위 9→0 (단, 누락 +7)</td>
            <td><span class="tag tag-navy">SFT 인사이트</span></td>
          </tr>
          <tr>
            <td><strong>초기 RAG 청크 700</strong></td>
            <td>청크 확대+프롬프트 보강으로 잘림 <code>25.5→5.0%</code> · 근거 부족 34% 분리</td>
            <td><span class="tag tag-navy">역할 분리</span></td>
          </tr>
          <tr>
            <td><strong>샘플링 T=0.3 · 고정 청킹</strong></td>
            <td><code>T=0.3</code> Test 미재현(128→126) · 고정 800자 청킹 실답변 하락</td>
            <td><span class="tag tag-red">정량 기각</span></td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="card card-accent">
      <div class="card-title">팀 확정 SFT 기준선 Lock (<code>configs/sft-baseline/v1.json</code>, 12/03 합의)</div>
      <div class="lock-strip">
        <span><strong>Base:</strong> Qwen3-14B 4-bit (<code>46105e24</code>)</span>
        <span><strong>Prompt:</strong> P0 (원문 기반 간결 직답)</span>
        <span><strong>Decode:</strong> greedy · think=false</span>
        <span><strong>HW:</strong> L4 · batch=1 · r≤16 · 8,192/1,024</span>
      </div>
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 07: SFT EARLY FAILURE & 4-ERROR INSIGHT (SPOTLIGHT 2-A) ────────
    slides.append(
        slide_shell(
            stage_code="03",
            page_label="07 / 17",
            spotlight="핵심 차별화 ② SFT 돌파 서사",
            bridge=(
                "ACT 2 · SFT 돌파극",
                "단일 평가 잣대와 4대 약점을 고정하고 SFT를 시작했지만, 1차 병렬 실험은 전원 '기정답 회귀'라는 벽에 막혔습니다.",
            ),
            action_title_html=(
                "초기 병렬 SFT 실험은 모두 기정답 회귀에 막혔고, 4대 오류 분해로 "
                "<span>'형식 교정 vs 추론 한계'</span>를 입증했다"
            ),
            source_note="팀 병렬 SFT 실험 리포트 · PR #19~#22",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 0.92fr 1.08fr;">
  <div class="col-stack">
    <div class="card">
      <div class="card-title">1차 공통 벽 — 초기 SFT 전 트랙에서 NLL↓ vs 정답률↓ 충돌</div>
      <div class="fail-list">
        <div class="fail-item">
          <span class="tag tag-red">압축 교사 SFT</span>
          <span>짧게 합성한 교사 답안(225자)·2ep → <code>Dev 65/120</code> (기준 71 대비 <strong>-6</strong>), 원 분포 훼손</span>
        </div>
        <div class="fail-item">
          <span class="tag tag-red">단순 전면 SFT</span>
          <span>210건 단순 학습 → <code>Dev 37~41/90</code> (기준 44 미만), 기정답 49% 덮어쓰기</span>
        </div>
        <div class="fail-item">
          <span class="tag tag-red">패킹·장문 교정 SFT</span>
          <span>Unsloth 기본 패킹 버그(66→21묶음) + 3배 장문 교정본 → <strong>지문 밖 환각 2→8건</strong></span>
        </div>
        <div class="fail-item">
          <span class="tag tag-red">과적합 SFT (3ep)</span>
          <span>3 epoch 과적합(<code>50% &lt; 2ep 53%</code>) 및 중간 길이(2k–4k) 구간 암산 회귀</span>
        </div>
      </div>
    </div>
    <div class="card card-accent">
      <div class="card-title">2차 돌파 — 최소 수정(Minimal-Edit) + 1~2ep + 강한 LoRA(α=32)</div>
      <div class="kv-list">
        <div><span class="kv-k">최소 수정 전략</span><span class="kv-v">원 답안을 최소 수정해 최저 회귀(5건) 규명 → 560건 1ep <code>Model E</code> <strong>100/200 (+15%p)</strong></span></div>
        <div><span class="kv-k">기준선 오답 채굴</span><span class="kv-v">실제 P0 오답 채굴 + 산식 보강(267건, <code>α=32, lr=1e-4</code>) → <code>Exp 2</code> <strong>102/200</strong> (직답 1차 최고)</span></div>
        <div><span class="kv-k">분포 보존 · 정제</span><span class="kv-v">정상군 유지율 95.9% 확인 · 서두 정제로 환각 최저 10건 (단, 과압축 시 누락 34→43)</span></div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">결정적 실증 — 4대 오류 단독·조합 제어 실험 (공통 Dev 418문항)</div>
    {svg_riddlerio_ablation()}
    <div class="callout callout-green" style="margin-top:8px;">
      <strong>팀 전체의 전환점 (피벗 근거):</strong><br/>
      ① <code>thinking=false</code> SFT는 <strong>형식 오류(누락 53% · 단위 56%)</strong>만 고치고,
      <strong>추론 오류(계산·방향 27→38 악화)</strong>는 못 고침.<br/>
      ② 반대로 <code>P0 + enable_thinking=True</code> 검증(57문항)에서 계산 오류 27건 중
      <strong>16건 교정 · 회귀 0건 (p&lt;0.001)</strong> 확인 → <strong>Post-Think 아키텍처</strong>로 수렴.
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 08: 2-STAGE POST-THINK ARCHITECTURE (SPOTLIGHT 2-B) ────────────
    slides.append(
        slide_shell(
            stage_code="03",
            page_label="08 / 17",
            spotlight="핵심 차별화 ② 2-Stage Post-Think",
            action_title_html=(
                "Base <code>&lt;think&gt;</code>를 <span>-100 마스킹</span>으로 보존하고 추론을 2단계로 분리해 "
                "<span>'추론 유지 + 형식 교정'</span>을 동시 달성했다"
            ),
            source_note="src/postthink.py · configs/sft-postthink/v14.json · PR #21 · PR #24",
            body_html=f"""
<div class="card" style="padding:16px 20px;">
  <div class="card-title" style="margin-bottom:8px;">왜 단순 Thinking SFT는 실패했나? → 2-Stage Post-Think QLoRA 구조 해결</div>
  <svg viewBox="0 0 1140 248" width="1140" height="248" style="display:block;width:100%;height:auto;max-height:254px;" xmlns="http://www.w3.org/2000/svg">
    <!-- 상단: 학습 (Training) -->
    <rect x="6" y="8" width="1128" height="100" rx="10" fill="{CANVAS}" stroke="{BORDER_STRONG}"/>
    <rect x="6" y="8" width="110" height="100" rx="10" fill="{NAVY}"/>
    <text x="61" y="52" text-anchor="middle" fill="#fff" font-size="13" font-weight="800">학습 단계</text>
    <text x="61" y="72" text-anchor="middle" fill="#cde1ea" font-size="10.5">Post-Think QLoRA</text>

    <rect x="132" y="24" width="215" height="66" rx="7" fill="{SLATE_SOFT}" stroke="{BORDER_STRONG}"/>
    <text x="239" y="47" text-anchor="middle" fill="{MUTED}" font-size="11.5" font-weight="700">System + 공시 원문 + 질문</text>
    <text x="239" y="68" text-anchor="middle" fill="{LIGHT}" font-size="11" class="mono-svg">Loss Mask = -100 (무시)</text>

    <rect x="357" y="24" width="295" height="66" rx="7" fill="{AMBER_SOFT}" stroke="{AMBER_BORDER}"/>
    <text x="504" y="47" text-anchor="middle" fill="{AMBER}" font-size="11.5" font-weight="800">순정 Base &lt;think&gt; … &lt;/think&gt; + 빈 줄</text>
    <text x="504" y="68" text-anchor="middle" fill="{AMBER}" font-size="11" font-weight="700" class="mono-svg">Loss Mask = -100 (추론 분포 100% 보존)</text>

    <rect x="662" y="24" width="265" height="66" rx="7" fill="{GREEN_SOFT}" stroke="{GREEN_BORDER}" stroke-width="1.8"/>
    <text x="794" y="47" text-anchor="middle" fill="{GREEN}" font-size="12" font-weight="800">정제 최종 답변 (CE Loss 계산)</text>
    <text x="794" y="68" text-anchor="middle" fill="{GREEN}" font-size="11" font-weight="700">단위 · 누락 · 기업 판별 · 거절만 정밀 교정</text>

    <rect x="942" y="24" width="178" height="66" rx="7" fill="#ffffff" stroke="{BORDER}"/>
    <text x="1031" y="45" text-anchor="middle" fill="{NAVY}" font-size="11" font-weight="800">최종 v14 학습 설정</text>
    <text x="1031" y="63" text-anchor="middle" fill="{TEXT}" font-size="10.8" class="mono-svg">r=16, α=32, lr=7e-5</text>
    <text x="1031" y="79" text-anchor="middle" fill="{MUTED}" font-size="10.2" class="mono-svg">529건 · Loss 0.93→0.31</text>

    <!-- 하단: 추론 (Inference Dual Mode) -->
    <rect x="6" y="124" width="1128" height="116" rx="10" fill="#ffffff" stroke="{NAVY}" stroke-width="1.5"/>
    <rect x="6" y="124" width="110" height="116" rx="10" fill="{GREEN}"/>
    <text x="61" y="176" text-anchor="middle" fill="#fff" font-size="13" font-weight="800">듀얼 추론</text>
    <text x="61" y="196" text-anchor="middle" fill="#dcfce7" font-size="10.5">단일 어댑터 v14</text>

    <!-- Stage 1 -->
    <rect x="132" y="138" width="310" height="52" rx="7" fill="{NAVY_SOFT}" stroke="#b8d4e0"/>
    <text x="287" y="159" text-anchor="middle" fill="{NAVY}" font-size="12" font-weight="800">Stage 1 · disable_adapter() [Base 모델]</text>
    <text x="287" y="178" text-anchor="middle" fill="{MUTED}" font-size="10.8">순정 &lt;think&gt; 생성 (≤512 tok, greedy) · 산술·표 비교 수행</text>

    <line x1="444" y1="164" x2="478" y2="164" stroke="{NAVY}" stroke-width="2"/>
    <polygon points="483,164 475,159 475,169" fill="{NAVY}"/>

    <!-- Boundary -->
    <rect x="485" y="142" width="150" height="44" rx="7" fill="{AMBER_SOFT}" stroke="{AMBER_BORDER}"/>
    <text x="560" y="161" text-anchor="middle" fill="{AMBER}" font-size="11" font-weight="800">경계 강제 정합</text>
    <text x="560" y="177" text-anchor="middle" fill="{AMBER}" font-size="10.5" class="mono-svg">&lt;/think&gt; + 빈 줄 부착</text>

    <line x1="637" y1="164" x2="671" y2="164" stroke="{GREEN}" stroke-width="2"/>
    <polygon points="676,164 668,159 668,169" fill="{GREEN}"/>

    <!-- Stage 2 -->
    <rect x="678" y="138" width="280" height="52" rx="7" fill="{GREEN_SOFT}" stroke="{GREEN_BORDER}" stroke-width="1.5"/>
    <text x="818" y="159" text-anchor="middle" fill="{GREEN}" font-size="12" font-weight="800">Stage 2 · v14 LoRA 활성화 (정밀 분석)</text>
    <text x="818" y="178" text-anchor="middle" fill="{MUTED}" font-size="10.8">사고문 이어쓰기 · 최종 답 ≤768 tok</text>

    <rect x="970" y="138" width="150" height="52" rx="7" fill="{NAVY}" />
    <text x="1045" y="160" text-anchor="middle" fill="#fff" font-size="12" font-weight="800">2-Stage (b512g)</text>
    <text x="1045" y="178" text-anchor="middle" fill="#cde1ea" font-size="10.5" class="mono-svg">118/200 (59.0%)</text>

    <!-- Fast Bypass -->
    <rect x="132" y="198" width="826" height="32" rx="6" fill="{SLATE_SOFT}" stroke="{BORDER}"/>
    <text x="148" y="218" fill="{NAVY}" font-size="11.2" font-weight="700">빠른 답변 직답 모드 (기준선 Lock 호환): <tspan fill="{MUTED}" font-weight="500">Stage 1 생략 → 동일 v14 어댑터로 thinking=false 직답 (1인 6–8초, 태그 노출 0건)</tspan></text>
    <rect x="970" y="198" width="150" height="32" rx="6" fill="{NAVY_SOFT}" stroke="#b8d4e0"/>
    <text x="1045" y="218" text-anchor="middle" fill="{NAVY}" font-size="11" font-weight="800" class="mono-svg">직답 105 (52.5%)</text>
  </svg>
</div>

<div class="grid-2" style="grid-template-columns: 1fr 1fr; margin-top:12px;">
  <div class="card">
    <div class="card-title">이전 실패 해결 — "어댑터 직접 Thinking" 시 3-토큰 스킵 현상 규명</div>
    <p class="body-p">
      두 독립 실험에서 동일 현상 확인: <code>&lt;think&gt;</code>를 <code>-100</code> 마스킹한 어댑터가 직접 Thinking을 생성하면
      사고 토큰을 이어갈 학습 신호가 없어 <strong>3토큰 만에 <code>&lt;/think&gt;</code>를 닫아 버림</strong>.
      → Stage 1에서 <strong><code>disable_adapter()</code>(vLLM에서는 <code>qwen3-14b-base</code>)</strong>를 호출해 완전 해결.
    </p>
  </div>
  <div class="card">
    <div class="card-title">최종 학습 데이터 구성 (무누수 529건 · 337개 공시 그룹)</div>
    <div class="kv-list">
      <div><span class="kv-k">비압축 메타정제 419건</span><span class="kv-v">과압축 시 누락이 늘던 부작용을 없애고, 세부 불릿·단위는 유지한 채 비근거 서두만 제거</span></div>
      <div><span class="kv-k">다중 후보 RAG 110건</span><span class="kv-v">Top-3 후보 중 2·3위 정답 문서 복구 45건 · 기간 판별 18건 · 근거 부재 거절 12건 학습</span></div>
      <div><span class="kv-k">학습 수렴 로그</span><span class="kv-v">RunPod A100 134step · CE Loss <strong>0.9293 → 0.3084</strong> 안정 수렴 (상세 부록 A4)</span></div>
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 08: SFT FINAL LEADERBOARD (SPOTLIGHT 2-C) ──────────────────────
    s8_bars = svg_horizontal_bars(
        [
            ("P0 기준선 (무학습 직답)", 73, "73 (36.5%)", "#94a3b8", "오답교정 4 · 기정답 69"),
            ("과압축 정제 SFT (v13)", 95, "95 (47.5%)", "#64748b", "환각 최저 10건"),
            ("강화 LoRA SFT (v12)", 97, "97 (48.5%)", "#64748b", "+3 블라인드 구제"),
            (
                "Minimal-Edit 1ep (Model E)*",
                100,
                "100 (50.0%)*",
                "#475569",
                "별도 단일 채점 (+15%p)*",
            ),
            ("P0 오답 채굴 SFT (Exp 2)", 102, "102 (51.0%)", NAVY_MID, "직답 1차 최고 (+29)"),
            ("최종 v14 · 직답 (p0lock)", 105, "105 (52.5%)", NAVY, "기준선 Lock 최고 (+32)"),
            ("최소수정 2-Stage (minedit)", 114, "114 (57.0%)", "#0d9488", "2-Stage 대조군 (+41)"),
            (
                "최종 v14 · 2-Stage (b512g)",
                118,
                "118 (59.0%)",
                GREEN,
                "Clean 60.2% · +45 (p<1e-4)",
            ),
        ],
        width=660,
        max_val=130.0,
        label_w=192,
        val_w=108,
        row_h=40,
        bar_h=22,
        ref_line=(73, "P0 기준 = 73"),
    )
    slides.append(
        slide_shell(
            stage_code="03",
            page_label="09 / 17",
            spotlight="핵심 차별화 ② SFT 최종 성과",
            action_title_html=(
                "최종 제출 모델 <code>v14</code>가 <code>sft-test-200</code>에서 "
                "<span>직답(105)과 2-Stage 추론(118, +22.5%p)</span> 모두 1위를 달성했다"
            ),
            source_note="reports/test-results.md · aicampusLLM/team03 @ 622d4cd8 · pure_llm 6-앵커 블라인드",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 1.32fr 0.68fr;">
  <div class="card">
    <div class="card-title"><code>sft-test-200</code> (N=200 · 기준선 오류 130 + 정상 70) 병렬 SFT 후보 비교</div>
    {s8_bars}
    <p class="small-note" style="margin-top:4px;">
      ※ 오답 130+정상 70으로 어렵게 설계한 SFT 전용셋(기준 73/200). <strong>Train 선호쌍 11쌍+ · DPO 미실행 사유 → 부록 A2</strong>.<br/>
      * <code>Model E</code>는 <code>gpt-6.2-sol</code> 단독 채점(동일 배치 P0=70 대비 +30). <code>v14</code> 두 트랙은 공식 통합 블라인드 채점(보류 0건).
    </p>
  </div>

  <div class="col-stack">
    <div class="card card-accent">
      <div class="card-title">단일 가중치 <code>v14</code>의 2-Stage 추론 전환 효과</div>
      <div class="stat-big-row">
        <div class="sb-item">
          <div class="sb-lbl">오답 130 교정률</div>
          <div class="sb-val mono" style="color:{NAVY};">39.2%</div>
          <div class="sb-sub">개선 51 / 130 문항</div>
        </div>
        <div class="sb-item">
          <div class="sb-lbl">정상 70 유지율</div>
          <div class="sb-val mono" style="color:{GREEN};">95.7%</div>
          <div class="sb-sub">유지 67 · 악화 3 / 70</div>
        </div>
      </div>
      <div class="callout callout-green" style="margin-top:10px;">
        <strong>동일 어댑터 직답(<code>p0lock</code>) → 2-Stage(<code>b512g</code>) 순증 +13건 (+6.5%p):</strong><br/>
        • <code>계산·방향 오류</code> <strong>38 → 23건 (-15건)</strong> 급감<br/>
        • 정상 70 유지율 <strong>88.6% → 95.7%</strong> 방어<br/>
        • 빈 응답 <strong>0건</strong> · <code>&lt;think&gt;</code> 태그 노출 <strong>0건</strong>
      </div>
    </div>

    <div class="card">
      <div class="card-title">4대 오류 태그 전 영역 최저 수준 도달</div>
      <table class="tbl compact">
        <thead><tr><th>오류 유형</th><th class="num">직답 (p0lock)</th><th class="num">2-Stage (b512g)</th></tr></thead>
        <tbody>
          <tr><td>계산·방향 오류</td><td class="num mono">38</td><td class="num mono" style="color:{GREEN};font-weight:800;">23 (-15)</td></tr>
          <tr><td>요구 항목 누락</td><td class="num mono">37</td><td class="num mono" style="color:{GREEN};font-weight:700;">31 (-6)</td></tr>
          <tr><td>대상·계정 혼동</td><td class="num mono">25</td><td class="num mono" style="color:{GREEN};font-weight:700;">21 (-4)</td></tr>
          <tr><td>단위 오류 / 지문 밖 환각</td><td class="num mono">4 / 10</td><td class="num mono" style="color:{GREEN};font-weight:700;">3 / 9</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 10: H5 PRECISION-SPAN RAG DESIGN (SPOTLIGHT 3-A) ───────────────
    slides.append(
        slide_shell(
            stage_code="04",
            page_label="10 / 17",
            spotlight="핵심 차별화 ③ 정밀 발췌 RAG",
            bridge=(
                "ACT 3 · 실배포 RAG 돌파",
                "최종 v14 모델은 확정됐지만, 실배포 HF vLLM 서버에 붙이는 순간 '8,192토큰 한도 초과(33%)'라는 새 벽을 만났습니다.",
            ),
            action_title_html=(
                "실배포 8,192 토큰 한도(단순 Top-3 33% 초과)를 시맨틱 DB 기반 "
                "<span>H5 정밀 발췌 RAG</span>로 돌파했다"
            ),
            source_note="src/rag/crag/ · scripts/prepare_semantic_catalog.py · PR #28 · PR #35",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 0.85fr 1.15fr;">
  <div class="card">
    <div class="card-title">실배포 병목 — 기존 BM25 Top-3의 8,192 컨텍스트 초과</div>
    <svg viewBox="0 0 430 165" width="430" height="165" style="display:block;width:100%;height:auto;max-height:175px;" xmlns="http://www.w3.org/2000/svg">
      <!-- H0 bar -->
      <text x="8" y="22" fill="{RED}" font-size="12" font-weight="800">기존 BM25 Top-3 (H0)</text>
      <rect x="8" y="30" width="380" height="28" rx="6" fill="{RED_SOFT}" stroke="{RED_BORDER}"/>
      <rect x="8" y="30" width="380" height="28" rx="6" fill="{RED}" fill-opacity="0.82"/>
      <text x="18" y="49" fill="#fff" font-size="11.5" font-weight="700" class="mono-svg">9,867자 · 6,344 tok (노이즈 72.2%)</text>
      <!-- 8192 limit line -->
      <line x1="305" y1="10" x2="305" y2="146" stroke="{TEXT}" stroke-width="1.6" stroke-dasharray="4 3"/>
      <text x="305" y="160" text-anchor="middle" fill="{TEXT}" font-size="10.5" font-weight="800">HF vLLM 8,192 한도</text>

      <!-- H5 bar -->
      <text x="8" y="92" fill="{GREEN}" font-size="12" font-weight="800">H5 정밀 발췌 RAG (H5_v6)</text>
      <rect x="8" y="100" width="380" height="28" rx="6" fill="#f1f5f9"/>
      <rect x="8" y="100" width="96" height="28" rx="6" fill="{GREEN}"/>
      <text x="112" y="119" fill="{GREEN}" font-size="12" font-weight="800" class="mono-svg">2,475자 · 1,733 tok (-74.9%)</text>
    </svg>
    <div class="kpi-3mini" style="margin-top:10px;">
      <div class="km-box"><span class="km-lbl">8,192 초과</span><strong class="mono" style="color:{GREEN};">66 → 0건</strong></div>
      <div class="km-box"><span class="km-lbl">신호 밀도</span><strong class="mono" style="color:{NAVY};">4.7 → 18.0%</strong></div>
      <div class="km-box"><span class="km-lbl">멀티턴 30턴</span><strong class="mono" style="color:{GREEN};">30/30 (100%)</strong></div>
    </div>
    <div class="callout callout-navy" style="margin-top:12px;">
      <strong>발제 범위 정합:</strong> 외부 자율 에이전트가 아닌, 로컬 SQLite 카탈로그에서
      최대 3스텝으로 정밀 줄 번호(<code>line_ranges</code>)만 발췌하는 <strong>통제형 RAG 검색 파이프라인</strong>.
    </div>
  </div>

  <div class="card">
    <div class="card-title">H5 Precision-Span RAG 3단계 아키텍처 (<code>src/rag/crag/precision_graph.py</code>)</div>
    <svg viewBox="0 0 620 296" width="620" height="296" style="display:block;width:100%;height:auto;max-height:310px;" xmlns="http://www.w3.org/2000/svg">
      <!-- Stage 1 -->
      <rect x="8" y="8" width="604" height="76" rx="9" fill="{NAVY_SOFT}" stroke="#b8d4e0"/>
      <rect x="8" y="8" width="28" height="76" rx="6" fill="{NAVY}"/>
      <text x="22" y="51" text-anchor="middle" fill="#fff" font-size="13" font-weight="800" class="mono-svg">1</text>
      <text x="48" y="30" fill="{NAVY}" font-size="12.5" font-weight="800">오프라인 1회 시맨틱+구조 SQLite 인덱싱 (catalog_v2.sqlite3)</text>
      <text x="48" y="51" fill="{TEXT}" font-size="11.2">905개 공시 전체를 사전 구조화: <tspan font-weight="700" class="mono-svg">표 2,307 · 절 6,176 · 행그룹 1,971 · 각주 5,721 · 합계행 369</tspan></text>
      <text x="48" y="70" fill="{MUTED}" font-size="10.8">런타임 GPU 리랭커 없이 BM25 + KURE-v3 하이브리드 RRF로 Top-5 시맨틱 카드 + Top-3 줄번호 미리보기 생성</text>

      <!-- Arrow -->
      <line x1="310" y1="86" x2="310" y2="104" stroke="{NAVY}" stroke-width="2"/>
      <polygon points="310,108 305,100 315,100" fill="{NAVY}"/>

      <!-- Stage 2 -->
      <rect x="8" y="110" width="604" height="76" rx="9" fill="#ffffff" stroke="{BORDER_STRONG}"/>
      <rect x="8" y="110" width="28" height="76" rx="6" fill="{NAVY_MID}"/>
      <text x="22" y="153" text-anchor="middle" fill="#fff" font-size="13" font-weight="800" class="mono-svg">2</text>
      <text x="48" y="132" fill="{NAVY}" font-size="12.5" font-weight="800">경량 오케스트레이터 (gpt-6-luna low, P50 1.89s) · 4종 통제 도구</text>
      <rect x="48" y="143" width="128" height="29" rx="5" fill="{SLATE_SOFT}" stroke="{BORDER}"/>
      <text x="112" y="162" text-anchor="middle" fill="{TEXT}" font-size="10.8" font-weight="700" class="mono-svg">query_struct_db</text>
      <rect x="184" y="143" width="118" height="29" rx="5" fill="{SLATE_SOFT}" stroke="{BORDER}"/>
      <text x="243" y="162" text-anchor="middle" fill="{TEXT}" font-size="10.8" font-weight="700" class="mono-svg">search_hybrid</text>
      <rect x="310" y="143" width="128" height="29" rx="5" fill="{SLATE_SOFT}" stroke="{BORDER}"/>
      <text x="374" y="162" text-anchor="middle" fill="{TEXT}" font-size="10.8" font-weight="700" class="mono-svg">read_lines (≤80)</text>
      <rect x="446" y="143" width="154" height="29" rx="5" fill="{GREEN_SOFT}" stroke="{GREEN_BORDER}"/>
      <text x="523" y="162" text-anchor="middle" fill="{GREEN}" font-size="10.8" font-weight="800" class="mono-svg">commit_evidence</text>

      <!-- Arrow -->
      <line x1="310" y1="188" x2="310" y2="206" stroke="{GREEN}" stroke-width="2"/>
      <polygon points="310,210 305,202 315,202" fill="{GREEN}"/>

      <!-- Stage 3 -->
      <rect x="8" y="212" width="604" height="76" rx="9" fill="{GREEN_SOFT}" stroke="{GREEN_BORDER}" stroke-width="1.5"/>
      <rect x="8" y="212" width="28" height="76" rx="6" fill="{GREEN}"/>
      <text x="22" y="255" text-anchor="middle" fill="#fff" font-size="13" font-weight="800" class="mono-svg">3</text>
      <text x="48" y="234" fill="{GREEN}" font-size="12.5" font-weight="800">결정론적 스팬 조립기 + 표 상단 단위줄 · 거절 게이트 보강</text>
      <text x="48" y="255" fill="{TEXT}" font-size="11.2">확정된 <tspan class="mono-svg" font-weight="700" fill="{NAVY}">line_ranges</tspan>에 <tspan font-weight="700">조상 소제목 · 표 다단 머리글 · 상단 분리 단위줄(265표) · 상위 기간행 · 각주</tspan> 자동 결합</text>
      <text x="48" y="274" fill="{MUTED}" font-size="10.8">+ 실서비스 전용 <tspan class="mono-svg" font-weight="700" fill="{NAVY}">out_of_scope / insufficient</tspan> 거절 게이트로 코퍼스 외 60% 즉시 차단 (14B 호출 0회)</text>
    </svg>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 11: 4-CANDIDATE RAG ADOPTION A/B (SPOTLIGHT 3-B) ───────────────
    slides.append(
        slide_shell(
            stage_code="04",
            page_label="11 / 17",
            spotlight="핵심 차별화 ③ RAG 공정 채택",
            action_title_html=(
                "같은 125/200이라도 조건은 다르다 — <span>순수 1턴 · 8,192 무실패 · 거절 80%</span>의 "
                "<code>H5_v6</code>를 실서비스로 채택했다"
            ),
            source_note="reports/rag-adoption-decision.md · PR #32 · #36 · #38 · #41 · #42",
            body_html=f"""
<div class="card" style="padding:14px 18px;">
  <div class="card-title">고정 <code>v14</code> 모델 위 4개 병렬 RAG 후보 <code>test-200</code> 정량 비교표</div>
  <table class="tbl">
    <thead>
      <tr>
        <th>RAG 후보 아키텍처</th>
        <th>평가 조건 · 추론 환경</th>
        <th class="num">v14 2-Stage<br/><span style="font-weight:500;">(보류 제외)</span></th>
        <th class="num">v14 직답</th>
        <th class="num">충분 시 독해</th>
        <th class="num">부족 시 거절<br/><span style="font-weight:500;">(환각률)</span></th>
        <th class="num">평균 입력 ·<br/>8,192 실패</th>
        <th>채택 결정</th>
      </tr>
    </thead>
    <tbody>
      <tr class="row-win">
        <td><strong>후보 A · <code>H5_v6</code> 정밀 발췌</strong><br/><span class="tbl-sub">시맨틱 DB + 4종 통제 도구</span></td>
        <td><strong>순수 1턴</strong> · 실배포 HF vLLM (<code>8,192</code>)</td>
        <td class="num mono"><strong>125/200</strong><br/><span class="tbl-sub-g">62.5% (66.5%)</span></td>
        <td class="num mono"><strong>114/200</strong><br/><span class="tbl-sub">57.0% (~8초)</span></td>
        <td class="num mono"><strong>73.8%</strong></td>
        <td class="num mono"><strong>80.0%</strong><br/><span class="tbl-sub-g">핵심환각 13건</span></td>
        <td class="num mono"><strong>1,733 tok</strong><br/><span class="tbl-sub-g">실패 0건</span></td>
        <td><span class="tag tag-green">메인 채택</span></td>
      </tr>
      <tr>
        <td><strong>후보 B · <code>M1_wide_top3</code></strong><br/><span class="tbl-sub">BM25+bge-m3+reranker</span></td>
        <td><span style="color:{RED};font-weight:700;">2턴 상한 (52건 정답회사 주입)</span><br/><span class="tbl-sub">Colab L4 (<code>12,288</code>)</span></td>
        <td class="num mono">125/200<br/><span class="tbl-sub">62.5% (62.8%)</span></td>
        <td class="num mono">107/200<br/><span class="tbl-sub">Base 118</span></td>
        <td class="num mono">72.3%</td>
        <td class="num mono" style="color:{RED};font-weight:700;">55.6%<br/><span class="tbl-sub-r">환각 44.4%</span></td>
        <td class="num mono">~10,800자<br/><span class="tbl-sub-r">8,192 미검증</span></td>
        <td><span class="tag tag-red">미채택</span></td>
      </tr>
      <tr>
        <td><strong>후보 C · 하이브리드 1턴</strong><br/><span class="tbl-sub">BM25+BGE-M3+reranker+점검</span></td>
        <td><strong>순수 1턴</strong> (오라클 미공급)<br/><span class="tbl-sub">Colab L4 · 후보 B 공정 대조군</span></td>
        <td class="num mono">102/200<br/><span class="tbl-sub">51.0% (51.3%)</span></td>
        <td class="num mono">—</td>
        <td class="num mono">66.7%</td>
        <td class="num mono"><strong>80.9%</strong><br/><span class="tbl-sub">환각 19.1%</span></td>
        <td class="num mono">넓은 발췌<br/><span class="tbl-sub">Colab 0건</span></td>
        <td><span class="tag tag-navy">공정 대조군</span></td>
      </tr>
      <tr>
        <td><strong>후보 D · 경량 BM25 Top-2</strong><br/><span class="tbl-sub">순수 BM25 무과금 Top-2</span></td>
        <td><strong>순수 1턴</strong> · 실배포 HF vLLM (<code>8,192</code>)</td>
        <td class="num mono">95/200<br/><span class="tbl-sub">47.5% (50.8%)</span></td>
        <td class="num mono">88/200<br/><span class="tbl-sub">Base·Exp2 86</span></td>
        <td class="num mono">—</td>
        <td class="num mono">역질문 ON<br/><span class="tbl-sub">미흡 33건 차단</span></td>
        <td class="num mono">4,744 tok<br/><span class="tbl-sub">실패 0건</span></td>
        <td><span class="tag tag-gray">경량 참고선</span></td>
      </tr>
    </tbody>
  </table>
</div>

<div class="grid-2" style="grid-template-columns: 1fr 1fr; margin-top:12px;">
  <div class="card card-accent">
    <div class="card-title">왜 후보 B(125)가 아니라 후보 A <code>H5_v6</code>(125)인가? — 3대 근거</div>
    <div class="kv-list">
      <div><span class="kv-k">① 공정 대조 증명</span><span class="kv-v">후보 B에서 52건 정답 회사 주입을 제거한 동일 계열 <strong>후보 C(순수 1턴)는 51.0% (-11.5%p)</strong> → 순수 1턴 최강은 <code>H5_v6</code></span></div>
      <div><span class="kv-k">② 안전성 · 배포 제약</span><span class="kv-v">후보 B는 근거 부족 환각 <strong>44.4%</strong> + <code>12,288</code> Colab + 실시간 GPU 리랭커 필요 → ARM64 CPU 운영 서버 부적합</span></div>
      <div><span class="kv-k">③ 듀얼 UX 완성</span><span class="kv-v"><code>H5_v6</code>는 <code>정밀 분석(62.5%)</code> + <code>빠른 답변(57.0%, 6–8초)</code> + 로컬 RRF 폴백 3단 구성 가능</span></div>
    </div>
  </div>
  <div class="card">
    <div class="card-title">Hold-out A/B 검증으로 과감히 기각한 후속 아이디어 2건</div>
    <div class="fail-list">
      <div class="fail-item">
        <span class="tag tag-red">예산 896+체크리스트</span>
        <span>Dev 120에서는 <code>68→74</code>였으나 <code>test-200</code>에서 <strong>124 vs 125 완전 동률(p=1.0)</strong> + 지연만 <strong>1.73배</strong>(P50 84s→148s) → 기각</span>
      </div>
      <div class="fail-item">
        <span class="tag tag-red">저유사도 컷오프</span>
        <span>Dev 120 정상 문항 회수 하락 확인 후 제거 — 검증 통과한 <strong>상단 분리 단위줄 상속(265표) + 코퍼스 외 거절 게이트(60%)</strong>만 채택</span>
      </div>
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 12: QUALITATIVE SIDE-BY-SIDE & WATERFALL ───────────────────────
    slides.append(
        slide_shell(
            stage_code="04",
            page_label="12 / 17",
            action_title_html=(
                "동일 공시 원문 대조에서 <code>v14</code>는 <span>서두 Q494 100배 오기와 표 비교</span>를 교정했고, "
                "<span>84→125(+41문항, p=1e-7)</span>로 도약했다"
            ),
            source_note="동일 RAG 158문항 대조(Q494) · sft-test-200(Q2011) · test-200 통합 블라인드",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 1fr 1fr;">
  <div class="card">
    <div class="card-title">★ 서두(Slide 02) <code>Q494</code> 100배 오기 완전 해결 — LG디스플레이</div>
    <div class="qa-q"><strong>Q.</strong> LG디스플레이의 2024년말 기준 매출액과 당기순이익 및 전년 대비 변화는?</div>
    <div class="qa-src"><strong>원문 근거 표:</strong> <code>(단위: 백만원)</code> · 매출 <code>26,615,347</code> (전년 <code>21,330,819</code>) · 순이익 <code>-2,409,300</code> (전년 <code>-2,576,729</code>)</div>
    <div class="qa-compare">
      <div class="qa-box qa-bad">
        <div class="qa-head"><span class="tag tag-red">Base (미흡 · 단위 오류)</span></div>
        <p>"2024년말 매출액은 <strong>26,615,347억원</strong>… 당기순이익은 <strong>-2,409,300억원</strong>"</p>
        <div class="qa-why">→ 표 상단 <code>백만원</code>을 <code>억원</code>으로 100배 치명 오기 (2,661조 원으로 둔갑)</div>
      </div>
      <div class="qa-box qa-good">
        <div class="qa-head"><span class="tag tag-green">v14 (완전 충족)</span></div>
        <p>"매출액 <strong>26,615,347백만원</strong>(전년 대비 +5,284,528백만원), 순이익 <strong>-2,409,300백만원</strong>(+167,429백만원 개선)"</p>
        <div class="qa-why">→ 단위·증감액·방향 100% 정확 (동일 RAG 158문항 단위 오류 <strong>7건 → 0건</strong>)</div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">실제 대조 ② 2-Stage &lt;think&gt; 표 비교 교정 — <code>Q2011</code> (LG전자 · sft-test-200)</div>
    <div class="qa-q"><strong>Q.</strong> 2024년 연결기준 매출 비중이 가장 높은 사업부문과 매출액·비중은?</div>
    <div class="qa-src"><strong>원문 근거 표:</strong> H&amp;A <code>332,033억원 (37.8%)</code> · HE <code>152,291억원</code> · VS <code>106,205억원</code> · 이노텍 <code>212,008억원 (24.2%)</code></div>
    <div class="qa-compare">
      <div class="qa-box qa-bad">
        <div class="qa-head"><span class="tag tag-red">v14 직답 (미흡 · 계산/대상)</span></div>
        <p>"가장 높은 사업부문은 <strong>이노텍</strong>이며, 매출액은 <strong>212,008억원, 비중 24.2%</strong>입니다."</p>
        <div class="qa-why">→ <code>&lt;think&gt;</code> 없이 직답 시 표 하단 행을 최댓값으로 오판</div>
      </div>
      <div class="qa-box qa-good">
        <div class="qa-head"><span class="tag tag-green">v14 2-Stage (완전 충족)</span></div>
        <p>"가장 높은 사업부문은 <strong>H&amp;A</strong>이며, 매출액은 <strong>332,033억원, 비중 37.8%</strong>입니다."</p>
        <div class="qa-why">→ Stage 1 순정 Base가 전 행 크기 비교 후 Stage 2가 정확 출력</div>
      </div>
    </div>
  </div>
</div>

<div class="card" style="margin-top:12px; padding:12px 16px;">
  <div class="card-title" style="margin-bottom:4px;">공식 <code>test-200</code> 종단간 단계별 성능 도약 (H0→H5 쌍대: <strong>개선 57 · 유지 68 · 악화 13</strong> · 보류 13)</div>
  {svg_test200_waterfall()}
</div>
""",
        )
    )

    # ── SLIDE 13: END-TO-END SYSTEM ARCHITECTURE ─────────────────────────────
    slides.append(
        slide_shell(
            stage_code="05",
            page_label="13 / 17",
            bridge=(
                "ACT 4 · 서비스 · 시연 영상",
                "검증된 v14 모델과 H5 정밀 발췌 RAG를, 사용자가 실시간으로 묻고 공시 원문까지 검증할 수 있는 단일 서비스로 완결했습니다.",
            ),
            action_title_html=(
                "단일 FastAPI 컨테이너 안에 <span>H5 RAG · 듀얼 14B · Document Studio · "
                "DB 대화 저장 · Langfuse</span>를 완결했다"
            ),
            source_note="docs/architecture.md · src/service/ · web/ · deployment/ · PR #26~#47",
            body_html=f"""
<div class="card" style="padding:16px 20px;">
  <div class="card-title" style="margin-bottom:8px;">FinDart QA 프로덕션 5계층 End-to-End 아키텍처 (<code>findart.29232923.xyz</code> · ARM64 단일 컨테이너)</div>
  <svg viewBox="0 0 1140 296" width="1140" height="296" style="display:block;width:100%;height:auto;max-height:310px;" xmlns="http://www.w3.org/2000/svg">
    <!-- Layer 1: Frontend -->
    <rect x="6" y="8" width="205" height="278" rx="10" fill="{NAVY_SOFT}" stroke="#b8d4e0" stroke-width="1.5"/>
    <rect x="6" y="8" width="205" height="32" rx="8" fill="{NAVY}"/>
    <text x="108" y="29" text-anchor="middle" fill="#fff" font-size="12" font-weight="800">1. React 19 + Vite SPA</text>
    <text x="18" y="62" fill="{TEXT}" font-size="11.2" font-weight="700">• 일반 / 점검 모드 분리</text>
    <text x="26" y="79" fill="{MUTED}" font-size="10.2">정밀분석 ↔ 빠른답변 토글</text>
    <text x="18" y="104" fill="{TEXT}" font-size="11.2" font-weight="700">• 근거 계층 트리 (1-1, 1-2)</text>
    <text x="26" y="121" fill="{MUTED}" font-size="10.2">원문 하이라이트 · 표 가로 스크롤</text>
    <text x="18" y="146" fill="{TEXT}" font-size="11.2" font-weight="700">• Resumable SSE 재부착</text>
    <text x="26" y="163" fill="{MUTED}" font-size="10.2">F5 새로고침해도 응답 자동 복구</text>
    <text x="18" y="188" fill="{TEXT}" font-size="11.2" font-weight="700">• Document Studio</text>
    <text x="26" y="205" fill="{MUTED}" font-size="10.2">.md/.txt/.pdf 업로드 · 미리보기</text>
    <text x="18" y="230" fill="{TEXT}" font-size="11.2" font-weight="700">• 지연 분해 &amp; 진단 드로어</text>
    <text x="26" y="247" fill="{MUTED}" font-size="10.2">검색(Luna) vs 생성(TTFT/Decode)</text>
    <text x="26" y="269" fill="{NAVY}" font-size="10.2" font-weight="700">브라우저 대화 비저장 (쿠키 세션)</text>

    <!-- Arrow 1->2 -->
    <line x1="213" y1="147" x2="236" y2="147" stroke="{NAVY}" stroke-width="2"/>
    <polygon points="241,147 233,142 233,152" fill="{NAVY}"/>

    <!-- Layer 2: FastAPI -->
    <rect x="243" y="8" width="225" height="278" rx="10" fill="#ffffff" stroke="{BORDER_STRONG}" stroke-width="1.5"/>
    <rect x="243" y="8" width="225" height="32" rx="8" fill="{NAVY_MID}"/>
    <text x="355" y="29" text-anchor="middle" fill="#fff" font-size="12" font-weight="800">2. FastAPI 수직 모듈 백엔드</text>
    <text x="255" y="62" fill="{TEXT}" font-size="11.2" font-weight="700">• 모듈형 6개 도메인 라우터</text>
    <text x="263" y="79" fill="{MUTED}" font-size="10.2">chat · documents · threads · feedback</text>
    <text x="255" y="104" fill="{TEXT}" font-size="11.2" font-weight="700">• 비동기 Run API (202)</text>
    <text x="263" y="121" fill="{MUTED}" font-size="10.2">Last-Event-ID 스트림 재개·취소</text>
    <text x="255" y="146" fill="{TEXT}" font-size="11.2" font-weight="700">• 서버 DB 대화 저장 (SQLite)</text>
    <text x="263" y="163" fill="{MUTED}" font-size="10.2">HttpOnly 세션 쿠키 · 7일 TTL</text>
    <text x="255" y="188" fill="{TEXT}" font-size="11.2" font-weight="700">• 사후 근거 귀속 판별</text>
    <text x="263" y="205" fill="{MUTED}" font-size="10.2">근거 부족 시 출처 카드 숨김</text>
    <text x="255" y="230" fill="{TEXT}" font-size="11.2" font-weight="700">• 2계층 YAML + 6키 .env</text>
    <text x="263" y="247" fill="{MUTED}" font-size="10.2">Fail-Fast SecretStr · PIN 가드</text>
    <text x="263" y="269" fill="{MUTED}" font-size="10.2">일일예산 300 · IP 20/min 제한</text>

    <!-- Arrow 2->3 -->
    <line x1="470" y1="147" x2="493" y2="147" stroke="{NAVY}" stroke-width="2"/>
    <polygon points="498,147 490,142 490,152" fill="{NAVY}"/>

    <!-- Layer 3: Overlay + H5 RAG -->
    <rect x="500" y="8" width="218" height="278" rx="10" fill="{GREEN_SOFT}" stroke="{GREEN_BORDER}" stroke-width="1.5"/>
    <rect x="500" y="8" width="218" height="32" rx="8" fill="{GREEN}"/>
    <text x="609" y="29" text-anchor="middle" fill="#fff" font-size="12" font-weight="800">3. Overlay + H5 RAG 코어</text>
    <text x="512" y="62" fill="{TEXT}" font-size="11.2" font-weight="700">• Base 905 + Overlay 증분</text>
    <text x="520" y="79" fill="{MUTED}" font-size="10.2">원본 불변 · 단건 임베딩 0.81s</text>
    <text x="512" y="104" fill="{TEXT}" font-size="11.2" font-weight="700">• 가드레일 3종 즉시 처리</text>
    <text x="520" y="121" fill="{MUTED}" font-size="10.2">일상 0.75s · 역질문 0.73s</text>
    <text x="520" y="137" fill="{MUTED}" font-size="10.2">코퍼스 외 거절 5.3s (14B 0회)</text>
    <text x="512" y="164" fill="{TEXT}" font-size="11.2" font-weight="700">• H5 Precision-Span</text>
    <text x="520" y="181" fill="{MUTED}" font-size="10.2">BM25+KURE-v3 RRF · Luna 4도구</text>
    <text x="512" y="208" fill="{TEXT}" font-size="11.2" font-weight="700">• 결정론적 스팬 조립기</text>
    <text x="520" y="225" fill="{MUTED}" font-size="10.2">표·단위·상위행·각주 자동 조립</text>
    <text x="512" y="264" fill="{GREEN}" font-size="10.6" font-weight="700">외부 API 장애 시 로컬 RRF 폴백</text>

    <!-- Arrow 3->4 -->
    <line x1="720" y1="88" x2="743" y2="88" stroke="{NAVY}" stroke-width="2"/>
    <polygon points="748,88 740,83 740,93" fill="{NAVY}"/>
    <!-- Arrow 3->5 -->
    <line x1="720" y1="228" x2="743" y2="228" stroke="{AMBER}" stroke-width="2"/>
    <polygon points="748,228 740,223 740,233" fill="{AMBER}"/>

    <!-- Layer 4: HF vLLM -->
    <rect x="750" y="8" width="384" height="154" rx="10" fill="#ffffff" stroke="{NAVY}" stroke-width="1.5"/>
    <rect x="750" y="8" width="384" height="30" rx="8" fill="{NAVY}"/>
    <text x="942" y="28" text-anchor="middle" fill="#fff" font-size="12" font-weight="800">4. HF Dedicated vLLM Endpoint (NVIDIA L4 · 8,192)</text>
    <text x="764" y="57" fill="{TEXT}" font-size="10.8" font-weight="700">• Multi-LoRA 2-Stage: <tspan fill="{NAVY}" class="mono-svg">qwen3-14b-base → aicampusLLM/team03</tspan></text>
    <text x="764" y="78" fill="{MUTED}" font-size="10.8">• <tspan font-weight="700" fill="{TEXT}">8,192 방어:</tspan> 선제 7,200자 가드 + HTTP 400 자동 클램핑/축약 재시도</text>
    <text x="764" y="99" fill="{MUTED}" font-size="10.8">• <tspan font-weight="700" fill="{TEXT}">Cold-Start 복구:</tspan> 502/503/504 지수 백오프 + <tspan class="mono-svg" fill="{NAVY}">warming_up</tspan> SSE 안내</text>
    <text x="764" y="120" fill="{MUTED}" font-size="10.8">• <tspan font-weight="700" fill="{TEXT}">2-모드 전환:</tspan> <tspan class="mono-svg" fill="{NAVY}">postthink_b512g</tspan> (정밀) ↔ <tspan class="mono-svg" fill="{NAVY}">p0lock</tspan> (빠른 6–8s)</text>
    <text x="764" y="146" fill="{GREEN}" font-size="10.8" font-weight="700">✓ HF 14B 엔드포인트 4대 항목 실연동 사전 검증 완료</text>

    <!-- Layer 5: Langfuse + Ops -->
    <rect x="750" y="174" width="384" height="112" rx="10" fill="{AMBER_SOFT}" stroke="{AMBER_BORDER}" stroke-width="1.5"/>
    <rect x="750" y="174" width="384" height="28" rx="8" fill="{AMBER}"/>
    <text x="942" y="193" text-anchor="middle" fill="#fff" font-size="11.8" font-weight="800">5. LLMOps · 관측 · ARM64 프로덕션 배포</text>
    <text x="764" y="222" fill="{TEXT}" font-size="11">• <tspan font-weight="700">Langfuse 6-Span:</tspan> route → luna_A → retrieve → prune → luna_B → 14B</text>
    <text x="764" y="244" fill="{TEXT}" font-size="11">• <tspan font-weight="700">PII 마스킹 &amp; Fail-Open:</tspan> 전 입출력·피드백 마스킹, UI 딥링크 연결</text>
    <text x="764" y="266" fill="{TEXT}" font-size="11">• <tspan font-weight="700">운영 ARM64 서버:</tspan> Docker(<tspan class="mono-svg">read_only, cap_drop:ALL</tspan>) + Caddy SSE</text>
  </svg>
</div>

<div class="footer-metric-bar">
  <span><strong>품질 · CI 게이트:</strong> <code>make check</code> (Ruff · <code>tsc -b</code> · unittest · <code>check-key</code>) + 경로 필터 병렬 CI</span>
  <span><strong>UX 완성도:</strong> 실시간 자동 스크롤 · 검색/생성 지연 비중 분해 · 빈 표 방어 · 근거 카드 정돈</span>
</div>
""",
        )
    )

    # ── SLIDE 14: DEMO VIDEO & LIVE TRYOUT LINK ──────────────────────────────
    slides.append(
        """
<section class="slide slide-demo">
  <div class="demo-topbar">
    <span class="cover-pill">ACT 4 · 프로덕션 시연 영상 (9개 씬 · 5분 20초)</span>
    <a class="demo-top-link mono" href="https://findart.29232923.xyz">직접 체험 · https://findart.29232923.xyz ↗</a>
  </div>
  <h1 class="demo-title">[DEMO VIDEO] FinDart QA 실배포 시연 — 공시 질의 · 가드레일 · 증분 스튜디오 · Langfuse</h1>
  <p class="demo-sub">실배포 <code>https://findart.29232923.xyz</code> (<code>aicampusLLM/team03 v14</code> + <code>H5 정밀 발췌 RAG</code> · 905건 공시) 1440×900 실녹화</p>

  <div class="demo-grid">
    <div class="demo-card">
      <div class="demo-num mono">01</div>
      <div class="demo-h">빠른 답변 · 원문 검산 · 멀티턴</div>
      <div class="demo-time mono">Scene 01–02 · 6.0s · 7.6s</div>
      <p class="demo-p"><code>빠른 답변(p0lock)</code> HMM 컨테이너 매출(<code>10,147,727백만원</code>) → 우측 <strong>공시 원문 하이라이트 · 표 가로 스크롤</strong> → 회사명 생략 2턴 문맥 상속</p>
      <div class="demo-cue">
        <div class="dc-lbl">영상 핵심 구간</div>
        <div class="dc-txt">"HMM의 당기 컨테이너 부문 매출액은 얼마인가요?"<br/>→ "그럼 벌크 부문과 합계 매출액도 알려주세요."</div>
      </div>
    </div>
    <div class="demo-card">
      <div class="demo-num mono">02</div>
      <div class="demo-h">지능형 질의 가드레일 4종</div>
      <div class="demo-time mono">Scene 03 · 14B 미호출 단락</div>
      <p class="demo-p">① <code>안녕하세요</code> 즉답 ② <code>SK→SK하이닉스</code> 원클릭 재개(<code>66.1조·55.7조</code>) ③ <code>심숭전자→삼성전자</code> 오타 교정 ④ <code>네이버</code> 무환각 기권</p>
      <div class="demo-cue">
        <div class="dc-lbl">관전 포인트</div>
        <div class="dc-txt">불필요한 14B 호출 0회 단락 · 후보 칩 1클릭 자동 재개(발췌 2건) · 오타 교정 인라인 배너</div>
      </div>
    </div>
    <div class="demo-card">
      <div class="demo-num mono">03</div>
      <div class="demo-h">정밀 분석 · F5 복구 · 중단</div>
      <div class="demo-time mono">Scene 04 · 2-Stage · SSE</div>
      <p class="demo-p"><code>정밀 분석(2-Stage)</code> 기아 생산실적 생성 중 <strong>브라우저 새로고침(F5)</strong> → HttpOnly 세션 쿠키 기반 무중단 스트림 재부착 및 즉시 <code>중단</code></p>
      <div class="demo-cue">
        <div class="dc-lbl">관전 포인트</div>
        <div class="dc-txt">브라우저 대화 비저장 · URL <code>?thread=&lt;id&gt;</code> 동기화 및 백그라운드 Run 끊김 없는 복구</div>
      </div>
    </div>
    <div class="demo-card">
      <div class="demo-num mono">04</div>
      <div class="demo-h">PIN 보안 · 진단 · Langfuse</div>
      <div class="demo-time mono">Scene 05 · 온디맨드 진단</div>
      <p class="demo-p">프로덕션 PIN 인증(오답 403 차단 → 통과) → <strong>검색(Luna) vs 생성(TTFT·Decode) 비중</strong>, <code>&lt;think&gt;</code> 원문, <strong>Langfuse 6-Span 딥링크</strong></p>
      <div class="demo-cue">
        <div class="dc-lbl">관전 포인트</div>
        <div class="dc-txt">일반↔점검 모드 보안 분리 · PII 마스킹 6단계 스팬 · <code>qwen3-14b-postthink-v14</code> 실시간 추적</div>
      </div>
    </div>
    <div class="demo-card demo-card-hi">
      <div class="demo-num mono">05</div>
      <div class="demo-h">증분 스튜디오 · 모바일 UI</div>
      <div class="demo-time mono">Scene 06–09 · 0.81s → 4.5s</div>
      <p class="demo-p">재기동 없이 신규 공시 등록(단건 증분 임베딩) → <strong>즉시 채팅 정확 답변</strong> → 삭제 시 Base 905건 원복 · 스레드 정리 · 모바일(<code>420×880</code>)</p>
      <div class="demo-cue">
        <div class="dc-lbl">관전 포인트</div>
        <div class="dc-txt">Base 905건 불변 + SQLite Overlay 증분 아키텍처 — 서버 무중단 신규 공시 즉시 반영</div>
      </div>
    </div>
  </div>

  <div class="demo-footer">
    <div class="demo-actions">
      <a class="demo-cta demo-cta-primary" href="https://github.com/user-attachments/assets/ec8c9a02-53e1-4091-808a-79bb08ab0455">▶ 시연 영상 보기 (5분 20초 · MP4) ↗</a>
      <a class="demo-cta demo-cta-secondary mono" href="https://findart.29232923.xyz">실서비스 직접 체험 · https://findart.29232923.xyz ↗</a>
    </div>
    <span class="mono">14 / 17</span>
  </div>
</section>
"""
    )

    # ── SLIDE 15: HONEST ANALYSIS — BASE WINS & TRANSPARENCY ─────────────────
    slides.append(
        slide_shell(
            stage_code="06",
            page_label="15 / 17",
            bridge=(
                "ACT 5 · 정직한 회고 · 완결",
                "시연 영상에서 확인한 강점뿐 아니라, 파인튜닝이 기본 모델보다 약했던 사례와 한계도 정직하게 해부합니다.",
            ),
            action_title_html=(
                "기본 모델(Base)이 더 나았던 <span>2가지 사례와 원인</span>을 규명하고, "
                "평가 공정성을 투명하게 공개한다"
            ),
            source_note="발표회 필수: Base 우위 사례 분석 · reports/test-results.md · reports/rag-adoption-decision.md",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 1.05fr 0.95fr;">
  <div class="col-stack">
    <div class="card">
      <div class="card-title">Base 우위 사례 ① 장문 다중공시(10,800자)에서 <code>v14 직답</code> &lt; <code>Base</code></div>
      {svg_base_vs_v14_m1_chart()}
      <div class="callout callout-amber" style="margin-top:4px;">
        <strong>원인 규명:</strong> <code>v14</code>는 <code>&lt;/think&gt;</code> 이후 응답 분포에 특화 학습되어,
        10,800자 장문에서 <code>&lt;think&gt;</code> 없이 직답(<code>p0lock</code>)하면 요구 항목 누락(45건)이 증가.
        → <strong><code>b512g</code> 활성화 즉시 125(+18)로 역전</strong>, 실서비스도 <code>H5</code>로 2,475자 압축해 병목 해소.
      </div>
    </div>

    <div class="card">
      <div class="card-title">Base 우위 사례 ② 포괄 서술형 누락(<code>Q12296</code>) &amp; 검색 병목 하 SFT 상쇄</div>
      <div class="qa-mini">
        <div><strong><code>Q12296</code> (CIS 시장 전망 · 동일 RAG 158문항):</strong> Base는 핵심 수치(203→291억 달러, 9.5%)에 <strong>Automotive 수요·당사 비중(98.3→98.9%)</strong>까지 포함(완전 충족)했으나, <code>v14</code>는 간결 답변 습관으로 부차 항목 생략(부분 충족).</div>
        <div style="margin-top:6px;"><strong>저회수 BM25 병목:</strong> 지정 원문에서 +29 앞선 SFT 후보(<code>Exp 2</code>)도 경량 BM25 RAG에서는 <strong>Base 86 vs SFT 86 동률</strong> → <strong>RAG 근거 확보 없는 SFT 단독 개선의 한계</strong>를 정량 확인.</div>
      </div>
    </div>
  </div>

  <div class="col-stack">
    <div class="card card-accent">
      <div class="card-title">파인튜닝이 서비스에 유효한 정량 근거 3가지</div>
      <div class="kv-list">
        <div><span class="kv-k">① 치명 오류 제거</span><span class="kv-v">동일 RAG 158문항에서 <strong>단위·환산 오류 7→0건(-100%)</strong>, <code>sft-test-200</code> 계산 오류 <strong>38→23건(-39%)</strong></span></div>
        <div><span class="kv-k">② 무환각 거절 강화</span><span class="kv-v">검색 실패 구간 핵심 환각 <strong>38.9%→30.6%</strong> 감축 · <code>H5_v6</code> 결합 시 무환각 거절 <strong>80.0%</strong> 달성</span></div>
        <div><span class="kv-k">③ 전 RAG 일관 우위</span><span class="kv-v">경량 BM25(86→95), 하이브리드(118→125), 정밀 발췌(84→125) 모든 환경에서 <code>v14 2-Stage</code> 최고점</span></div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">과학적 정직성 — 평가 투명성 3대 공시</div>
      <div class="disc-list">
        <div class="disc-item">
          <span class="mono disc-n">01</span>
          <div><strong><code>Clean-N</code> 병기:</strong> 원천 헤더 유실로 본문 해결 불가한 4문항(<code>sft-test-200</code>)을 임의 삭제하지 않고 공식 N=200과 <code>Clean-196</code>을 동시 공개</div>
        </div>
        <div class="disc-item">
          <span class="mono disc-n">02</span>
          <div><strong>후보 B 상한 조건 명시:</strong> 52건 정답 회사 주입 적용 사실을 숨기지 않고 순수 1턴 후보 C(51.0%)와 대조해 공정 기각</div>
        </div>
        <div class="disc-item">
          <span class="mono disc-n">03</span>
          <div><strong>평가 이력 투명 공시:</strong> 최종 모델(<code>v14</code>) 확정 후 동일 지문 공정 비교를 위해 <code>test-200</code>을 추가 검증한 이력과 채점 배치 분산을 리포트에 명시</div>
        </div>
      </div>
    </div>
  </div>
</div>
""",
        )
    )

    # ── SLIDE 16: TEAM ENGINEERING WORKFLOW & GOVERNANCE ─────────────────────
    slides.append(
        slide_shell(
            stage_code="06",
            page_label="16 / 17",
            action_title_html=(
                "병렬 가설 검증 · 단일 평가 잣대 · <span>공용 승격 거버넌스</span>로 "
                "14일 만에 프로덕션까지 완주했다"
            ),
            source_note="AGENTS.md · docs/team-rules.md · GitHub PR #1~#48 (머지 45건 · 커밋 298건)",
            body_html="""
<div class="kpi-4grid" style="margin-bottom:14px;">
  <div class="kpi-box kpi-navy">
    <div class="kb-lbl">병렬 탐색 트랙</div>
    <div class="kb-val mono">4 × 2</div>
    <div class="kb-req">SFT 어댑터 4종 + RAG 4종 동시 검증</div>
  </div>
  <div class="kpi-box kpi-navy">
    <div class="kb-lbl">협업 · 코드 리뷰</div>
    <div class="kb-val mono">48 PR</div>
    <div class="kb-req">45건 머지 · 298 커밋 · 7회 정기 회의</div>
  </div>
  <div class="kpi-box kpi-green">
    <div class="kb-lbl">단일 평가 기준</div>
    <div class="kb-val mono">13,315</div>
    <div class="kb-req">공통 채점표 · 데이터 누수 0건 검증</div>
  </div>
  <div class="kpi-box kpi-green">
    <div class="kb-lbl">자동 품질 게이트</div>
    <div class="kb-val mono">make check</div>
    <div class="kb-req">Ruff · tsc -b · unittest · 병렬 CI</div>
  </div>
</div>

<div class="grid-2" style="grid-template-columns: 1.05fr 0.95fr;">
  <div class="card card-accent">
    <div class="card-title">검증된 실험만 프로덕션으로 — 팀 공용 승격 파이프라인</div>
    <div class="disc-list">
      <div class="disc-item">
        <span class="mono disc-n">01</span>
        <div><strong>실험 선행 격리 (<code>experimentals/</code>):</strong> 검증 전 모든 SFT·RAG·프롬프트 가설은 독립 실험 트랙에서만 작성해 공용 코드 오염 원천 차단</div>
      </div>
      <div class="disc-item">
        <span class="mono disc-n">02</span>
        <div><strong>공용 코어 재사용 강제:</strong> 데이터 격리(<code>src/corpus.py</code>)·기준선(<code>src/baseline.py</code>)·채점기(<code>src/evaluation/</code>)를 전 트랙이 직접 import해 동일 잣대 유지</div>
      </div>
      <div class="disc-item">
        <span class="mono disc-n">03</span>
        <div><strong>팀 합의 &amp; 공용 승격:</strong> 7회 정기 회의와 정량 비교표로 채택안을 확정한 항목만 <code>src/</code>·<code>configs/</code>·<code>web/</code>로 승격</div>
      </div>
      <div class="disc-item">
        <span class="mono disc-n">04</span>
        <div><strong>자동 불변식 가드레일:</strong> 역임포트 차단, 6키 비밀 분리, 문서 위생 감사를 <code>make check</code> 및 GitHub Actions CI로 상시 검증</div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">팀 공동 공용 자산 및 최종 산출물 현황</div>
    <table class="tbl compact">
      <thead><tr><th style="width:26%;">영역</th><th>팀 공동 승격 자산 및 산출물</th></tr></thead>
      <tbody>
        <tr><td><strong>데이터 · 평가</strong></td><td><code>src/corpus.py</code> · <code>src/evaluation/</code>(6-앵커 <code>pure_llm</code>) · 13,315문항 채점표 · 5대 평가 세트</td></tr>
        <tr><td><strong>SFT · 선호쌍</strong></td><td><strong><code>aicampusLLM/team03</code> (<code>v14</code>)</strong> · 후보 어댑터 4종 · <code>src/postthink.py</code> · 기준선 Lock · Train 선호쌍 11쌍+</td></tr>
        <tr><td><strong>RAG 코어</strong></td><td><code>src/rag/&#123;parsing,bm25&#125;.py</code>(한국어 BM25·표 보존) + <code>src/rag/crag/</code>(H5 시맨틱 Tool-RAG)</td></tr>
        <tr><td><strong>서비스 · 운영</strong></td><td><code>src/service/</code>(FastAPI 6도메인·Resumable SSE·Overlay) · <code>web/</code>(React 19 Studio) · <code>deployment/</code>(ARM64)</td></tr>
      </tbody>
    </table>
  </div>
</div>

<div class="footer-metric-bar">
  <span><strong>3팀 삼강오륜 (최재선 · 김경민 · 권오륜 · 김찬영)</strong> — 데이터 포렌식 · SFT · RAG · 풀스택 전 과정을 병렬 실험 · 상호 리뷰 · 공동 합의로 완주</span>
</div>
""",
        )
    )

    # ── SLIDE 17: KEY TAKEAWAYS & ROADMAP ────────────────────────────────────
    slides.append(
        slide_shell(
            stage_code="06",
            page_label="17 / 17",
            action_title_html=(
                "<span>'지식은 RAG로 정밀하게, 습관은 Post-Think SFT로 안전하게'</span> — "
                "핵심 교훈과 다음 단계"
            ),
            source_note="FinDart QA · https://github.com/kant-finetuning-team3/findart-qa · https://findart.29232923.xyz",
            body_html="""
<div class="grid-2" style="grid-template-columns: 1fr 1fr;">
  <div class="card">
    <div class="card-title">14일간의 3대 핵심 엔지니어링 교훈</div>
    <div class="takeaway-list">
      <div class="tk-item">
        <div class="tk-num mono">01</div>
        <div>
          <div class="tk-h">데이터 포렌식과 평가 보정이 모델 튜닝보다 먼저다</div>
          <p class="tk-p">70개 중복 지문과 업로드 43분 뒤 헤더 유실을 잡아내지 않았다면 모든 SFT·RAG 점수가 착시였을 것. 6-앵커 보정(95.8%)과 Dual-Judge 검증이 신뢰 가능한 의사결정의 토대였다.</p>
        </div>
      </div>
      <div class="tk-item">
        <div class="tk-num mono">02</div>
        <div>
          <div class="tk-h">SFT는 추론을 덮어쓰지 말고, 추론과 형식을 분리하라</div>
          <p class="tk-p">단순 SFT는 계산 추론을 망가뜨리거나 기정답을 회귀시켰다. Base <code>&lt;think&gt;</code>를 <code>-100</code> 마스킹으로 지키고 2단계로 분리한 <code>Post-Think</code>가 <strong>+22.5%p · 기정답 95.7% 유지</strong>를 달성했다.</p>
        </div>
      </div>
      <div class="tk-item">
        <div class="tk-num mono">03</div>
        <div>
          <div class="tk-h">오프라인·Dev 지표보다 실배포 제약과 Hold-out 검증이 진실이다</div>
          <p class="tk-p">고정 청킹(혼입), 질의 재작성, 사고 예산 확장(896), 2턴 오라클 상한(후보 B)을 정량 검증으로 걸러내고, 실배포 8,192토큰 무실패 <code>H5_v6</code>를 채택한 것이 서비스 완성도를 결정했다.</p>
        </div>
      </div>
    </div>
  </div>

  <div class="col-stack">
    <div class="card card-accent">
      <div class="card-title">현재 한계와 다음 단계 로드맵 (Next Steps)</div>
      <div class="roadmap-list">
        <div class="rm-item">
          <span class="tag tag-navy">Step 1 · 지연 최적화</span>
          <div><strong>질문 복잡도 기반 자동 라우팅:</strong> 단순 수치 조회는 빠른 직답(<code>p0lock</code>, 6–8초), 산술·비교만 2단계 추론(<code>b512g</code>)으로 자동 분기 + vLLM Prefix Caching 적용</div>
        </div>
        <div class="rm-item">
          <span class="tag tag-navy">Step 2 · 완전 온프레미스</span>
          <div><strong>시맨틱 오케스트레이터 경량 증류:</strong> 현재 <code>gpt-6-luna</code>에 의존하는 H5 도구 선택을 Qwen3-4B/8B로 증류해 외부 API 비용·의존성 제거</div>
        </div>
        <div class="rm-item">
          <span class="tag tag-navy">Step 3 · 실시간 태깅</span>
          <div><strong>업로드 PDF 비동기 LLM 시맨틱 태깅:</strong> Document Studio 신규 공시(현재 규칙 기반 자동 태깅)에도 백그라운드 표·단위 시맨틱 인덱스 자동 고도화</div>
        </div>
      </div>
    </div>

    <div class="card closing-box">
      <div class="cb-title">감사합니다 · Q&amp;A</div>
      <div class="cb-links mono">
        <div><strong>Live Service (체험):</strong> <a href="https://findart.29232923.xyz">https://findart.29232923.xyz</a></div>
        <div><strong>Demo Video (5m 20s):</strong> <a href="https://github.com/user-attachments/assets/ec8c9a02-53e1-4091-808a-79bb08ab0455">시연 영상 MP4 보기 ↗</a></div>
        <div><strong>GitHub Repo:</strong> <a href="https://github.com/kant-finetuning-team3/findart-qa">github.com/kant-finetuning-team3/findart-qa</a></div>
        <div><strong>HF Adapter:</strong> <a href="https://huggingface.co/aicampusLLM/team03/commit/622d4cd86939d3f242722c28030d84564f2be809">aicampusLLM/team03 @ 622d4cd8</a></div>
      </div>
    </div>
  </div>
</div>
""",
        )
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # APPENDIX A1 ~ A5 (Q&A 방어용 부록)
    # ═══════════════════════════════════════════════════════════════════════════

    # ── APPENDIX A1: MODEL RESTORATION & REPRODUCIBILITY ─────────────────────
    slides.append(
        slide_shell(
            stage_code=None,
            appendix_tag="A1",
            page_label="Appendix A1 / A5",
            action_title_html=(
                "[부록 A1] 제출 모델 <span>40자리 SHA 커밋 · Colab L4 복원 · 단일 명령 재현</span> 증빙"
            ),
            source_note="README.md · configs/sft-postthink/v14.json · Makefile",
            body_html="""
<div class="grid-2" style="grid-template-columns: 1.15fr 0.85fr;">
  <div class="card">
    <div class="card-title">발제 6번 · 제출 모델 복원 공식 기록</div>
    <table class="tbl compact">
      <tbody>
        <tr><th style="width:26%;">최종 모델</th><td><strong><code>v14_a1_postthink_dual</code></strong> · Post-Think QLoRA (<code>r=16, α=32, dropout=0</code>)</td></tr>
        <tr><th>비공개 HF 커밋</th><td class="mono" style="font-size:11px;">aicampusLLM/team03 @ <strong>622d4cd86939d3f242722c28030d84564f2be809</strong></td></tr>
        <tr><th>어댑터 SHA-256</th><td class="mono" style="font-size:10.5px;">387b5d31ae0b4609ad0b0213eebdbb347bee812488353b811a98464b62d1b246</td></tr>
        <tr><th>고정 베이스 모델</th><td class="mono" style="font-size:10.8px;">unsloth/Qwen3-14B-unsloth-bnb-4bit @ 46105e245750aad3be7fd1d81c21cb03a0e438ed</td></tr>
        <tr><th>포함 토크나이저</th><td><code>tokenizer.json</code> · <code>tokenizer_config.json</code> · <code>chat_template.jinja</code> 동일 커밋 수록</td></tr>
        <tr><th>새 Colab L4 복원</th><td>NVIDIA L4에서 고정 베이스 로드 → SHA-256 대조 후 PEFT 복원 (<code>b512g greedy</code>, Stage 1 ≤512 · Stage 2 ≤768, 총 8,192)</td></tr>
        <tr class="row-win"><th>복원 모델 실답변</th><td><strong>Q.</strong> SK하이닉스 '주요계약 및 연구개발활동' 내 연구개발 실적 소제목?<br/><strong>A.</strong> <code>"다. 연구개발 실적"</code> (Colab L4 Dev 실측)</td></tr>
      </tbody>
    </table>
  </div>

  <div class="col-stack">
    <div class="card card-accent">
      <div class="card-title">저장소 원클릭 재실행 명령 (<code>Makefile</code> + <code>uv</code>)</div>
      <pre class="code-box mono"># 1) Python 3.12 단일 .venv + 웹 의존성
make setup

# 2) FinDartBench 다운로드 · 무누수 분할
uv run python scripts/prepare_findart.py

# 3) 로컬 풀스택 (FastAPI :8001 + Vite :5173)
make dev        # 오프라인 모의: make dev-mock

# 4) HF vLLM 14B 4대 실연동 사전 검증
make verify-hf

# 5) 린트·타입·빌드·회귀·서비스·채점표 전수 검증
make check</pre>
    </div>
    <div class="card">
      <div class="card-title">발제 10대 요구사항 자체 점검</div>
      <p class="small-note">
        1. 문제·Base(✓) · 2. 문서단위 무누수(✓) · 3. SFT 로그(✓) · 4. 선호쌍 11쌍+(✓) · 5. Oracle 118/200(✓) ·
        6. HF 40자리 SHA·Colab 복원(✓) · 7. FastAPI+Langfuse(✓) · 8. RAG 4후보 비교(✓) · 9. 200문항 전수·실패 0(✓) · 10. 발표·재현(✓)
      </p>
    </div>
  </div>
</div>
""",
        )
    )

    # ── APPENDIX A2: PREFERENCE PAIRS (11+ PAIRS) ────────────────────────────
    slides.append(
        slide_shell(
            stage_code=None,
            appendix_tag="A2",
            page_label="Appendix A2 / A5",
            action_title_html=(
                "[부록 A2] 발제 필수 <span>SFT 선호쌍 11쌍+</span>(Train 전용) 확보 및 "
                "DPO 미실행 사유"
            ),
            source_note="README.md · 팀 학습 전용 선호쌍 아카이브 (Train 전용 · Test 0건 검증)",
            body_html="""
<div class="card" style="padding:14px 18px;">
  <div class="card-title"><code>v14</code> 학습 ID 전용 대표 선호쌍 3쌍 (오류 유형별 대조 예시)</div>
  <table class="tbl compact">
    <thead>
      <tr><th style="width:14%;">문항 · 공시</th><th style="width:13%;">오류 유형</th><th style="width:27%;">Chosen (원문 근거 정확)</th><th style="width:23%;">Rejected (핵심 오류 재현)</th><th style="width:23%;">선호 이유</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong><code>Q2057</code></strong><br/><span class="tbl-sub">LG전자 사업보고서</span></td>
        <td><span class="tag tag-amber">계산·방향</span></td>
        <td>제22기 17,290 → 제23기 16,705천 대: <strong>-585천 대, -3.38%</strong> (<code>-585/17,290</code>)</td>
        <td>-585천 대 감소, 증감률 <strong>-3.50%</strong></td>
        <td>증감률 분모는 비교 기준인 전기(17,290)가 정확 (오답은 당기 분모 오용)</td>
      </tr>
      <tr>
        <td><strong><code>Q670</code></strong><br/><span class="tbl-sub">LG전자 지배구조</span></td>
        <td><span class="tag tag-red">항목 누락</span></td>
        <td>준수율 <strong>86.7%</strong>(13/15) + 변경 지표 <strong>'현금 배당관련 예측가능성 제공'</strong>(X→O)</td>
        <td>준수율 86.7%(13/15)만 제시</td>
        <td>질문이 요구한 변경 지표명과 X→O 전환 사실을 누락</td>
      </tr>
      <tr>
        <td><strong><code>Q1891</code></strong><br/><span class="tbl-sub">LG전자 상품·용역</span></td>
        <td><span class="tag tag-navy">단위·기준</span></td>
        <td>매출액 <strong>30,762,552백만 원</strong> · 2024년말 <strong>별도</strong> 재무제표 기준</td>
        <td>30,762,552<strong>원</strong> · <strong>연결</strong> 기준</td>
        <td>문서 상단 <code>백만 원</code> 단위 오기 및 <code>별도/연결</code> 기준 혼동</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="grid-2" style="grid-template-columns: 1.05fr 0.95fr; margin-top:12px;">
  <div class="card">
    <div class="card-title">팀 전체 선호쌍 자산 현황 (전량 Train 전용 · Test 문서 0건 검증)</div>
    <div class="kv-list">
      <div><span class="kv-k">세트 A (3쌍)</span><span class="kv-v"><code>v14</code> 학습 ID 출처 <code>Q2057·Q670·Q1891</code> (계산·누락·단위)</span></div>
      <div><span class="kv-k">세트 B (3쌍)</span><span class="kv-v"><code>v14</code> 학습 ID 출처 <code>Q2347·Q5867·Q12335</code> (제출 README 공식 등재)</span></div>
      <div><span class="kv-k">세트 C (5쌍)</span><span class="kv-v">5대 오류 전 유형 커버 (<code>Q10609·Q7994·Q14346·Q6869·Q8835</code>)</span></div>
      <div><span class="kv-k">세트 D (JSONL)</span><span class="kv-v">최소 수정(Minimal-Edit) 대비 선호쌍 추가 축적</span></div>
    </div>
  </div>
  <div class="card card-accent">
    <div class="card-title">왜 DPO를 실행하지 않고 Post-Think QLoRA를 채택했나?</div>
    <p class="body-p">
      • 12/03 팀 회의(#5) 합의 및 사전 DPO 탐색 결과, 공시 QA의 병목은 스타일 선호가 아닌
      <strong>① 4대 형식 오류 교정</strong>과 <strong>② Base 산술 추론 보존</strong>의 충돌이었음.<br/>
      • DPO 추가 학습 없이 2-Stage Post-Think만으로 <code>sft-test-200</code> <strong>+45문항(+22.5%p)</strong>·기정답 유지율 <strong>95.7%</strong>에 도달해, 선호쌍은 후속 정렬 자산으로 검증·보관함.
    </p>
  </div>
</div>
""",
        )
    )

    # ── APPENDIX A3: REJECTED A/B ARCHIVE ────────────────────────────────────
    slides.append(
        slide_shell(
            stage_code=None,
            appendix_tag="A3",
            page_label="Appendix A3 / A5",
            action_title_html=(
                "[부록 A3] <span>'오프라인·Dev 지표 ≠ 실답변 성능'</span> — "
                "데이터로 가차 없이 기각한 7대 A/B 실험 아카이브"
            ),
            source_note="팀 실험 아카이브 및 사전 등록 A/B 검증 로그",
            body_html="""
<div class="card" style="padding:14px 18px;">
  <div class="card-title">사전 등록 기준 및 Hold-out 검증으로 기각한 주요 시도 일람</div>
  <table class="tbl compact">
    <thead>
      <tr><th style="width:21%;">기각된 실험 / 아이디어</th><th style="width:23%;">오프라인 · Dev 기대 지표</th><th style="width:30%;">실답변 · Hold-out 검증 결과</th><th style="width:26%;">기각 결정 및 얻은 교훈</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>소형 Dense(<code>e5-small</code>) · 단독 리랭커</strong></td>
        <td>의미 검색으로 어휘 불일치 보완 기대</td>
        <td><code>e5-small</code> R@1 30.0% · <code>bge-reranker</code> 46.2% &lt; BM25 51.7% (회사명 누락 시 -7.8%p)</td>
        <td>타사 유사 재무표 구별 실패 → 회사명 정규화 BM25 + <code>KURE-v3</code> RRF 채택</td>
      </tr>
      <tr>
        <td><strong>고정 길이 청크 색인 (800자)</strong></td>
        <td>오프라인 수치 포함률 <strong>49.9→60.3% (+10.4%p)</strong></td>
        <td>14B 실답변 <code>28 → 27/40</code> (평균 2.29개 문서 혼입으로 계산·해석 오류↑)</td>
        <td><strong>오프라인 지표 ≠ 실답변</strong> 증명 → 표 보존 연속 발췌(<code>H5</code>) 채택</td>
      </tr>
      <tr>
        <td><strong>LLM 질의 재작성 확장</strong></td>
        <td>검증 6,051문항 R@1 <strong>+2.94%p</strong> 상승</td>
        <td>14B 120문항 실답변 <code>59 → 58/120 (-1)</code> (사전 채택 기준 +4 미달)</td>
        <td>사전 등록 규칙 준수로 기각, 원질의 검색 유지</td>
      </tr>
      <tr>
        <td><strong>디코딩 온도(<code>T=0.3</code>) 튜닝</strong></td>
        <td>10라운드 200쌍 탐색, Dev 40 <code>21→23</code> 개선</td>
        <td>공통 <code>test-200</code>에서 <code>init(0.7) 128 → tuned(0.3) 126</code> 미재현</td>
        <td>디코딩 미세 튜닝의 Dev 과적합 규명 → <code>greedy(T=0)</code> 고정</td>
      </tr>
      <tr>
        <td><strong>저랭크 LoRA(<code>r=8</code>) · 과압축 정제</strong></td>
        <td>환각 최저(10건), 답변 길이 Base 수준 복원</td>
        <td><code>r=8</code> 시 계산 오류 +7 급증 · 과압축 시 요구 항목 누락 <code>34→43</code> 증가</td>
        <td><code>r=16, α=32</code> + <strong>비압축 메타정제</strong>(<code>v14</code>)로 전환</td>
      </tr>
      <tr>
        <td><strong>사고 예산 확장(<code>b896</code>) + 체크리스트</strong></td>
        <td>Dev 120 <code>68 → 74/120 (+6)</code> 상승</td>
        <td><code>test-200</code> <strong>124 vs 125 완전 동률(12:12, p=1.0)</strong>, 지연만 1.73× (P50 147.6s)</td>
        <td>Dev 과적합 + 지연 2배 → 순수 <code>b512g</code> 확정</td>
      </tr>
      <tr>
        <td><strong>검색 저유사도 컷오프 임계치</strong></td>
        <td>코퍼스 외 질문 환각 원천 차단 기대</td>
        <td>Dev 120 정상 문항 회수율 하락 확인</td>
        <td>컷오프 제거, <strong>상단 분리 단위줄 상속 + 거절 게이트</strong>만 선별 승격</td>
      </tr>
    </tbody>
  </table>
</div>
""",
        )
    )

    # ── APPENDIX A4: DUAL-JUDGE & V14 TRAINING LOG ───────────────────────────
    slides.append(
        slide_shell(
            stage_code=None,
            appendix_tag="A4",
            page_label="Appendix A4 / A5",
            action_title_html=(
                "[부록 A4] <code>v14</code> RunPod A100 학습 로그 및 "
                "<span>Dual-Judge(N=794) 불일치 해부</span>"
            ),
            source_note="reports/test-results.md · configs/sft-postthink/v14.json",
            body_html=f"""
<div class="grid-2" style="grid-template-columns: 1fr 1fr;">
  <div class="card">
    <div class="card-title"><code>v14_a1_postthink_dual</code> 학습 CE Loss 추이 (RunPod 1× A100 80GB)</div>
    {svg_v14_loss_curve()}
    <table class="tbl compact" style="margin-top:8px;">
      <tbody>
        <tr><th>LoRA · 양자화</th><td>4-bit NF4 (<code>bfloat16</code>) · <code>r=16, α=32, dropout=0</code> · 7개 Linear 전수</td></tr>
        <tr><th>학습 데이터 · 비용</th><td>무누수 <strong>529건</strong> (Oracle 419 + RAG 110) · <code>max_seq=9,216</code> · RunPod 총 ~$6</td></tr>
        <tr><th>Loss · 수렴</th><td><code>sample_mean</code> · <code>think_mask=-100</code> · CE Loss <strong>0.9293 → 0.3084</strong> (134 step)</td></tr>
      </tbody>
    </table>
  </div>

  <div class="card">
    <div class="card-title">Dual-Judge 교차검증 해부 (<code>gpt-6-luna low</code> vs <code>gemini-4-neon high</code>, N=794)</div>
    <table class="tbl compact">
      <thead><tr><th>실행 (<code>test-200</code>)</th><th class="num">1차 Luna</th><th class="num">2차 Neon (공식)</th><th class="num">차이</th></tr></thead>
      <tbody>
        <tr><td>기존 BM25 Top-3 (직답)</td><td class="num mono">79</td><td class="num mono"><strong>84</strong> (42.0%)</td><td class="num mono">+5</td></tr>
        <tr><td><code>H5_v6</code> (직답 <code>p0lock</code>)</td><td class="num mono">100</td><td class="num mono"><strong>114</strong> (57.0%)</td><td class="num mono">+14</td></tr>
        <tr class="row-win"><td><strong><code>H5_v6</code> (2-Stage <code>b512g</code>)</strong></td><td class="num mono">117</td><td class="num mono"><strong>125</strong> (62.5%)</td><td class="num mono">+8</td></tr>
        <tr><td><code>H5_v6</code> (예산 896+체크리스트)</td><td class="num mono">119</td><td class="num mono"><strong>124</strong> (62.0%)</td><td class="num mono">+5</td></tr>
      </tbody>
    </table>
    <div class="callout callout-navy" style="margin-top:10px;">
      <strong>불일치 129건의 2대 원인 (모두 일관된 순위 유지):</strong><br/>
      1. <strong>동치 표현 과엄격 (45건):</strong> <code>Luna</code>가 정당한 환산·표현 동치를 <code>부분 충족</code>으로 과감점.<br/>
      2. <strong>원문-채점표 충돌 (25건):</strong> 원문 수치와 정답표가 엇갈린 문항에서 <code>Luna</code>는 <code>미흡</code>, <code>Neon</code>은 <code>판정 보류(null)</code>로 정교하게 분리.
    </div>
  </div>
</div>
""",
        )
    )

    # ── APPENDIX A5: SECURITY, CI/CD & LIVE DEMO BACKUP ──────────────────────
    slides.append(
        slide_shell(
            stage_code=None,
            appendix_tag="A5",
            page_label="Appendix A5 / A5",
            action_title_html=(
                "[부록 A5] 프로덕션 <span>보안 · 2계층 설정 · CI/CD</span> 스펙 및 "
                "시연 영상 실측 검증 요약"
            ),
            source_note="configs/service/ · deployment/ · .github/workflows/ci.yml",
            body_html="""
<div class="grid-2" style="grid-template-columns: 1fr 1fr;">
  <div class="col-stack">
    <div class="card">
      <div class="card-title">2계층 설정(YAML) vs 비밀 전용 6키(.env) Fail-Fast 계약</div>
      <div class="kv-list">
        <div><span class="kv-k">비민감 YAML</span><span class="kv-v"><code>configs/service/{base,local,production,test}.yaml</code> (<code>extra="forbid"</code>, <code>frozen=True</code>)</span></div>
        <div><span class="kv-k">비밀 6키 .env</span><span class="kv-v"><code>FINDART_ENV</code> + <code>HF_CALL_TOKEN</code>, <code>OPENAI_API_KEY</code>, <code>LANGFUSE_{PUBLIC,SECRET}_KEY</code>, <code>DEBUG_PIN</code> (<code>SecretStr</code>)</span></div>
        <div><span class="kv-k">컨테이너 하드닝</span><span class="kv-v"><code>uv.lock</code> 2-stage ARM64 · non-root <code>findart(10001)</code> · <code>read_only: true</code> · <code>cap_drop: [ALL]</code> · <code>mem_limit: 7g</code></span></div>
        <div><span class="kv-k">세션 · 프록시</span><span class="kv-v">HttpOnly/Secure 세션 쿠키(SHA-256 해시, 타세션 접근 차단) · Caddy <code>flush_interval -1</code></span></div>
      </div>
    </div>
    <div class="card">
      <div class="card-title">GitHub Actions 경로 필터 병렬 CI (<code>.github/workflows/ci.yml</code>)</div>
      <div class="kv-list">
        <div><span class="kv-k">web-verify</span><span class="kv-v">Node 22 · <code>tsc -b</code>(app/test 분리) · unit test · Vite build</span></div>
        <div><span class="kv-k">python-verify</span><span class="kv-v"><code>uv sync --locked</code> · Ruff lint/format · <code>tests/</code> + <code>tests_service/</code></span></div>
        <div><span class="kv-k">deploy-verify</span><span class="kv-v">배포 스크립트 <code>--dry-run</code> · 컨테이너 보안 불변식 자동 검증</span></div>
      </div>
    </div>
  </div>

  <div class="card card-accent">
    <div class="card-title">프로덕션 시연 실측 검증 요약 (2026-12-10 · <code>findart.29232923.xyz</code>)</div>
    <table class="tbl compact">
      <thead><tr><th>시연 시나리오</th><th class="num">실측 시간</th><th>검증된 출력 및 UI 동작</th></tr></thead>
      <tbody>
        <tr><td><strong>HMM 컨테이너 매출 (<code>p0lock</code>)</strong></td><td class="num mono"><strong>6.0s</strong></td><td><code>10,147,727백만원</code> · <code>HMM 사업보고서 1~36행</code> 하이라이트</td></tr>
        <tr><td><strong>2턴 벌크·합계 (회사 생략)</strong></td><td class="num mono"><strong>7.57s</strong></td><td><code>1,337,434백만원</code> / <code>11,700,224백만원</code> · HMM 문맥 상속</td></tr>
        <tr><td><strong>가드레일 ① 일상 발화</strong></td><td class="num mono"><strong>0.75s</strong></td><td><code>안내</code> 배지 · 14B 미호출 즉시 응답</td></tr>
        <tr><td><strong>가드레일 ② 약칭 원클릭 재개</strong></td><td class="num mono"><strong>7.7s</strong></td><td><code>SK→SK하이닉스</code> 연결 <code>66,192,960백만원</code> · 발췌 2건</td></tr>
        <tr><td><strong>가드레일 ③·④ 오타·미보유</strong></td><td class="num mono"><strong>자동</strong></td><td><code>심숭전자→삼성전자</code> 배너 보정 · <code>네이버</code> 무환각 기권</td></tr>
        <tr><td><strong>Document Studio 증분 등록</strong></td><td class="num mono"><strong>0.81s</strong></td><td>단건 임베딩 반영 → 즉시 채팅 정확 답변 <strong>4.50s</strong></td></tr>
        <tr><td><strong>F5 새로고침 스트림 복구</strong></td><td class="num mono"><strong>자동</strong></td><td><code>GET /api/v1/chat/runs/{id}/stream?after=0</code> 무중단 재부착</td></tr>
      </tbody>
    </table>
    <p class="small-note" style="margin-top:10px;">
      ※ 1인 채팅 기준 <code>p0lock</code> 6–8초, <code>b512g</code> 20–45초(HF 14B 비중 85–90%). 배포 URL에서 누구나 직접 체험 가능.
    </p>
  </div>
</div>
""",
        )
    )

    return slides


CSS = f"""
@page {{
  size: 1280px 720px;
  margin: 0;
}}
* {{
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}}
html, body {{
  width: 1280px;
  background: #dde3ea;
  font-family: 'Pretendard', 'Noto Sans CJK KR', system-ui, -apple-system, sans-serif;
  color: {TEXT};
  -webkit-font-smoothing: antialiased;
  print-color-adjust: exact;
  -webkit-print-color-adjust: exact;
}}
.mono, code, .mono-svg {{
  font-family: 'Ubuntu Mono', 'DejaVu Sans Mono', ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}}
code {{
  background: {NAVY_SOFT};
  color: {NAVY_DARK};
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 0.9em;
  font-weight: 600;
}}

/* 표준 16:9 슬라이드 */
.slide {{
  width: 1280px;
  height: 720px;
  background: {CANVAS};
  padding: 22px 42px 20px 42px;
  display: flex;
  flex-direction: column;
  position: relative;
  overflow: hidden;
  page-break-after: always;
  break-after: page;
}}
.slide:last-child {{
  page-break-after: auto;
  break-after: auto;
}}

/* 상단 진행 리본 & 배지 */
.slide-topbar {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  height: 28px;
  margin-bottom: 10px;
  flex-shrink: 0;
}}
.stage-ribbon {{
  display: flex;
  align-items: center;
  gap: 5px;
}}
.st-pill {{
  font-size: 11px;
  font-weight: 600;
  color: {LIGHT};
  padding: 3px 8px;
  border-radius: 9999px;
  background: transparent;
}}
.st-pill.active {{
  background: {NAVY};
  color: #ffffff;
  font-weight: 700;
}}
.st-sep {{
  color: #cbd5e1;
  font-size: 12px;
}}
.header-badges {{
  display: flex;
  align-items: center;
  gap: 6px;
}}
.badge {{
  font-size: 11px;
  font-weight: 700;
  padding: 3px 9px;
  border-radius: 9999px;
  border: 1px solid transparent;
}}
.badge-member {{
  background: #ffffff;
  color: {NAVY};
  border-color: #cbd5e1;
}}
.badge-star {{
  background: {AMBER_SOFT};
  color: {AMBER};
  border-color: {AMBER_BORDER};
}}

/* Action Title (Assertion-Evidence 결론 헤더) */
.action-title {{
  font-size: 22.5px;
  font-weight: 800;
  line-height: 1.3;
  letter-spacing: -0.025em;
  color: {TEXT};
  padding-bottom: 10px;
  margin-bottom: 14px;
  border-bottom: 2px solid {NAVY};
  flex-shrink: 0;
}}
.action-title span {{
  color: {NAVY};
}}
.action-title code {{
  font-size: 0.88em;
  vertical-align: baseline;
}}

/* 막(Act) 전환 서사 브리지 */
.story-bridge {{
  display: flex;
  align-items: center;
  gap: 10px;
  background: {NAVY_SOFT};
  border: 1px solid #c5dce6;
  border-left: 3.5px solid {NAVY};
  border-radius: 7px;
  padding: 5px 11px;
  margin-top: -6px;
  margin-bottom: 10px;
  flex-shrink: 0;
}}
.sb-tag {{
  background: {NAVY};
  color: #ffffff;
  font-size: 10px;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 4px;
  white-space: nowrap;
  letter-spacing: 0.02em;
}}
.sb-text {{
  font-size: 11.4px;
  color: {NAVY_DARK};
  font-weight: 600;
  line-height: 1.3;
}}

/* 본문 컨테이너 */
.slide-body {{
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: center;
  min-height: 0;
}}

/* 하단 푸터 */
.slide-footer {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  height: 22px;
  margin-top: 10px;
  padding-top: 6px;
  border-top: 1px solid {BORDER};
  font-size: 10.5px;
  color: {LIGHT};
  flex-shrink: 0;
}}
.footer-left strong {{
  color: {NAVY};
}}
.footer-right {{
  font-weight: 700;
  color: {NAVY};
}}

/* 레이아웃 그리드 & 카드 */
.grid-2 {{
  display: grid;
  gap: 14px;
  align-items: stretch;
}}
.col-stack {{
  display: flex;
  flex-direction: column;
  gap: 12px;
}}
.card {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 10px;
  padding: 14px 16px;
}}
.card-accent {{
  border-top: 3px solid {NAVY};
}}
.card-title {{
  font-size: 13.5px;
  font-weight: 800;
  color: {NAVY};
  margin-bottom: 10px;
  letter-spacing: -0.015em;
}}
.body-p {{
  font-size: 12.2px;
  line-height: 1.58;
  color: {MUTED};
}}
.body-p strong {{
  color: {TEXT};
}}
.small-note {{
  font-size: 11.2px;
  line-height: 1.48;
  color: {MUTED};
}}

/* 콜아웃 */
.callout {{
  padding: 9px 12px;
  border-radius: 8px;
  font-size: 11.5px;
  line-height: 1.5;
  border: 1px solid transparent;
}}
.callout-navy {{
  background: {NAVY_SOFT};
  border-color: #c2dae5;
  color: {TEXT};
}}
.callout-amber {{
  background: {AMBER_SOFT};
  border-color: {AMBER_BORDER};
  color: {TEXT};
}}
.callout-green {{
  background: {GREEN_SOFT};
  border-color: {GREEN_BORDER};
  color: {TEXT};
}}

/* 표 스타일 */
.tbl {{
  width: 100%;
  border-collapse: collapse;
  font-size: 11.8px;
}}
.tbl.compact {{
  font-size: 11.2px;
}}
.tbl th {{
  background: {SLATE_SOFT};
  color: {NAVY};
  font-weight: 700;
  text-align: left;
  padding: 7px 9px;
  border-bottom: 1.5px solid {BORDER_STRONG};
  line-height: 1.3;
}}
.tbl td {{
  padding: 6.5px 9px;
  border-bottom: 1px solid {BORDER};
  color: {TEXT};
  vertical-align: middle;
  line-height: 1.38;
}}
.tbl.compact th {{
  padding: 5.5px 8px;
}}
.tbl.compact td {{
  padding: 5px 8px;
}}
.tbl th.num, .tbl td.num {{
  text-align: right;
  font-variant-numeric: tabular-nums;
}}
.tbl tr:last-child td {{
  border-bottom: none;
}}
.row-tint td {{
  background: #f8fbfd;
}}
.row-win td {{
  background: {GREEN_SOFT};
}}
.tbl-sub {{
  font-size: 10px;
  color: {LIGHT};
  font-weight: 500;
}}
.tbl-sub-g {{
  font-size: 10px;
  color: {GREEN};
  font-weight: 700;
}}
.tbl-sub-r {{
  font-size: 10px;
  color: {RED};
  font-weight: 700;
}}

/* 태그 & 필 */
.tag {{
  display: inline-block;
  padding: 2px 7px;
  border-radius: 5px;
  font-size: 10.5px;
  font-weight: 700;
  white-space: nowrap;
}}
.tag-green {{ background: {GREEN_SOFT}; color: {GREEN}; border: 1px solid {GREEN_BORDER}; }}
.tag-red {{ background: {RED_SOFT}; color: {RED}; border: 1px solid {RED_BORDER}; }}
.tag-amber {{ background: {AMBER_SOFT}; color: {AMBER}; border: 1px solid {AMBER_BORDER}; }}
.tag-navy {{ background: {NAVY_SOFT}; color: {NAVY}; border: 1px solid #b8d4e0; }}
.tag-gray {{ background: {SLATE_SOFT}; color: {MUTED}; border: 1px solid {BORDER_STRONG}; }}

/* 키-밸류 목록 */
.kv-list {{
  display: flex;
  flex-direction: column;
  gap: 7px;
  font-size: 11.6px;
  line-height: 1.45;
}}
.kv-list > div {{
  display: grid;
  grid-template-columns: 126px 1fr;
  gap: 8px;
  align-items: start;
}}
.kv-k {{
  font-weight: 700;
  color: {NAVY};
}}
.kv-v {{
  color: {TEXT};
}}

/* Cover Slide (Slide 01) */
.slide-cover {{
  background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY} 100%);
  color: #ffffff;
  padding: 36px 54px 32px 54px;
  justify-content: space-between;
}}
.cover-top {{
  display: flex;
  justify-content: space-between;
  align-items: center;
}}
.cover-pill {{
  background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.28);
  color: #e9f2f6;
  padding: 5px 14px;
  border-radius: 9999px;
  font-size: 12.5px;
  font-weight: 700;
}}
.cover-date {{
  color: #b8d4e0;
  font-size: 13px;
  font-weight: 700;
}}
.cover-main {{
  margin: auto 0;
}}
.cover-kicker {{
  font-size: 14px;
  font-weight: 700;
  color: #93c5d8;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  margin-bottom: 10px;
}}
.cover-title {{
  font-size: 62px;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.05;
  margin-bottom: 14px;
  color: #ffffff;
}}
.cover-sub {{
  font-size: 18px;
  line-height: 1.55;
  color: #dbe8ee;
  font-weight: 400;
  margin-bottom: 30px;
}}
.cover-sub strong {{
  color: #ffffff;
  font-weight: 700;
}}
.cover-journey {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 8px;
}}
.cj-node {{
  flex: 1;
  display: flex;
  align-items: center;
  gap: 12px;
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.22);
  border-radius: 12px;
  padding: 14px 16px;
}}
.cj-accent {{
  background: rgba(21, 128, 61, 0.22);
  border-color: rgba(134, 239, 172, 0.45);
}}
.cj-num {{
  font-size: 13px;
  font-weight: 800;
  color: #93c5d8;
  background: rgba(255, 255, 255, 0.12);
  width: 28px;
  height: 28px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}
.cj-accent .cj-num {{
  color: #bbf7d0;
  background: rgba(21, 128, 61, 0.45);
}}
.cj-title {{
  font-size: 14px;
  font-weight: 800;
  color: #ffffff;
  margin-bottom: 2px;
}}
.cj-sub {{
  font-size: 11px;
  color: #c8dde7;
}}
.cj-arrow {{
  color: rgba(255, 255, 255, 0.45);
  font-size: 16px;
  font-weight: 700;
  flex-shrink: 0;
}}
.cover-bottom {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-top: 16px;
  border-top: 1px solid rgba(255, 255, 255, 0.18);
}}
.cover-team-flat {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 13.5px;
  color: #e2eef3;
}}
.cover-team-flat strong {{
  color: #ffffff;
  font-weight: 800;
}}
.team-sep {{
  color: rgba(255, 255, 255, 0.35);
}}
.cover-url {{
  font-size: 11.5px;
  color: #93c5d8;
}}

/* Slide 02 SCQA 훅 & Slide 03 결론 선제시 */
.hook-card {{
  border-top: 3px solid {RED};
}}
.hook-q {{
  font-size: 11.6px;
  background: {SLATE_SOFT};
  padding: 7px 10px;
  border-radius: 6px;
  color: {TEXT};
  margin-bottom: 7px;
  line-height: 1.42;
}}
.hook-src {{
  font-size: 11.3px;
  color: {MUTED};
  margin-bottom: 9px;
  line-height: 1.45;
}}
.hook-fail {{
  background: {RED_SOFT};
  border: 1px solid {RED_BORDER};
  border-radius: 8px;
  padding: 9px 12px;
  margin-bottom: 8px;
}}
.hf-badge {{
  display: inline-block;
  font-size: 10.2px;
  font-weight: 800;
  color: {RED};
  background: #ffffff;
  border: 1px solid {RED_BORDER};
  padding: 1.5px 8px;
  border-radius: 9999px;
  margin-bottom: 5px;
}}
.hf-quote {{
  font-size: 12px;
  color: {TEXT};
  line-height: 1.45;
  margin-bottom: 4px;
}}
.hf-quote strong {{
  color: {RED};
}}
.hf-why {{
  font-size: 11.2px;
  color: {RED};
  line-height: 1.42;
}}
.hook-teaser {{
  font-size: 10.6px;
  color: {NAVY};
  font-weight: 600;
}}
.question-box {{
  background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY} 100%);
  border-color: {NAVY_DARK};
  color: #ffffff;
  padding: 14px 18px;
}}
.qb-kicker {{
  font-size: 10.5px;
  font-weight: 800;
  color: #93c5d8;
  letter-spacing: 0.06em;
  margin-bottom: 5px;
}}
.qb-title {{
  font-size: 14.5px;
  font-weight: 800;
  line-height: 1.45;
  color: #ffffff;
  margin-bottom: 6px;
}}
.qb-sub {{
  font-size: 11.2px;
  color: #cfe0e8;
  line-height: 1.42;
}}
.exec-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
  margin-bottom: 10px;
}}
.exec-kpi {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-top: 3px solid {NAVY};
  border-radius: 10px;
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 9px;
}}
.ek-top {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}}
.ek-ctx {{
  font-size: 10.2px;
  color: {LIGHT};
  font-weight: 600;
}}
.ek-compare {{
  display: grid;
  grid-template-columns: 1fr 22px 1.15fr;
  align-items: stretch;
  gap: 4px;
}}
.ek-arrow {{
  display: flex;
  align-items: center;
  justify-content: center;
  color: {NAVY};
  font-size: 16px;
  font-weight: 800;
}}
.ek-side {{
  border-radius: 8px;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}}
.ek-before {{
  background: {SLATE_SOFT};
  border: 1px solid {BORDER};
}}
.ek-after {{
  background: {GREEN_SOFT};
  border: 1px solid {GREEN_BORDER};
}}
.ek-cap {{
  font-size: 9.8px;
  color: {MUTED};
  font-weight: 600;
  line-height: 1.25;
}}
.ek-side strong {{
  font-size: 18px;
  font-weight: 800;
  color: {TEXT};
  line-height: 1.2;
}}
.ek-after strong {{
  color: {GREEN};
}}
.ek-pct {{
  font-size: 10.5px;
  color: {MUTED};
  font-weight: 700;
}}
.ek-delta {{
  color: {GREEN};
}}
.ek-foot {{
  font-size: 11px;
  color: {MUTED};
  line-height: 1.38;
  padding-top: 6px;
  border-top: 1px dashed {BORDER};
}}
.ek-foot strong {{
  color: {TEXT};
}}
.story-map {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 10px;
  padding: 10px 14px;
}}
.sm-head {{
  font-size: 11.4px;
  color: {NAVY};
  margin-bottom: 8px;
}}
.sm-steps {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}}
.sm-step {{
  flex: 1;
  background: {CANVAS};
  border: 1px solid {BORDER};
  border-radius: 8px;
  padding: 7px 9px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}}
.sm-num {{
  font-size: 9.8px;
  font-weight: 800;
  color: {NAVY};
}}
.sm-step strong {{
  font-size: 11.4px;
  color: {TEXT};
}}
.sm-step span:last-child {{
  font-size: 10px;
  color: {MUTED};
}}
.sm-arr {{
  color: {NAVY_MID};
  font-weight: 800;
  font-size: 13px;
  flex-shrink: 0;
}}

/* Slide 02 전용 */
.dual-pill-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}}
.mini-box {{
  background: {CANVAS};
  border: 1px solid {BORDER};
  border-radius: 8px;
  padding: 10px 12px;
}}
.mini-kicker {{
  font-size: 11.5px;
  font-weight: 800;
  margin-bottom: 4px;
}}
.mini-p {{
  font-size: 11.4px;
  line-height: 1.45;
  color: {MUTED};
}}
.mini-p strong {{ color: {TEXT}; }}
.timeline-strip {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 14px;
  background: #ffffff;
  border: 1px solid {BORDER};
  border-radius: 10px;
  padding: 11px 16px;
}}
.tl-node {{
  font-size: 11.8px;
  color: {TEXT};
  display: flex;
  align-items: center;
  gap: 7px;
}}
.tl-date {{
  font-size: 10.5px;
  font-weight: 700;
  background: {NAVY_SOFT};
  color: {NAVY};
  padding: 2px 6px;
  border-radius: 5px;
}}
.tl-arrow {{
  color: {LIGHT};
  font-weight: 700;
}}

/* Slide 03 포렌식 */
.forensic-box {{
  display: flex;
  flex-direction: column;
  gap: 7px;
}}
.f-commit {{
  display: flex;
  align-items: center;
  gap: 8px;
  background: {CANVAS};
  border: 1px solid {BORDER};
  border-radius: 7px;
  padding: 8px 10px;
  font-size: 11.3px;
}}
.f-commit-bad {{
  background: {RED_SOFT};
  border-color: {RED_BORDER};
}}
.f-sha {{
  background: {NAVY};
  color: #ffffff;
  font-size: 10.5px;
  font-weight: 700;
  padding: 2px 6px;
  border-radius: 4px;
  flex-shrink: 0;
}}
.f-time {{
  font-size: 10px;
  color: {LIGHT};
  flex-shrink: 0;
}}
.f-desc {{
  color: {TEXT};
  line-height: 1.38;
}}
.f-diff-arrow {{
  font-size: 11.3px;
  color: {RED};
  padding-left: 10px;
}}
.pill-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}}
.stat-pill {{
  font-size: 10.8px;
  background: {SLATE_SOFT};
  border: 1px solid {BORDER_STRONG};
  color: {TEXT};
  padding: 4px 8px;
  border-radius: 6px;
}}
.stat-pill-green {{
  background: {GREEN_SOFT};
  border-color: {GREEN_BORDER};
  color: {GREEN};
}}
.stat-pill-navy {{
  background: {NAVY_SOFT};
  border-color: #b8d4e0;
  color: {NAVY};
}}

/* Slide 04 메트릭 칩 & 게이지 */
.mini-3col {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
}}
.metric-chip {{
  background: {CANVAS};
  border: 1px solid {BORDER};
  border-radius: 8px;
  padding: 8px 10px;
  text-align: center;
}}
.mc-top {{ font-size: 11px; font-weight: 700; color: {NAVY}; }}
.mc-val {{ margin: 4px 0; font-size: 11.5px; }}
.mc-sub {{ font-size: 10px; color: {MUTED}; }}
.kpi-4grid {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 8px;
}}
.kpi-box {{
  border-radius: 8px;
  padding: 10px 8px;
  text-align: center;
  border: 1px solid {BORDER};
}}
.kpi-green {{ background: {GREEN_SOFT}; border-color: {GREEN_BORDER}; }}
.kpi-navy {{ background: {NAVY_SOFT}; border-color: #b8d4e0; }}
.kb-lbl {{ font-size: 10.5px; color: {MUTED}; font-weight: 700; }}
.kb-val {{ font-size: 22px; font-weight: 800; color: {TEXT}; margin: 3px 0; }}
.kpi-green .kb-val {{ color: {GREEN}; }}
.kpi-navy .kb-val {{ color: {NAVY}; }}
.kb-req {{ font-size: 9.8px; color: {LIGHT}; }}

.bar-inline-list {{
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.bi-row {{
  display: grid;
  grid-template-columns: 122px 1fr 116px;
  gap: 8px;
  align-items: center;
  font-size: 11.2px;
}}
.bi-lbl {{ color: {MUTED}; font-weight: 600; }}
.bi-track {{ height: 12px; background: #edf2f7; border-radius: 9999px; overflow: hidden; }}
.bi-fill {{ height: 100%; border-radius: 9999px; }}
.bi-val {{ text-align: right; font-weight: 700; }}

/* Slide 05 Lock strip */
.lock-strip {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 7px 12px;
  font-size: 11.3px;
  color: {TEXT};
}}

/* Slide 06 실패 리스트 */
.fail-list {{
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.fail-item {{
  display: grid;
  grid-template-columns: 132px 1fr;
  gap: 8px;
  align-items: start;
  font-size: 11.4px;
  line-height: 1.44;
  color: {TEXT};
}}

/* Slide 08 우측 빅 스탯 */
.stat-big-row {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}}
.sb-item {{
  background: {CANVAS};
  border: 1px solid {BORDER};
  border-radius: 8px;
  padding: 10px;
  text-align: center;
}}
.sb-lbl {{ font-size: 11px; color: {MUTED}; font-weight: 700; }}
.sb-val {{ font-size: 26px; font-weight: 800; margin: 2px 0; }}
.sb-sub {{ font-size: 10.5px; color: {LIGHT}; }}

/* Slide 09 미니 3KPI */
.kpi-3mini {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
}}
.km-box {{
  background: {CANVAS};
  border: 1px solid {BORDER};
  border-radius: 7px;
  padding: 8px;
  text-align: center;
  display: flex;
  flex-direction: column;
  gap: 2px;
}}
.km-lbl {{ font-size: 10px; color: {MUTED}; font-weight: 600; }}
.km-box strong {{ font-size: 15px; }}

/* Slide 11 Q&A 대조 */
.qa-q {{
  font-size: 11.6px;
  color: {TEXT};
  background: {SLATE_SOFT};
  padding: 6px 10px;
  border-radius: 6px;
  margin-bottom: 6px;
}}
.qa-src {{
  font-size: 10.8px;
  color: {NAVY};
  margin-bottom: 8px;
  line-height: 1.4;
}}
.qa-compare {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}}
.qa-box {{
  border-radius: 8px;
  padding: 9px 10px;
  border: 1px solid transparent;
  font-size: 11.1px;
  line-height: 1.45;
}}
.qa-bad {{ background: {RED_SOFT}; border-color: {RED_BORDER}; }}
.qa-good {{ background: {GREEN_SOFT}; border-color: {GREEN_BORDER}; }}
.qa-head {{ margin-bottom: 5px; }}
.qa-box p {{ color: {TEXT}; margin-bottom: 5px; }}
.qa-why {{ font-size: 10.3px; color: {MUTED}; font-weight: 600; }}

/* Slide 12 하단 바 */
.footer-metric-bar {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 12px;
  background: #ffffff;
  border: 1px solid {BORDER};
  border-radius: 8px;
  padding: 10px 16px;
  font-size: 11.5px;
  color: {MUTED};
}}
.footer-metric-bar strong {{ color: {NAVY}; }}

/* Slide 13 Live Demo (Dark FinDart Navy) */
.slide-demo {{
  background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY} 100%);
  color: #ffffff;
  padding: 30px 48px 26px 48px;
  justify-content: space-between;
}}
.demo-topbar {{
  display: flex;
  justify-content: space-between;
  align-items: center;
}}
.demo-title {{
  font-size: 30px;
  font-weight: 800;
  letter-spacing: -0.025em;
  color: #ffffff;
  margin-top: 14px;
}}
.demo-sub {{
  font-size: 14.5px;
  color: #cde1ea;
  margin-top: 6px;
  margin-bottom: 18px;
}}
.demo-sub code {{
  background: rgba(255,255,255,0.14);
  color: #ffffff;
}}
.demo-grid {{
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 12px;
  flex: 1;
  align-items: stretch;
}}
.demo-card {{
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.2);
  border-radius: 12px;
  padding: 16px 14px;
  display: flex;
  flex-direction: column;
}}
.demo-card-hi {{
  background: rgba(21, 128, 61, 0.22);
  border-color: rgba(134, 239, 172, 0.55);
}}
.demo-num {{
  font-size: 28px;
  font-weight: 800;
  color: #93c5d8;
  line-height: 1;
  margin-bottom: 10px;
}}
.demo-card-hi .demo-num {{ color: #86efac; }}
.demo-h {{
  font-size: 14.5px;
  font-weight: 800;
  color: #ffffff;
  line-height: 1.3;
  margin-bottom: 8px;
}}
.demo-time {{
  display: inline-block;
  align-self: flex-start;
  font-size: 10.8px;
  font-weight: 700;
  background: rgba(255, 255, 255, 0.14);
  color: #fde68a;
  padding: 2px 7px;
  border-radius: 5px;
  margin-bottom: 12px;
}}
.demo-p {{
  font-size: 12px;
  line-height: 1.55;
  color: #e2eef3;
}}
.demo-p strong {{ color: #ffffff; }}
.demo-p code {{
  background: rgba(255,255,255,0.16);
  color: #ffffff;
  font-size: 0.9em;
  white-space: nowrap;
}}
.demo-cue {{
  margin-top: auto;
  padding-top: 12px;
  border-top: 1px solid rgba(255, 255, 255, 0.16);
}}
.dc-lbl {{
  font-size: 10px;
  font-weight: 700;
  color: #93c5d8;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  margin-bottom: 5px;
}}
.demo-card-hi .dc-lbl {{ color: #86efac; }}
.dc-txt {{
  font-size: 11px;
  line-height: 1.48;
  color: #dbe8ee;
}}
.dc-txt code {{
  background: rgba(255,255,255,0.16);
  color: #ffffff;
}}
.demo-footer {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-top: 14px;
  margin-top: 16px;
  border-top: 1px solid rgba(255,255,255,0.18);
  font-size: 11.5px;
  color: #b8d4e0;
}}
.demo-footer code {{
  background: rgba(255,255,255,0.14);
  color: #ffffff;
}}
.demo-top-link {{
  display: inline-block;
  padding: 5px 12px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.32);
  color: #ffffff;
  font-size: 11.5px;
  font-weight: 700;
  text-decoration: none;
}}
.demo-actions {{
  display: flex;
  align-items: center;
  gap: 10px;
}}
.demo-cta {{
  display: inline-flex;
  align-items: center;
  padding: 7px 14px;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 700;
  text-decoration: none;
}}
.demo-cta-primary {{
  background: #ffffff;
  color: {NAVY};
}}
.demo-cta-secondary {{
  background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.35);
  color: #ffffff;
}}

/* Slide 14 */
.qa-mini {{
  font-size: 11.5px;
  line-height: 1.5;
  color: {TEXT};
}}
.disc-list {{
  display: flex;
  flex-direction: column;
  gap: 9px;
}}
.disc-item {{
  display: grid;
  grid-template-columns: 28px 1fr;
  gap: 9px;
  align-items: start;
  font-size: 11.4px;
  line-height: 1.45;
}}
.disc-n {{
  width: 24px;
  height: 24px;
  border-radius: 6px;
  background: {NAVY};
  color: #fff;
  font-size: 11px;
  font-weight: 800;
  display: flex;
  align-items: center;
  justify-content: center;
}}

/* Slide 15 Governance Strip */
.gov-strip {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 14px;
  background: #ffffff;
  border: 1px solid {BORDER};
  border-radius: 10px;
  padding: 12px 16px;
}}
.gov-step {{
  font-size: 11.6px;
  line-height: 1.4;
  color: {TEXT};
  flex: 1;
}}
.gov-badge {{
  display: inline-block;
  background: {NAVY};
  color: #fff;
  font-size: 10px;
  font-weight: 700;
  padding: 2px 6px;
  border-radius: 4px;
  margin-right: 6px;
}}
.gov-arrow {{
  font-size: 16px;
  font-weight: 800;
  color: {LIGHT};
}}

/* Slide 16 Takeaway & Roadmap */
.takeaway-list {{
  display: flex;
  flex-direction: column;
  gap: 14px;
}}
.tk-item {{
  display: grid;
  grid-template-columns: 36px 1fr;
  gap: 12px;
  align-items: start;
}}
.tk-num {{
  width: 34px;
  height: 34px;
  border-radius: 8px;
  background: {NAVY};
  color: #fff;
  font-size: 14px;
  font-weight: 800;
  display: flex;
  align-items: center;
  justify-content: center;
}}
.tk-h {{
  font-size: 13.5px;
  font-weight: 800;
  color: {TEXT};
  margin-bottom: 4px;
}}
.tk-p {{
  font-size: 11.7px;
  line-height: 1.5;
  color: {MUTED};
}}
.roadmap-list {{
  display: flex;
  flex-direction: column;
  gap: 11px;
}}
.rm-item {{
  display: grid;
  grid-template-columns: 138px 1fr;
  gap: 10px;
  align-items: start;
  font-size: 11.6px;
  line-height: 1.48;
}}
.closing-box {{
  background: {NAVY};
  color: #ffffff;
  border: none;
  padding: 16px 20px;
}}
.cb-title {{
  font-size: 20px;
  font-weight: 800;
  margin-bottom: 8px;
}}
.cb-links {{
  font-size: 11px;
  line-height: 1.55;
  color: #d6e6ee;
}}
.cb-links strong {{ color: #ffffff; }}
.cb-links a {{
  color: #93c5d8;
  text-decoration: none;
  border-bottom: 1px solid rgba(147, 197, 216, 0.45);
}}

/* Code block in Appendix A1 */
.code-box {{
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 8px;
  padding: 12px 14px;
  font-size: 11.2px;
  line-height: 1.55;
  white-space: pre-wrap;
}}
"""


def build_html_document() -> str:
    """전체 21장 슬라이드 HTML 문서를 조합한다."""
    slides_html = "\n".join(build_slides())
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <title>FinDart QA — 4차 프로젝트 발표자료 (3팀 삼강오륜)</title>
  <style>{CSS}</style>
</head>
<body>
{slides_html}
</body>
</html>
"""


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    """Playwright Chromium으로 1280x720 16:9 PDF를 렌더링한다."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
        page.emulate_media(media="screen")
        page.pdf(
            path=str(pdf_path),
            width="1280px",
            height="720px",
            print_background=True,
            margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
            prefer_css_page_size=True,
        )
        browser.close()


def main() -> None:
    """HTML 슬라이드 생성 및 선택적 PDF 렌더링을 실행한다."""
    parser = argparse.ArgumentParser(description="FinDart QA 16:9 발표자료 생성기")
    parser.add_argument("--html-out", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--pdf-out", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--html-only", action="store_true")
    args = parser.parse_args()

    args.html_out.parent.mkdir(parents=True, exist_ok=True)
    args.html_out.write_text(build_html_document(), encoding="utf-8")
    print(f"HTML written: {args.html_out}")

    if not args.html_only:
        args.pdf_out.parent.mkdir(parents=True, exist_ok=True)
        render_pdf(args.html_out, args.pdf_out)
        print(f"PDF written:  {args.pdf_out}")


if __name__ == "__main__":
    main()
