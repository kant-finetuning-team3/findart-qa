"""report.md 그래프 3장. 값은 wandb에 기록한 실행 결과(runs/*.jsonl)와 팀 채점기 score.json, 생성 없는 근거 측정에서 가져온다."""
import json, statistics as st, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

D = Path(__file__).parent
OUT = D / 'repo/experimentals/Riddlerio/rag-baseline-14b/img'
OUT.mkdir(parents=True, exist_ok=True)
for f in ('Malgun Gothic', 'NanumGothic', 'AppleGothic'):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams['font.family'] = f; break
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c3c2b7',
                     'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'font.size': 10})
INK, MUTED = '#0b0b0b', '#52514e'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']   # 검증 통과(light): 실행 순서 고정
RUNS = [('baseline', '기준선', 'baseline.jsonl'), ('prompt-v1', 'prompt-v1', 'prompt-v1/prompt-v1.jsonl'),
        ('sample-t0.3-p0.9', '샘플링 T0.3', 'sample-t0.3-p0.9/sample-t0.3-p0.9.jsonl'),
        ('best-combined', '조합 후보', 'best-combined/best-combined.jsonl')]
RUNS = [r for r in RUNS if (D / r[2]).exists()]

# 1) 팀 채점기 등급 분포 (채점된 실행만)
graded = [(k, n) for k, n, _ in RUNS if (D / k / 'team_v2/score.json').exists()]
fig, ax = plt.subplots(figsize=(7.5, 0.6 + 0.55 * len(graded)))
shades = {'완전 충족': '#1c5aa3', '부분 충족': '#6ea4e3', '미흡': '#c9dcf3', '보류': '#d9d8d2'}
for y, (k, n) in enumerate(reversed(graded)):
    qs = json.load(open(D / k / 'team_v2/score.json', encoding='utf-8'))['questions']
    counts = {g: sum((q['grade'] or '보류') == g for q in qs) for g in shades}
    left = 0
    for g, v in counts.items():
        ax.barh(y, v, left=left, color=shades[g], edgecolor='#fcfcfb', linewidth=2, height=0.6, label=g if y == 0 else None)
        if v >= 12:
            ax.text(left + v / 2, y, f'{v}', ha='center', va='center', color='white' if g in ('완전 충족', '부분 충족') else INK, fontsize=9)
        left += v
ax.set_yticks(range(len(graded)), [n for _, n in reversed(graded)])
ax.set_xlim(0, 300)
ax.set_title('팀 채점기 v2 등급 분포 (문항 수, valid 300)', loc='left', color=INK, fontsize=11, pad=24)
ax.legend(ncol=4, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'grades.png', dpi=160); plt.close(fig)

# 2) 자동 지표 (wandb eval/* 값과 같은 계산) — 지표마다 작은 그래프, 실행은 고정 색
metrics = [('num_recall', '수치 재현율 ↑'), ('cond_recall', '조건어 재현율 ↑'), ('grounded', '근거성 ↑'), ('truncated', '출력 잘림 ↓')]
vals = {}
for k, n, p in RUNS:
    rows = [json.loads(l) for l in open(D / p, encoding='utf-8')]
    vals[k] = {m: st.fmean(float(r[m]) for r in rows if r[m] is not None) for m, _ in metrics}
fig, axes = plt.subplots(1, 4, figsize=(11, 3.1), sharey=False)
for ax, (m, title) in zip(axes, metrics):
    for i, (k, n, _) in enumerate(RUNS):
        v = vals[k][m]
        ax.bar(i, v, color=SERIES[i], width=0.7, edgecolor='#fcfcfb', linewidth=2)
        ax.text(i, v + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_title(title, color=INK, fontsize=10, loc='left'); ax.set_xticks([]); ax.set_ylim(0, 1.05)
    ax.grid(axis='y', color='#e8e7e2', linewidth=0.8); ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in range(len(RUNS))]
fig.legend(handles, [n for _, n, _ in RUNS], ncol=len(RUNS), frameon=False, loc='lower center', fontsize=9)
fig.suptitle('자동 지표 (wandb 기록값, valid 300문항)', x=0.01, ha='left', color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(OUT / 'auto_metrics.png', dpi=160); plt.close(fig)

# 3) 근거 포함률 측정 (생성 없음): 채점표 근거 행이 입력에 모두 들어간 문항 수
chunk = {150: 102, 250: 127, 350: 135, 500: 152, 700: 168, 1000: 167}            # 입력 1,792, K10
length = {'2k (1,792)': {350: 135, 700: 168}, '4k (3,840)': {350: 176, 700: 208}, '8k (7,936)': {350: 197, 700: 232}}  # 4k·8k는 K20
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
xs = list(chunk); a1.plot(xs, [chunk[x] / 3 for x in xs], color=SERIES[0], linewidth=2, marker='o', markersize=6)
for x in xs:
    a1.text(x, chunk[x] / 3 + 3, f'{chunk[x] / 3:.0f}%', ha='center', fontsize=8, color=INK)
a1.scatter([350], [45], s=120, facecolors='none', edgecolors=INK, linewidths=1.2)
a1.annotate('기준선', (350, 45), (420, 38), fontsize=8, color=MUTED)
a1.set_xlabel('CHUNK_TOKENS (입력 1,792, K 10)'); a1.set_ylabel('근거 행이 모두 들어간 문항 %'); a1.set_ylim(25, 85)
a1.set_title('청크 크기별', loc='left', color=INK, fontsize=10); a1.grid(axis='y', color='#e8e7e2', linewidth=0.8)
for j, c in enumerate((350, 700)):
    for i, (lbl, d) in enumerate(length.items()):
        x = i + (j - 0.5) * 0.36
        a2.bar(x, d[c] / 3, width=0.34, color=SERIES[j], edgecolor='#fcfcfb', linewidth=2, label=f'청크 {c}' if i == 0 else None)
        a2.text(x, d[c] / 3 + 1.5, f'{d[c] / 3:.0f}%', ha='center', fontsize=8, color=INK)
a2.set_xticks(range(3), list(length)); a2.set_xlabel('전체 길이 (입력 한도), 4k·8k는 K 20'); a2.set_ylim(25, 85)
a2.set_title('입력 길이별', loc='left', color=INK, fontsize=10); a2.legend(frameon=False, fontsize=9, loc='upper left')
a2.grid(axis='y', color='#e8e7e2', linewidth=0.8); a2.set_axisbelow(True)
fig.suptitle('근거 포함률 (생성 없이 측정, valid 300문항)', x=0.01, ha='left', color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / 'evidence_coverage.png', dpi=160); plt.close(fig)
print('saved', [p.name for p in OUT.iterdir()])
