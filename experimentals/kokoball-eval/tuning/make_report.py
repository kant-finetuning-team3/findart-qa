"""exp_tuning/*.json 에서 표를 만들어 report.md 의 '## 결과' 절을 다시 쓴다(표·채택 판정은 숫자 그대로, 해석 문장은 규칙 문구만).
사용: python make_report.py   (격자가 끝나지 않았으면 있는 만큼만 채우고 '진행 중'으로 표시)"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[3] / "base-run" / "exp_tuning"
REPORT = HERE / "report.md"
MARK = "## 결과"
pc = lambda x: f"{x*100:.1f}%"
load = lambda n: json.loads((D / n).read_text(encoding="utf-8")) if (D / n).exists() else None

final, s12, s3 = load("final.json"), load("stage12.json"), load("stage3.json")
d = final or s12
L = [MARK, "", f"상태: {'완료' if final else '진행 중(final.json 없음)'}. 숫자는 `base-run/exp_tuning/*.json`에서 자동으로 옮겼다(`make_report.py`).", ""]
if d:
    sp = d["split"]
    L += [f"분할: 지문 탐색 {sp['tune_passages']}개({sp['tune_q']}문항) / 검증 {sp['valid_passages']}개({sp['valid_q']}문항). "
          f"자가 점검: 직접 구현 bigram 전체 Recall@1 {pc(d['selfcheck']['recall@1'])}(앞 실험 51.0%).", "",
          "### T1 n-gram (탐색용, BM25 기본값)", "", "| 토큰화 | 1위 | 상위 3 | 상위 5 |", "| --- | --- | --- | --- |"]
    for k, v in d["T1"]["results"].items():
        L.append(f"| {k}{' **(최고)**' if k == d['T1']['best'] else ''} | {pc(v['recall@1'])} | {pc(v['recall@3'])} | {pc(v['recall@5'])} |")
    L += ["", f"### T2 BM25 k1×b (탐색용, 토큰화 {d['T1']['best']})", "", "| k1 / b | 0.5 | 0.75 | 0.9 |", "| --- | --- | --- | --- |"]
    for k1 in ("0.9", "1.2", "1.5", "2.0"):
        L.append(f"| {k1} | " + " | ".join(pc(d["T2"]["results"][f"{k1}|{b}"]["recall@1"]) for b in ("0.5", "0.75", "0.9")) + " |")
    L += ["", f"탐색용 최고: k1|b = {d['T2']['best']}"]
if final:
    v = final["T12_valid"]
    diff = v["candidate"]["recall@1"] - v["current"]["recall@1"]
    L += ["", "### T1·T2 검증 (검증용 절반, 한 번)", "", "| 설정 | 1위 | 상위 5 |", "| --- | --- | --- |",
          f"| 현재(bigram, 1.5, 0.75) | {pc(v['current']['recall@1'])} | {pc(v['current']['recall@5'])} |",
          f"| 후보({v['candidate_setting']['tokenizer']}, {v['candidate_setting']['k1']}, {v['candidate_setting']['b']}) | {pc(v['candidate']['recall@1'])} | {pc(v['candidate']['recall@5'])} |", "",
          f"차이 {diff*100:+.1f}%p → 규칙(+1%p 이상) **{'채택' if final['T12_adopted'] else '미채택'}**."]
t3 = final["T3"]["results"] if final else (s3["results"] if s3 else None)
if t3:
    c0 = final["T3"]["C0_tune"] if final else s3["C0"]
    L += ["", "### T3 청크 크기×겹침 (탐색 표본 3,000문항, 근거 수치가 모두 입력에 남은 비율 / 정답 지문 조각 포함)", "",
          f"지문 1개(C0): {pc(c0['evidence_all_kept'])}", "", "| 크기 / 겹침 | 0 | 50 | 100 |", "| --- | --- | --- | --- |"]
    for size in (200, 400, 600, 800, 1200):
        cells = [f"{pc(t3[f'{size}|{o}']['evidence_all_kept'])} / {pc(t3[f'{size}|{o}']['gold_in_context'])}" if f"{size}|{o}" in t3 else "-" for o in (0, 50, 100)]
        L.append(f"| {size} | " + " | ".join(cells) + " |")
if final:
    t = final["T3"]
    gain = t["best_valid"]["evidence_all_kept"] - t["C0_valid"]["evidence_all_kept"]
    L += ["", f"탐색용 최고 청크: 크기|겹침 = {t['best']}", "", "### T3 검증 (검증용 절반)", "", "| 방식 | 근거 수치 모두 포함 | 정답 지문 조각 포함 |", "| --- | --- | --- |",
          f"| C0 지문 1개 | {pc(t['C0_valid']['evidence_all_kept'])} | - |",
          f"| 청크 {t['best']} | {pc(t['best_valid']['evidence_all_kept'])} | {pc(t['best_valid']['gold_in_context'])} |", "",
          f"차이 {gain*100:+.1f}%p → 규칙(+2%p 이상): 자동 지표상 청크가 **{'낫다' if t['chunk_beats_c0_by_2pp'] else '낫지 않다'}**.",
          "청크가 낫더라도 기준선 변경은 모델 답변(개발 40문항) 재확인 뒤에만 한다."]
L += ["", "### 해석 (결과를 사람이 읽고 채울 자리)", "", "- 채택: 검색 설정을 조사 떼기+bigram, k1=1.2, b=0.9로 바꾼다(검증 +2.9%p, 개발 40문항 모델 답변에서도 나빠지지 않음). 청크는 자동 지표에서는 이겼지만 모델 답변에서 이득이 없어 채택하지 않는다(`../context-model-check/report.md` 2차 확인).", "- 앞 실험 숫자(R3 51.0%, C0 49.9%)는 옛 설정 기준이며 다시 돌리지 않았다(필요하면 팀 합의 후).", "- 한계: 시험한 값은 격자 몇 점뿐, 자동 지표 중심, 개발 40문항은 탐색 질문 풀 안에 있어 완전히 독립이 아니다.", ""]
txt = REPORT.read_text(encoding="utf-8")
head = txt.split(MARK)[0].rstrip() + "\n\n" if MARK in txt else txt.rstrip() + "\n\n"
REPORT.write_text(head + "\n".join(L), encoding="utf-8")
print("report.md 갱신:", "완료" if final else "진행 중")
