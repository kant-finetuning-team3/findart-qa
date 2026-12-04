"""Apply three documented question-scope decisions to stored predictions, without inference."""
from collections import Counter
import re
from prepare import BASE, OUT, read, rows, save_once, sha

RULES = {
    242: {"required": "금리 상승과 하락 각각 차입금과 리스부채 영향(부호·백만원), 민감도가 큰 항목",
          "additional": "두 항목 합계", "grades": ["완전 충족", "부분 충족", "부분 충족"],
          "reason": "P0는 상승·하락의 개별 금액과 큰 항목을 답했다. 1에폭은 방향을 생략했고 2에폭은 ±의 상승·하락 대응을 적지 않았다."},
    595: {"required": "P0 입력의 공시 제목을 포함해 제출 회사를 확인", "additional": "본문 자체의 한계",
          "grades": ["완전 충족"] * 3, "reason": "입력 제목은 LG전자 기업지배구조보고서다. 세 답변 모두 LG전자를 지목했다."},
    3219: {"required": "미국과 멕시코의 LG Innotek 관련 법인을 국가별로 빠짐없이 식별",
           "additional": "지배·비지배 지분율과 사실상 지배력", "grades": ["미흡", "완전 충족", "미흡"],
           "reason": "P0는 Alphonso 혼입, 1에폭은 미국 세 법인과 멕시코 한 법인을 정확히 답했고 2에폭은 LG Magna를 포함했다."},
}
NAMES = ["base", "epoch1", "epoch2"]
GRADES = ["미흡", "부분 충족", "완전 충족"]


def main():
    answers = [{r["question_id"]: r for r in rows(BASE / (name + ".jsonl"))} for name in NAMES]
    reviews = {}
    for line in (BASE / "direct_review_dev31.md").read_text().splitlines():
        if re.match(r"^\| \d+ \|", line):
            i, old_label, *rest = [col.strip() for col in line.strip("|").split("|")]
            q = int(i)
            original = rest[:3]
            reviews[q] = dict(question_id=q, original_label=old_label, shared_key=original,
                              question_scope=RULES.get(q, {}).get("grades", original),
                              response_sha256=[sha(x[q]["answer"].encode()) for x in answers])
    assert len(reviews) == 31 and all(set(a) == set(reviews) for a in answers)
    summary = {}
    for rubric in ["shared_key", "question_scope"]:
        summary[rubric] = {name: dict(Counter(r[rubric][j] for r in reviews.values())) for j,name in enumerate(NAMES)}
    save_once(OUT / "legacy-scope-comparison.json",
              dict(method="Paired retrospective Codex review, identical saved outputs; original team-key grades retained.",
                   rules=RULES, summary=summary, cases=list(reviews.values())))
    print(summary)


if __name__ == "__main__":
    main()
