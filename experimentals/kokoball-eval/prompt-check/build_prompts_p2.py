"""P2 프롬프트 실험 입력: 최종 설정(FW)이 만든 입력 80개 × (P0r 대조군, P2-A, P2-B) 지시문. 계획은 report.md "2차 프롬프트 실험 P2-A, P2-B".
question_id: P0r = 1100000+원래 ID, P2A = 1200000+, P2B = 1300000+. 사용자 메시지는 FW와 글자까지 같고 시스템 지시만 다르다.
지시문이 길어진 만큼 입력이 1,792토큰을 넘는 프롬프트는 문서 끝을 그만큼 줄인다(출력 256토큰을 남기는 예산 규칙).
사용(레포 루트에서): <venv>/python experimentals/kokoball-eval/prompt-check/build_prompts_p2.py → base-run/exp_p2/prompts_p2.jsonl (있으면 멈춤)"""
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "base-run"))
from run_dev import GEN, SYSTEM as P0

SUFFIX = {
    "P0r": "",
    "P2A": " 모든 수치에는 표의 단위(백만원, %, 천USD 등)와 기준 기간을 반드시 함께 표기하세요.",
    "P2B": " 풀이 과정이나 부연 설명은 생략하고, 질문한 각 항목의 핵심 결과(수치·단위)만 항목별로 짧게 나열하세요.",
}
BASE = {"P0r": 1100000, "P2A": 1200000, "P2B": 1300000}
OUT = ROOT / "base-run" / "exp_p2" / "prompts_p2.jsonl"
LIMIT = 1792
TK = Tokenizer.from_file(str(ROOT / "base-run" / "tok" / "qwen3-14b-tokenizer.json"))


def chat(system: str, user: str) -> str:  # Qwen 채팅 템플릿(enable_thinking=False) 모양으로 센다
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def fit(system: str, user: str):
    """입력이 1,792토큰을 넘으면 질문 앞 문서 끝을 줄인다. (사용자 메시지, 입력 토큰 수, 줄인 토큰 수)"""
    n = len(TK.encode(chat(system, user)).ids)
    cut = 0
    while n > LIMIT:
        body, q = user.rsplit("\n\n질문:", 1)
        step = n - LIMIT + 2
        body = TK.decode(TK.encode(body, add_special_tokens=False).ids[:-step])
        cut += step
        user = body + "\n\n질문:" + q
        n = len(TK.encode(chat(system, user)).ids)
    return user, n, cut


def main() -> None:
    assert not OUT.exists(), f"{OUT} 이미 있음"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fw = {}
    for run in ("exp_dev40_new", "exp_rag_next"):
        for l in (ROOT / "base-run" / run / "prompts_rn.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r["setting"] == "FW":
                fw[r["orig_question_id"]] = r
    assert len(fw) == 80
    n, trimmed = 0, []
    with OUT.open("w", encoding="utf-8") as f:
        for name, suffix in SUFFIX.items():
            for q, r in sorted(fw.items()):
                assert r["system"] == P0 and r["generation"] == GEN
                user, tok, cut = fit(P0 + suffix, r["user"])
                if cut:
                    trimmed.append((name, q, cut))
                f.write(json.dumps({**{k: r[k] for k in ("company", "doc_type", "doc_title", "expected_document_ids", "context", "gold_in_context")},
                                    "tokens": tok, "user": user, "question_id": BASE[name] + q, "setting": name, "orig_question_id": q,
                                    "system": P0 + suffix, "generation": GEN}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n}개 저장(80문항 × {len(SUFFIX)}지시문), 입력 한도(1,792) 때문에 문서 끝을 줄인 프롬프트 {len(trimmed)}개: {trimmed}")


if __name__ == "__main__":
    main()
