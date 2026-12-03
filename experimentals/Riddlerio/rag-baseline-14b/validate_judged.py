"""평가 결과 JSONL을 팀 채점기 grade() 규칙으로 검사한다 (팀 src/evaluation.py를 그대로 사용).

  python validate_judged.py <team_v2 폴더> <결과 jsonl> [--repo <findart-qa>]
문제 없으면 "OK n줄", 문제가 있으면 question_id별 오류를 출력하고 종료 코드 1.
"""
import argparse, json, sys
from pathlib import Path

DEFAULT_REPO = 'C:/Users/kor02/AppData/Local/Temp/claude/53857b7c4bc3babf/5b3c555d-716a-4aa4-be2d-546284683dd1/scratchpad/findart-qa'


def main(a):
    sys.path.insert(0, a.repo)
    from src.evaluation import grade
    pack = json.loads((Path(a.team_dir) / 'packet.json').read_text(encoding='utf-8'))
    cases = {c['request_id']: c for c in pack['cases']}
    bad, n = [], 0
    for i, line in enumerate(open(a.result, encoding='utf-8'), 1):
        if not line.strip():
            continue
        n += 1
        try:
            j = json.loads(line)
            case = cases[j['request_id']]
            assert case['question_id'] == j['question_id'], 'question_id와 request_id가 다른 문항'
            grade(case, j['result'])
        except Exception as e:  # 형식·인용·허용값 오류를 모두 보고
            bad.append(f"줄 {i} (question_id {locals().get('j', {}).get('question_id')}): {type(e).__name__}: {e}")
    if bad:
        print('\n'.join(bad)); sys.exit(1)
    print(f'OK {n}줄')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(); p.add_argument('team_dir'); p.add_argument('result'); p.add_argument('--repo', default=DEFAULT_REPO)
    main(p.parse_args())
