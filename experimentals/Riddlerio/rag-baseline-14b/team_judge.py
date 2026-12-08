"""팀 공통 채점기(PR #6, scripts/evaluate.py)를 손으로 돌리는 평가 모델과 잇는 다리.

팀 채점기는 Judge API 주소가 있어야 judge 단계를 자동으로 돈다. 여기서는 그 단계만 바꿔서
같은 문항 과제를 파일로 내보내고, 평가 모델이 낸 JSON을 팀 채점기의 reviews 형식으로 다시 모은다.
등급 계산(score)과 비교(compare)는 팀 채점기를 그대로 쓴다.

  python team_judge.py export  --repo <findart-qa> --run baseline.jsonl --out baseline_v2
  python team_judge.py collect --repo <findart-qa> --out baseline_v2 --judged <평가결과 폴더> --model <평가 모델 이름>
  python team_judge.py compare --repo <findart-qa> --base baseline_v2 --candidate prompt-v1_v2
SFT 노트북(oracle) 결과: export --mode oracle --run <실행>/p0.mine.predictions.jsonl --split dev --out <폴더>
  팀 공식 Judge와 맞추려면 Codex gpt-6.2-sol(xhigh)로 채점하고 collect --model gpt-6.2-sol --revision xhigh
"""
import argparse, json, re, shutil, subprocess, sys
from pathlib import Path

LABEL = re.compile(r'(?:^|\n\n)(?=\[S\d+\] )')


def evaluate(repo, *args):
    subprocess.run([sys.executable, str(Path(repo) / 'scripts/evaluate.py'), *map(str, args)], check=True)


def to_predictions(run_path, out):
    """PJ_Baseline 결과 한 줄 → 팀 채점기 예측 한 줄. contexts는 모델이 실제로 읽은 [S1]… 지문을 순서대로."""
    lines = []
    for r in map(json.loads, open(run_path, encoding='utf-8')):
        parts = [p for p in LABEL.split(r['context']) if p] if r['context'] else []
        assert len(parts) == len(r['sources']), f"{r['question_id']}: 지문 수 불일치"
        assert '\n\n'.join(parts) == r['context'], f"{r['question_id']}: 지문 복원 불일치"
        ctx = [{'document_id': s['document_id'], 'text': t} for s, t in zip(r['sources'], parts)]
        lines.append({'question_id': r['question_id'], 'status': 'ok' if r['status'] == 'answered' else 'error',
                      'answer': r['answer'], 'contexts': ctx,
                      'finish_reason': 'length' if r['truncated'] else 'stop',
                      'generated_tokens': r['out_tokens'], 'max_new_tokens': 256,
                      **({'trace_id': r['trace_id']} if r.get('trace_id') else {})})
    out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in lines), encoding='utf-8')
    return [x['question_id'] for x in lines]


def export(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    if a.mode == 'oracle':   # SFT 노트북 출력은 이미 팀 oracle 형식
        shutil.copyfile(a.run, out / 'predictions.jsonl')
        ids = [json.loads(l)['question_id'] for l in open(a.run, encoding='utf-8')]
    else:
        ids = to_predictions(a.run, out / 'predictions.jsonl')
    if a.ids:                # 예측 파일 중 일부만 채점할 때
        ids = json.loads(Path(a.ids).read_text())
    (out / 'ids.json').write_text(json.dumps(ids))
    evaluate(a.repo, 'select-key', '--split', a.split, '--ids', out / 'ids.json', '--out', out / 'key.json')
    evaluate(a.repo, 'prepare', '--mode', a.mode, '--key', out / 'key.json',
             '--predictions', out / 'predictions.jsonl', '--out', out / 'packet.json')
    pack = json.loads((out / 'packet.json').read_text(encoding='utf-8'))
    errors = json.loads((Path(a.repo) / 'configs/evaluation/v1/policy.json').read_text(encoding='utf-8'))['errors']
    tasks = [{'question_id': c['question_id'], 'request_id': c['request_id'],
              'input': {'allowed_errors': errors, **c['task']}} for c in pack['cases'] if c['status'] == 'ok']
    tdir = out / 'judge_input'; tdir.mkdir()
    for i in range(0, len(tasks), a.batch):
        (tdir / f'batch_{i // a.batch + 1:03d}.jsonl').write_text(
            ''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in tasks[i:i + a.batch]), encoding='utf-8')
    print(f'{len(tasks)}문항 → {tdir} ({-(-len(tasks) // a.batch)}개 묶음)')


def collect(a):
    out = Path(a.out)
    pack = json.loads((out / 'packet.json').read_text(encoding='utf-8'))
    want = {c['request_id']: c['question_id'] for c in pack['cases'] if c['status'] == 'ok'}
    rows, seen = [], set()
    for f in sorted(Path(a.judged).glob('*.jsonl')):
        for line in open(f, encoding='utf-8'):
            if not line.strip():
                continue
            j = json.loads(line)
            rid = j['request_id']
            if rid not in want or rid in seen:
                continue
            seen.add(rid)
            rows.append({'question_id': want[rid], 'request_id': rid, 'result': j['result']})
    missing = sorted(want[r] for r in set(want) - seen)
    print(f'판정 {len(rows)} / {len(want)}' + (f', 빠진 question_id {missing}' if missing else ''))
    reviews = {'protocol': pack['protocol'], 'judge': {'model': a.model, 'revision': a.revision, 'temperature': 0,
                                                        'endpoint': 'manual', 'judge_mode': a.judge_mode}, 'rows': rows}
    (out / 'judge.json').write_text(json.dumps(reviews, ensure_ascii=False), encoding='utf-8')
    evaluate(a.repo, 'score', '--packet', out / 'packet.json', '--reviews', out / 'judge.json', '--out', out / 'score.json')


def human(a):
    """판정 보류(review_needed) 문항으로 팀 human-sheet를 만들고, 읽기 쉬운 검토용 md를 같이 만든다."""
    out = Path(a.out)
    score = json.loads((out / 'score.json').read_text(encoding='utf-8'))
    ids = sorted(set(score['review_needed']['question_ids']) | set(a.ids or []))
    (out / 'human_ids.json').write_text(json.dumps(ids))
    evaluate(a.repo, 'human-sheet', '--packet', out / 'packet.json', '--ids', out / 'human_ids.json', '--out', out / 'human.json')
    sheet = json.loads((out / 'human.json').read_text(encoding='utf-8'))
    judged = {r['request_id']: r.get('result', {}) for r in json.loads((out / 'judge.json').read_text(encoding='utf-8'))['rows']}
    md = [f'# 사람 검토 ({out.parent.name}) — {len(sheet)}문항\n',
          '`human.json`의 각 항목에서 `reviewed_by`, `reason`, `grade`(완전 충족·부분 충족·미흡), '
          '`coverage`(sufficient·partial·absent), `grounding`(grounded·unsupported_minor·unsupported_core), '
          '`evidence`(`[{"index": 지문 번호, "quote": "지문에 있는 그대로의 문구"}]`)를 채운다. '
          '완전 충족은 coverage sufficient + grounding grounded + 근거 인용이 있어야 한다. '
          '다 채우면 `python team_judge.py rescore --repo <findart-qa> --out <이 폴더>`.\n']
    for row in sheet:
        j = judged.get(row['request_id'], {})
        md += [f"## {row['question_id']}\n", f"**질문:** {row['question']}\n",
               '**필수 사실:**\n' + '\n'.join(f"- {f['id']}: {f['expect']}" for f in row['key']['facts']) + '\n',
               f"**평가 모델 판단:** coverage={j.get('coverage')}, grounding={j.get('grounding')}, "
               f"사실={[(f['id'], f['verdict']) for f in j.get('facts', [])]}\n\n> {j.get('reason', '')}\n",
               f"**모델 답:**\n\n```\n{row['answer']}\n```\n",
               '**실제 입력 지문:**\n' + '\n'.join(f"\n[{i}] ({c['document_id'][:12]})\n```\n{c['text']}\n```"
                                               for i, c in enumerate(row['contexts'] or [])) + '\n']
    (out / 'human_review.md').write_text('\n'.join(md), encoding='utf-8')
    print(f'{len(sheet)}문항 → {out / "human.json"}, {out / "human_review.md"}')


def rescore(a):
    """자동 판정 + 사람 검토 시트로 다시 채점. 원래 자동 판정은 score.corrected.json 안에 그대로 남는다."""
    out = Path(a.out)
    evaluate(a.repo, 'score', '--packet', out / 'packet.json', '--reviews', out / 'judge.json',
             '--human', out / 'human.json', '--out', out / 'score.corrected.json')


def compare(a):
    target = Path(a.candidate) / f'comparison{"" if a.file == "score.json" else "." + a.file}'
    evaluate(a.repo, 'compare', '--base', Path(a.base) / a.file, '--candidate', Path(a.candidate) / a.file,
             '--scope', a.scope, '--out', target)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    e = s.add_parser('export'); e.add_argument('--run', required=True); e.add_argument('--batch', type=int, default=50)
    e.add_argument('--split', default='dev', choices=['dev', 'test'], help='Test 200 결과는 test')
    e.add_argument('--mode', default='rag', choices=['rag', 'oracle'], help='SFT 노트북 결과는 oracle')
    e.add_argument('--ids', help='채점할 question_id JSON 배열 (기본: 예측 파일 전체)')
    c = s.add_parser('collect'); c.add_argument('--judged', required=True); c.add_argument('--model', required=True)
    c.add_argument('--revision', default='manual')
    c.add_argument('--judge-mode', default='hybrid', choices=['hybrid', 'pure_llm'],
                   help='평가 모델에 준 지시: judge.md(hybrid) 또는 pure_judge.md+앵커(pure_llm)')
    m = s.add_parser('compare'); m.add_argument('--base', required=True); m.add_argument('--candidate', required=True)
    m.add_argument('--file', default='score.json', help='score.json 또는 score.corrected.json')
    m.add_argument('--scope', default='pipeline', choices=['pipeline', 'sft'])
    h = s.add_parser('human'); h.add_argument('--ids', type=int, nargs='*', help='보류 외에 더 검토할 question_id')
    r = s.add_parser('rescore')
    for x in (e, c, h, r):
        x.add_argument('--out', required=True)
    for x in (e, c, m, h, r):
        x.add_argument('--repo', required=True)
    a = p.parse_args()
    {'export': export, 'collect': collect, 'compare': compare, 'human': human, 'rescore': rescore}[a.cmd](a)
