"""PJ_Baseline 실행 결과를 Langfuse trace로 남기고, 팀 채점기 점수를 같은 trace에 연결한다.

팀 docs/evaluation.md: "각 점수를 채점 버전과 함께 해당 답변의 원래 Langfuse trace에 연결한다."
trace ID는 "findart:<실행 이름>:<question_id>"를 seed로 만든 고정값이라, 노트북·이 스크립트 어디서 만들어도 같다.

인증은 환경변수로만 받는다 (코드·파일에 키를 쓰지 않는다):
  LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST(팀 Langfuse 주소)

  python langfuse_log.py traces --name baseline --run baseline.jsonl
  python langfuse_log.py scores --name baseline --score baseline/team_v2/score.json
  (사람 검토 후) python langfuse_log.py scores --name baseline --score baseline/team_v2/score.corrected.json
  --dry 를 붙이면 보내지 않고 보낼 내용만 센다.
"""
import argparse, json, sys
from langfuse import Langfuse


def trace_id(name, qid):
    return Langfuse.create_trace_id(seed=f'findart:{name}:{qid}')


def load_env(path):
    """KEY=VALUE 줄로 된 파일(예: .env.langfuse)을 환경변수로 읽는다. 값은 출력하지 않는다."""
    import os
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            os.environ[k.strip()] = v.strip().strip('"\'')


def client(dry):
    if dry:
        return None
    lf = Langfuse()
    if not lf.auth_check():
        sys.exit('Langfuse 인증 실패: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST 환경변수를 확인하세요.')
    return lf


def traces(a):
    """문항마다 trace 1개: 루트(질문·답) + 생성 단계(실제 모델 입력 지문·출력·토큰). 참고 답은 올리지 않는다."""
    rows = [json.loads(l) for l in open(a.run, encoding='utf-8')]
    lf = client(a.dry)
    for r in rows:
        tid = trace_id(a.name, r['question_id'])
        if lf is None:
            continue
        meta = {'run': a.name, 'question_id': r['question_id'], 'status': r['status'], 'truncated': r['truncated'],
                'in_context': r['in_context'], 'gold_rank': r['gold_rank'],
                'sources': [{k: s[k] for k in ('source_id', 'rank', 'chunk_id', 'document_id')} for s in r['sources']]}
        with lf.start_as_current_observation(trace_context={'trace_id': tid}, name='findart-rag', as_type='span',
                                             input={'question': r['question']}, metadata=meta) as root:
            with lf.start_as_current_observation(as_type='retriever', name='bm25-context',
                                                 output={'doc_title': r['doc_title'], 'context': r['context']}):
                pass
            with lf.start_as_current_observation(as_type='generation', name='answer', model=a.model,
                                                 input={'doc_title': r['doc_title'], 'context': r['context'],
                                                        'question': r['question']},
                                                 output=r['answer'],
                                                 usage_details={'input': r['input_tokens'], 'output': r['out_tokens']},
                                                 metadata={'gen_ms': r['gen_ms']}):
                pass
            root.update(output={'answer': r['answer']})
    if lf:
        lf.flush()
    print(f'{a.name}: trace {len(rows)}개' + (' (dry)' if a.dry else ' 전송'), '예: ', rows[0]['question_id'], trace_id(a.name, rows[0]['question_id']))


def scores(a):
    """팀 score.json의 문항별 등급·coverage·grounding을 같은 trace에 점수로 단다. 보류(등급 없음)는 'pending'."""
    s = json.load(open(a.score, encoding='utf-8'))
    p, j = s['protocol'], s['judge']
    version = f"scoring v{p['scoring_version']} · key {p['key'][:12]} · judge {j.get('model')}/{j.get('revision')}"
    lf = client(a.dry)
    n = 0
    for q in s['questions']:
        tid = trace_id(a.name, q['question_id'])
        source = 'human' if q.get('human') else 'auto'
        values = {'findart_grade': q['grade'] or 'pending', 'findart_coverage': q.get('coverage') or 'pending',
                  'findart_grounding': q.get('grounding') or 'pending'}
        for name, value in values.items():
            n += 1
            if lf:
                lf.create_score(trace_id=tid, name=name, value=value, data_type='CATEGORICAL',
                                comment=f'{version} · {source}', metadata={'diagnostics': q.get('diagnostics', [])})
    if lf:
        lf.flush()
    print(f'{a.name}: 점수 {n}개' + (' (dry)' if a.dry else ' 전송'), '·', version)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('traces'); t.add_argument('--run', required=True); t.add_argument('--model', default='Qwen/Qwen3-14B-Base')
    sc = sub.add_parser('scores'); sc.add_argument('--score', required=True)
    for x in (t, sc):
        x.add_argument('--name', required=True, help='PJ_Baseline RUN_NAME (trace seed)')
        x.add_argument('--dry', action='store_true')
        x.add_argument('--env-file', help='LANGFUSE_* 값을 담은 파일 (커밋하지 않는다)')
    a = p.parse_args()
    if a.env_file:
        load_env(a.env_file)
    {'traces': traces, 'scores': scores}[a.cmd](a)
