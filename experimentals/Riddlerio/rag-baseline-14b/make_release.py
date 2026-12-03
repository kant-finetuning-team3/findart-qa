"""PR #9(eval-init-v1)과 같은 구성의 Release 파일을 실행마다 만든다.

  python make_release.py --run-dir baseline-test200 --wandb <run id> --gpu "NVIDIA L4"
출력 (<run-dir>/release/):
  predictions.jsonl       문항별 질문·답·실제 입력 지문·생성 정보 (팀 채점기 prepare --mode rag 입력과 같은 내용)
  score.common-200.json   팀 채점기 score 결과 (team_v2/score.json 그대로)
  run_settings.json       모델·리비전·프롬프트·검색·생성 설정과 실행 ID
"""
import argparse, hashlib, json, shutil
from pathlib import Path

SETTINGS = {   # PJ_Baseline.ipynb 2번 셀 값 (실행 이름별)
    'baseline-test200': dict(model='Qwen/Qwen3-14B-Base', revision=None, thinking=False, chunk_tokens=350, retrieve_k=10,
                             system_prompt=("주어진 문서를 근거로 질문에 답하세요. 질문에 필요한 조건과 방법을 빠뜨리지 말고, "
                                            "본문의 표현을 최대한 유지하여 간결하게 답하세요. 문서에 없는 내용을 추가하지 마세요. 답만 출력하세요."),
                             user_template="문서 제목: {doc_title}\n\n본문:\n{context}\n\n질문: {question}"),
    'qwen3-14b-best-test200': dict(model='unsloth/Qwen3-14B-unsloth-bnb-4bit', revision='46105e245750aad3be7fd1d81c21cb03a0e438ed',
                                   thinking=False, chunk_tokens=700, retrieve_k=10,
                                   system_prompt=("주어진 문서를 근거로 질문에 답하세요. 질문에 필요한 조건과 방법을 빠뜨리지 말고, "
                                                  "본문의 표현을 최대한 유지하여 간결하게 답하세요. 문서에 없는 내용을 추가하지 마세요. 답만 출력하세요.\n"
                                                  "질문이 묻는 항목은 모두 답하고, 수치는 문서 숫자 그대로 단위·기간·연결/별도와 함께 쓰세요. "
                                                  "질문한 회사의 문서가 없으면 다른 회사 값을 쓰지 말고 '문서에서 확인 불가'라고 쓰세요.\n"
                                                  "예) 질문: 가나전자 2024년 연결 매출액과 전년 대비 증가액은? "
                                                  "답: 가나전자의 2024년 연결 매출액은 1,250,300백만원으로 2023년(1,108,450백만원)보다 141,850백만원 늘었습니다."),
                                   user_template="문서 제목: {doc_title}\n\n본문:\n{context}\n\n질문: {question}\n답:"),
}
sha = lambda s: hashlib.sha256(s.encode('utf-8')).hexdigest()


def main(a):
    d = Path(a.run_dir); name = d.name; cfg = SETTINGS[name]
    out = d / 'release'; out.mkdir(exist_ok=True)
    raw = {r['question_id']: r for r in map(json.loads, open(d / f'{name}.jsonl', encoding='utf-8'))}
    lines = []
    for p in map(json.loads, open(d / 'team_v2/predictions.jsonl', encoding='utf-8')):
        r = raw[p['question_id']]
        lines.append({'question_id': p['question_id'], 'question': r['question'], 'status': p['status'], 'run': name,
                      'answer': p['answer'], 'answer_sha256': sha(p['answer']),
                      'contexts': p['contexts'], 'context_sha256': sha('\n\n'.join(c['text'] for c in p['contexts'])),
                      'input_tokens': r['input_tokens'], 'generated_tokens': p['generated_tokens'],
                      'max_new_tokens': p['max_new_tokens'], 'finish_reason': p['finish_reason'],
                      'elapsed_seconds': round(r['gen_ms'] / 1000, 3)})
    (out / 'predictions.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in lines), encoding='utf-8')
    shutil.copyfile(d / a.score, out / 'score.common-200.json')
    settings = {'mode': 'rag', 'split': 'test', 'question_ids': [x['question_id'] for x in lines],
                'model': cfg['model'], 'revision': cfg['revision'], 'gpu': a.gpu, 'weight_bits': 4, 'quant_type': 'nf4',
                'batch_size': 8, 'notebook': 'experimentals/Riddlerio/rag-baseline-14b/PJ_Baseline.ipynb',
                'system_prompt': cfg['system_prompt'], 'user_template': cfg['user_template'],
                'retrieval': {'retriever': 'LangChain BM25Retriever + kiwi 형태소', 'k': cfg['retrieve_k'],
                              'chunk_tokens': cfg['chunk_tokens'], 'input_token_limit': 1792,
                              'context_order': '검색 순위대로, 한도를 넘는 청크는 건너뜀, [S#] 회사 공시종류 · 소제목 라벨'},
                'generation': {'thinking': cfg['thinking'], 'sequence_budget': 2048, 'max_new_tokens': 256,
                               'do_sample': False, 'temperature': 0.0, 'top_p': 1.0, 'top_k': 0, 'repetition_penalty': 1.0, 'seed': 42},
                'run': name, 'wandb_run': a.wandb, 'qa_ids_sha256': sha(json.dumps(sorted(raw)))}
    (out / 'run_settings.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
    for f in sorted(out.iterdir()):
        print(hashlib.sha256(f.read_bytes()).hexdigest(), f.name)


if __name__ == '__main__':
    import sys; sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(); p.add_argument('--run-dir', required=True); p.add_argument('--wandb', default=None)
    p.add_argument('--gpu', default='NVIDIA L4')
    p.add_argument('--score', default='team_v2/score.json', help='run-dir 기준 score 파일 (같은 Judge로 맞춘 비교는 team_v2_claude/score.json)')
    main(p.parse_args())
