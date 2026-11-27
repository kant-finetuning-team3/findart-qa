# FinDart QA

KANT LLM 1기 4차 프로젝트 3팀의 기업 공시 질의응답 프로젝트입니다. [FinDartBench](https://huggingface.co/datasets/davidkim205/FinDartBench)를 사용하며, 팀이 정한 모델은 `Qwen/Qwen3.5-9B` BF16입니다.

## 프로젝트 문서

- [팀 협업 규약](docs/team-rules.md)
- [레포 구조와 설계 원칙](docs/architecture.md)
- [데이터와 평가 규약](docs/evaluation.md)

첫 실험을 시작할 때는 [개인 실험과 공통 반영](docs/team-rules.md#개인-실험과-공통-반영)에서 작업 위치와 PR 절차를 확인하고, [공통 기준선과 실험 비교](docs/evaluation.md#공통-기준선과-실험-비교)에서 비교 조건을 맞춥니다.

## 초기 파일 구조

```text
.
├── .gitignore
├── README.md
├── docs/
│   ├── architecture.md
│   ├── evaluation.md
│   └── team-rules.md
├── experimentals/
│   └── .gitkeep
└── scripts/
    └── prepare_findart.py
```

GitHub에서 클론하면 위 구조를 받습니다. `data/findart/`는 [데이터 준비](#데이터-준비) 과정에서 각자 환경에 생성됩니다.

## 데이터 준비

프로젝트 루트에서 아래 명령으로 고정 리비전의 원본 JSONL을 받습니다. Python 3.10 이상에서 외부 파이썬 패키지 없이 분할할 수 있습니다.

```bash
mkdir -p data/findart
curl -fL --retry 3 \
  https://huggingface.co/datasets/davidkim205/FinDartBench/resolve/a96f39dfa204efbbee692118e7e874203b7f0019/data.jsonl \
  -o data/findart/data.jsonl
```

[수업 데이터 준비 가이드](https://app.notion.com/p/4-finance-legal-mrc-KoRAG-FinDart-42316981183880f79e70c50c319c3e90?pvs=24)의 `FinDart_test_doc_ids.json` 토글에서 숫자 배열을 복사해 `data/findart/FinDart_test_doc_ids.json`에 저장한 뒤 실행합니다.

```bash
python3 scripts/prepare_findart.py
```

| `data/findart/` 파일 | 내용 |
| --- | --- |
| `data.jsonl` | FinDart 원본 14,444문항 |
| `FinDart_test_doc_ids.json` | 수업에서 제공한 평가 후보 `doc_id` 129개 |
| `train_dev_candidates.jsonl` | 학습·개발 후보 13,145문항 |
| `final_eval_candidates.jsonl` | 최종 평가 후보 1,299문항 |
| `context_overlap.json` | 양쪽에 동일한 지문이 있는 문항 ID |

후보에서 실제 학습·개발·최종 평가 문항은 팀이 문서 단위로 고릅니다. `context_overlap.json`으로 평가 후보의 지문이 학습 자료와 겹치는지 점검합니다. RAG에 색인할 때는 공시 본문과 출처만 사용합니다.

`data/findart/`는 Git에서 제외합니다. 원본 데이터는 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)입니다.
