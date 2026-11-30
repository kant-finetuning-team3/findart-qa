# 학습 데이터 불러오기

## 실행 방법

Colab에서 `colab_start.ipynb`를 열고 위에서부터 실행합니다. GitHub 탭에서 `kant-finetuning-team3/findart-qa`, 브랜치 `Ridderio_experiment`를 고르면 바로 열 수 있습니다.

1. 레포가 비공개이므로 Colab 보안 비밀에 `GITHUB_TOKEN`(Contents 권한 fine-grained PAT)을 등록한 뒤 `/content/findart-qa`에 복제합니다.
2. `scripts/prepare_findart.py`로 FinDartBench 원본을 받아 검증하고 `data/prepared/`를 만듭니다.
3. `datasets`로 학습·개발 후보, 평가 후보, RAG 문서를 불러옵니다.

## 결과

| 자료 | 개수 |
| --- | --- |
| 학습·개발 후보 | 12,016문항 |
| 평가 후보 | 1,299문항 |
| RAG 문서 | 905개 |

## 다음 단계

- 학습·개발 후보를 공시 문서 단위로 학습과 개발로 나눕니다. ([데이터와 평가 규약](../../../docs/evaluation.md#데이터-분할과-근거))
- `reference_answers` 중 SFT 타깃으로 쓸 답변을 정합니다.
