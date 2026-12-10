# 레퍼런스와 적용한 범위

자료를 읽으며 선택한 동작과 이 프로젝트에서 직접 확인한 결과를 연결한다. 팀 자료는 조사 당시의 공통 커밋 `b7d574a12d945480cddb1ebf9613cd40f65c13b4`을 가리킨다. 당시 토큰 측정 모델은 Qwen3.5-9B였다. 현재 팀 기본 모델은 Qwen3-14B이고, 개인 Dev·동결한 Test 및 자동 판정 후 예외 검토 규약은 PR 기준 브랜치를 따른다. [현재 README](../../../../README.md) · [현재 평가 규약](../../../../docs/evaluation.md)

## FinDart 데이터와 팀 기준

| 자료 | 설계에 사용한 부분 |
|---|---|
| FinDartBench 데이터 고정본과 제작진 기술 보고서 | 공개 QA·공시 본문·출처 필드의 기원, 제목·표 구조가 원문 전처리에서 갖는 의미. 이 기록의 통계는 고정본을 팀 방식으로 가공해 직접 계산했다. [데이터 리비전](https://huggingface.co/datasets/davidkim205/FinDartBench/tree/a96f39dfa204efbbee692118e7e874203b7f0019) · [기술 보고서 §3.1](https://davidkim205.github.io/findartbench.html) |
| 팀 README와 데이터 준비 스크립트 | 고정 SHA-256, 본문 해시, 여러 출처의 보존, Train/Dev·최종 평가의 동일 본문 배제, 조사 당시의 Qwen 모델. [README](https://github.com/kant-finetuning-team3/findart-qa/blob/b7d574a12d945480cddb1ebf9613cd40f65c13b4/README.md) · [준비 스크립트](https://github.com/kant-finetuning-team3/findart-qa/blob/b7d574a12d945480cddb1ebf9613cd40f65c13b4/scripts/prepare_findart.py) |
| 팀 구조·평가·협업 문서 | API와 배치에서 공통 그래프 사용, 표 머리글·기간·단위와 실제 입력 보존, 동일 입력으로 Base/SFT 비교. 실행 전문은 로컬에 보존하고 팀 공유와 채택은 별도 절차를 따른다. [구조](https://github.com/kant-finetuning-team3/findart-qa/blob/b7d574a12d945480cddb1ebf9613cd40f65c13b4/docs/architecture.md) · [평가](https://github.com/kant-finetuning-team3/findart-qa/blob/b7d574a12d945480cddb1ebf9613cd40f65c13b4/docs/evaluation.md) · [협업](https://github.com/kant-finetuning-team3/findart-qa/blob/b7d574a12d945480cddb1ebf9613cd40f65c13b4/docs/team-rules.md) |
| 확인에 사용한 개별 원문 | HMM 매출 표와 각주, 유형명이 질문 주제인 LG 문항, 동일 숫자 출처의 기아 두 본문. 웹 뷰어의 행 번호는 0부터 시작하며 팀의 질문 ID·원문 줄 번호와 다르다. [HMM](https://huggingface.co/datasets/davidkim205/FinDartBench/viewer/default/train?row=34) · [공시일 질문](https://huggingface.co/datasets/davidkim205/FinDartBench/viewer/default/train?row=926) · [기아 원재료](https://huggingface.co/datasets/davidkim205/FinDartBench/viewer/default/train?row=6187) · [기아 매출](https://huggingface.co/datasets/davidkim205/FinDartBench/viewer/default/train?row=6213) |
| Qwen3.5-9B 토크나이저 | 본문 전체와 수동 발췌 토큰 수를 같은 모델·리비전으로 비교했다. [토크나이저 파일](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/tokenizer.json) |

FinDart 원문과 발췌의 출처는 위 FinDartBench다. 데이터셋 라이선스는 CC BY-NC 4.0이다. [데이터 카드](https://huggingface.co/datasets/davidkim205/FinDartBench) · [라이선스](https://creativecommons.org/licenses/by-nc/4.0/)

## 검색·멀티턴·근거 판정 레퍼런스

| 자료 | 가져온 아이디어와 적용 범위 |
|---|---|
| Microsoft Azure Search OpenAI Demo | 대화 질문을 검색어로 재작성하고 근거를 가져와 최종 답을 생성하는 흐름. FinDart에서 어느 턴의 앞단 호출을 생략할지는 Dev의 별도 실험이다. [공식 예제](https://github.com/Azure-Samples/azure-search-openai-demo/blob/main/docs/customization.md) |
| LangChain `create_history_aware_retriever` | 대화 이력이 없으면 바로 검색하고 이력이 있으면 재작성하는 참조 패턴. 우리 설계는 질문 생략 여부와 이미 확정한 조건까지 고려한다. [공식 API 문서](https://reference.langchain.com/python/langchain-classic/chains/history_aware_retriever/create_history_aware_retriever) |
| LangGraph 워크플로·지속성 | 단계와 중단 조건을 코드로 표현하고 스레드별 상태를 이어가는 방식. 확정 조건·출처·근거 위치의 구체적 필드는 이 설계의 제안이다. [워크플로](https://docs.langchain.com/oss/python/langgraph/workflows-agents) · [상태 저장](https://docs.langchain.com/oss/python/langgraph/persistence) |
| LlamaIndex 메타데이터 자동 검색 예제 | 자연어에서 만든 필터의 값·형태가 실제 데이터와 어긋날 수 있음을 보여 주는 예제. FinDart에서 필터의 안전성을 판단한 직접 근거는 12,016문항 검사다. [공식 예제](https://developers.llamaindex.ai/python/framework/integrations/vector_stores/pinecone_auto_retriever/) |
| FinQA / TableRAG | 금융 질문에서 표 행과 본문을 함께 찾고 계산 근거를 보관하는 방법, 큰 표에서 질의에 필요한 스키마·셀을 골라 입력을 줄이는 방법을 참고했다. 이 논문들의 정확도·절감률을 FinDart 성능으로 옮기지 않는다. [FinQA](https://aclanthology.org/2021.emnlp-main.300v2.pdf#page=5) · [TableRAG](https://arxiv.org/abs/2410.04739) |
| Sufficient Context | 검색된 문맥으로 실제 답할 수 있는지 평가하고 답변 보류를 검토하는 근거. 금융 표의 기간·단위·분모 점검과 중단 기준은 프로젝트에서 검증할 부분이다. [연구 논문](https://research.google/pubs/sufficient-context-a-new-lens-on-retrieval-augmented-generation-systems-2/) |
| SQLite FTS5 / Microsoft 하이브리드 검색 | 키워드 전문 검색과 키워드·벡터 후보 병합의 구현 참고 자료. 한국어 토큰화와 이 색인에서의 효과는 별도 측정 대상이다. [FTS5](https://www.sqlite.org/fts5.html) · [하이브리드 검색](https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview) |

MultiHiertt는 금융보고서의 계층형 행·열 머리글과 표 밖의 설명을 함께 찾아야 하는 문항에 근거를 표시한다. 구조 보강 실험에서는 LG전자 H&A 상위 행과 금액·비율 하위 열을 각각 원문 위치에 연결하는 비교 사례로 적용했다. ConvFinQA는 금융 대화에서 앞 턴과 이어지는 수치 추론을 평가한다. 우리 실험에는 회사나 기간이 바뀔 때 무엇을 보존하고 무엇을 다시 찾아야 하는지 검사하는 사례를 사용했다. [MultiHiertt](https://aclanthology.org/2022.acl-long.454/) · [ConvFinQA](https://aclanthology.org/2022.emnlp-main.421/)

실제 데이터로 확인한 수치와 재실행 결과는 [측정 기록](measurements.md)과 [구조 보강 결과](../rag_company_resolution/report.md), 설계 선택의 배경은 [의사결정 기록](decision-history.md)에 있다.
