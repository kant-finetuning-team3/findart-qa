# 회사명 보정과 멀티턴 RAG 실험

## 실험 설계

가설은 발행사 목록에 충분히 가까운 단독 후보가 있으면 첫 질문의 오타에도 출처를 찾을 수 있다는 것이다. 두 실행은 같은 문서 색인·검색기·Luna 질의 계획·로컬 Qwen 답변 생성을 사용한다. `history-only`는 이전에 선택된 회사가 있을 때 오타 추정을 허용한다. `catalog-first-turn`은 첫 질문에서도 발행사 후보를 평가한다. 추정은 사용자 확인과 별개로 기록한다.

실행 전에 [공통 Dev 6문항](dev-ids.json)과 [별도 대화 14턴](dialogues.json), [턴별 판정 기준](expectations.json), [설정](config.yaml)을 고정했다. Dev는 해운·전자·자동차 수치, 공시 유형을 주제로 쓴 질문, 공장 약어를 포함한다. 공통 채점기에는 원문 그대로 넣는다. 대화는 처음 보는 오타, 한글 오타, 종목코드, 표 재표시, 사용자 확인·정정, 모호하거나 미등록인 표기, 정확한 출처 요구, 다른 대화와의 격리를 검증한다. 각 턴에서 동작·회사·조건 표시·근거·지정 사실을 모두 충족해야 통과한다. 검색 범위는 공통 공시 본문 전체다. Test 질문·정답은 실험에 사용하지 않는다.

원본 설계의 회사명 가정과 상태 필드는 [설계 문서](../rag_retrieval_design/design.md)에 있다. 이 실험은 첫 질문에 관한 대조군과 후보 동작을 실제 모델로 비교한다.

## 검색과 대화 상태

1. 공통 전처리 산출물에서 SQLite 카탈로그를 만든다. `source`는 본문 해시·원본 ID·발행사·공시 유형을, `labeled_code`는 본문에서 회사코드 등으로 명시된 6자리 값과 출처를 연결한다. `body_term`에는 공장명 등 본문 약어를 둔다. 여러 발행사에 걸친 코드는 확인 대상으로 남긴다.
2. 카탈로그의 발행사명 전체에 대해 편집 유사도를 구한다. 인접 영문 키 치환 비용은 0.45다. 1위 점수 0.65 이상, 2위와의 차이 0.15 이상인 후보를 검토한다. 명시한 발행사와 등록 코드가 충돌하거나 미등록 이름의 공시만 요구하면 확인 질문으로 보낸다.
3. 검색이 필요한 턴에는 OpenAI Responses API의 `gpt-6-luna`가 `medium` 추론으로 후보를 검토하고 독립 검색 질의를 작성한다. 원문, 카탈로그 후보, 같은 스레드에서 이어갈 직전 주제만 보낸다. 중간 추론문·정답표 없이도 최종 모델이 쓸 회사, 가정 이유, 사용자 확인 여부를 보존한다.
4. 공시 문장을 8줄씩 4줄 간격으로 색인하고 한국어 2글자 조각·단어를 BM25로 검색한다. 상위 5개 부모 지문을 기록하고 최대 2개에서 각각 1,600자 이내의 실제 근거를 보낸다. 표가 걸리면 머리글과 단위를 포함한다. 기간별 매출 비중은 같은 표의 해당 열에서 부문 행과 합계 행을 찾았을 때 계산식을 함께 보낸다.
5. 답변은 로컬 Ollama의 `qwen3:14b`가 생성한다. 회사 추정 표시가 빠지면 전달 계층이 원표기와 가정을 한 줄 덧붙인다. 같은 스레드에서 단순 재표시는 직전 답과 근거를 재사용한다. 새 기간·회사에는 다시 검색하며, 확인받은 회사는 해당 대화에만 반영한다. 실행 세션의 메모리에 스레드 상태를 보관하고 종료 후에는 기록한 입력 순서로 재생할 수 있다.

## 재현 방법

저장소 루트에서 Python 3.10 이상을 사용한다. OpenAI Platform 키를 실행 환경의 `OPENAI_API_KEY`로 제공하고 로컬 Ollama 서버를 기동한다. 실행 ID는 `issuer-dev-v1-history-only`와 `issuer-dev-v1-catalog-first-turn`이다.

```bash
EXP=experimentals/u_10o0o/rag_company_resolution
python3 scripts/prepare_findart.py
ollama pull qwen3:14b
python3 "$EXP/run.py"
python3 "$EXP/check_dialogues.py"
python3 "$EXP/evaluate_dev.py"
```

기본 출력은 Git에서 제외한 `data/experiments/issuer-dev-v1/`에 있다. `catalog.sqlite3`에서 회사·코드·유형의 출처를 조회할 수 있다. 각 `*-dev.jsonl`과 `*-dialogues.jsonl`에는 질문·검색 질의·회사 해석·실제 발췌·답변·모델 호출 식별자가 순서대로 들어 있다. `dialogue-scores.json`은 턴별 조건, `dev-comparison.json`은 공식 채점 규약의 쌍별 비교다. 두 실행은 동일한 모델·프롬프트·입력의 호출을 캐시로 공유한다.

별도 대화는 [대화 파일](dialogues.json)처럼 `thread`와 `question`이 있는 JSON 배열로 만든다. 아래 명령은 지정한 파일을 후보 정책으로 실행한다.

```bash
python3 "$EXP/run.py" --track dialogues --arm catalog-first-turn --dialogues my-dialogues.json --out data/experiments/my-dialogue
```

[공통 채점 규약](../../../docs/judge.md)의 원문 결합·사실별 판정·숫자와 단위·인용 검증을 사용한다. 채점은 공통 프롬프트와 실제 입력 패킷으로 로컬 Qwen에 별도로 요청한다. 형식·인용 검사가 실패하면 한 번 다시 요청하고, 계속 실패한 문항은 분모에 보류로 남긴다. 생성과 자동 채점에 같은 가중치를 사용한 소규모 Dev 결과다.
