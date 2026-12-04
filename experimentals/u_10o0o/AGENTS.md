# experimentals/u_10o0o/AGENTS.md

루트 [`AGENTS.md`](../../AGENTS.md)를 상속하며, `experimentals/u_10o0o/` 작업 시 아래 추가 제약을 적용한다.

## 아카이브 보관 원칙
- `experimentals/u_10o0o/archive/`(`sft_v2`, `sft_v3` 등 완료 실험)와 `data/experiments/sft_p0_v2/`, `data/experiments/sft_p0_v3_teacher11/`은 재현 증빙용 이력이므로 임의 삭제하지 않는다.

## 활성 트랙 & 검증 명령
- SFT 차기 파이프라인 (`sft/pipeline/`): `python3 -m unittest discover -s experimentals/u_10o0o/sft/pipeline/tests -v`
- Judge Calibration (`judge_calibration/`): `python3 -m unittest discover -s experimentals/u_10o0o/judge_calibration/tests -v`
- RAG 회사·표 해석 (`rag/company_resolution/`): `python3 -m unittest discover -s experimentals/u_10o0o/rag/company_resolution/tests -v`
- 개인 실험 산출물은 반드시 `data/experiments/u_10o0o/<run_id>/` 아래에만 저장한다.
