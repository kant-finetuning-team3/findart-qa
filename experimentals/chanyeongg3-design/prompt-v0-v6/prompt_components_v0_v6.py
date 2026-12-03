# 파일 역할 · V0~V6 최종 확정 누적 프롬프트와 최고 성능 버전 기준 Leave-One-Out(LOO) Ablation 프롬프트를 조립·검증하는 모듈.
"""Finalized V0-V6 cumulative prompt builder (using locked V0 + verified train Few-shot) and LOO ablation generator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

# V5 Few-shot 모범답안 예시 출처: 반드시 train.jsonl(qid=1, source_doc_id=1001, HMM 사업보고서)에서만 추출하며,
# dev.jsonl(1,203문항)과 0건 겹침을 코드로 검증합니다.
FEW_SHOT_SOURCE_META = {
    "source_split": "train.jsonl",
    "question_id": 1,
    "source_doc_id": 1001,
    "document_id": "a03a934df545e8b17d8e27d817dafe9682d4f77d2b8789722c4a57820b9a9b81",
    "company": "HMM",
}

FEW_SHOT_BLOCK = """[답변 예시]

예시 1. 정보 추출

공시 자료: HMM의 2024년 누적 연결기준 사업부문별 매출액은 컨테이너 10,147,727백만원(86.73%), 벌크 1,337,434백만원(11.43%), 기타 215,063백만원(1.84%), 합계 11,700,224백만원(100.00%)이다.

질문: HMM의 2024년 누적 연결기준 컨테이너 부문 매출액과 비중은 얼마인가요?

답변: 10,147,727백만원(86.73%)입니다. (근거: 2024년 누적 연결기준 사업부문별 매출액 표)

예시 2. 재무 수치 계산

공시 자료: HMM의 2024년 누적 연결기준 매출액 비중은 컨테이너 86.73%, 벌크 11.43%, 기타 1.84%이다.

질문: 컨테이너 부문과 벌크 부문의 매출액 비중 차이는 몇 %p인가요?

답변: 75.30%p입니다. (계산: 86.73% - 11.43% = 75.30%p)

예시 3. 근거 부족

공시 자료: HMM의 2024년 누적 연결기준 사업부문별 매출액 합계는 11,700,224백만원이다.

질문: HMM의 2024년 누적 연결기준 영업이익은 얼마인가요?

답변: 제공된 기업공시 자료에서는 영업이익을 확인할 수 없습니다.

위 예시는 답변 방법을 설명하기 위한 것이며, 실제 질문의 근거로 사용하지 마세요."""

# 누적 구성 요소 (V0: 기존 experiment-lock.sft-baseline.json 실제 원문 고정, V1~V6: 확정 문구 그대로 누적)
COMPONENT_SPECS: dict[str, dict[str, str]] = {
    "base": {
        "technique": "Baseline",
        "added_element": "기존 Lock 기본 지시문",
        "purpose": "기본 성능 측정",
        "text": (
            "제공된 공시 지문을 근거로 한국어로 답하세요. "
            "회사, 기간, 연결·별도 기준을 확인하고 수치와 단위를 정확히 명시하세요. "
            "답을 뒷받침하는 표나 문장을 짧게 제시하세요. "
            "공시 지문으로 확인할 수 없는 부분은 확인할 수 없다고 답하세요."
        ),
    },
    "role": {
        "technique": "Role Prompting",
        "added_element": "금융 전문가 역할",
        "purpose": "금융 전문성",
        "text": "당신은 기업공시 및 재무제표 분석을 전문으로 하는 금융 질의응답 전문가입니다.",
    },
    "grounding": {
        "technique": "Grounding",
        "added_element": "공시 근거 제한",
        "purpose": "환각 감소",
        "text": (
            "[근거 사용 규칙]\n"
            "- 제공된 기업공시 자료에 근거하여 답변하세요.\n"
            "- 자료에 없는 정보를 추측하거나 생성하지 마세요.\n"
            "- 답변에 필요한 근거가 부족하면 확인할 수 없다고 답변하세요."
        ),
    },
    "constraint": {
        "technique": "Constraint Prompting",
        "added_element": "숫자·단위·기간 정확성 제약",
        "purpose": "숫자·단위·기간 정확성",
        "text": (
            "[금융 답변 규칙]\n"
            "- 질문에서 요구하는 기업, 회계연도, 기간 및 범위를 정확히 구분하세요.\n"
            "- 재무 수치와 단위를 정확하게 표현하세요.\n"
            "- 원, 천원, 백만원, 억원 등의 단위를 혼동하지 마세요.\n"
            "- 연결재무제표와 별도재무제표를 구분하세요.\n"
            "- 질문에서 요구하는 모든 항목에 빠짐없이 답변하세요."
        ),
    },
    "step_by_step": {
        "technique": "Step-by-step",
        "added_element": "단계적 문제 해결 절차",
        "purpose": "재무 계산 정확성",
        "text": (
            "[문제 해결 절차]\n"
            "1. 질문에서 요구하는 정보를 파악하세요.\n"
            "2. 기업공시 자료에서 관련 근거를 찾으세요.\n"
            "3. 필요한 재무 수치와 단위를 확인하세요.\n"
            "4. 계산이 필요한 경우 적절한 계산식을 적용하세요.\n"
            "5. 계산 결과를 질문에서 요구하는 단위로 변환하세요.\n"
            "6. 질문에 대한 정확하고 간결한 최종 답변을 작성하세요."
        ),
    },
    "few_shot": {
        "technique": "Few-shot",
        "added_element": "모범답안 예시 (Train 검증 3종)",
        "purpose": "답변 방식 개선",
        "text": FEW_SHOT_BLOCK,
    },
    "self_verification": {
        "technique": "Self-verification",
        "added_element": "자체 검증",
        "purpose": "최종 답변 오류 감소",
        "text": (
            "[최종 답변 검증]\n"
            "답변을 출력하기 전에 다음 항목을 자체적으로 검증하세요.\n"
            "1. 숫자: 공시 자료의 수치 및 계산 결과가 정확한가?\n"
            "2. 단위: 재무 수치의 단위와 단위 변환이 정확한가?\n"
            "3. 기간 및 범위: 질문에서 요구하는 기간과 재무제표 범위가 일치하는가?\n"
            "4. 사실성: 공시 자료에 없는 정보를 생성하지 않았는가?\n"
            "5. 완전성: 질문에서 요구하는 모든 항목에 답변했는가?\n"
            "오류가 발견되면 수정한 후 최종 답변을 출력하세요.\n"
            "자체 검증 과정은 출력하지 말고 최종 답변만 제공하세요."
        ),
    },
}

CUMULATIVE_ORDER: tuple[tuple[str, str], ...] = (
    ("V0", "base"),
    ("V1", "role"),
    ("V2", "grounding"),
    ("V3", "constraint"),
    ("V4", "step_by_step"),
    ("V5", "few_shot"),
    ("V6", "self_verification"),
)

USER_FORMAT = "질문\n{question}\n\n공시 지문\n{context}"


@dataclass(frozen=True)
class PromptVersionSpec:
    version_id: str
    experiment_type: str  # "cumulative" | "ablation"
    parent_version: str | None
    technique: str
    added_element: str
    removed_element: str | None
    purpose: str
    components: tuple[str, ...]
    system_prompt: str
    user_format: str
    prompt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "experiment_type": self.experiment_type,
            "parent_version": self.parent_version,
            "technique": self.technique,
            "added_element": self.added_element,
            "removed_element": self.removed_element,
            "purpose": self.purpose,
            "components": list(self.components),
            "system_prompt": self.system_prompt,
            "system_prompt_chars": len(self.system_prompt),
            "user_format": self.user_format,
            "prompt_sha256": self.prompt_sha256,
        }


def assemble_system_prompt(component_keys: tuple[str, ...]) -> str:
    """Role을 맨 앞에 배치하고 나머지 누적 규칙을 순서대로 결합합니다."""
    ordered_keys = list(component_keys)
    if "role" in ordered_keys and ordered_keys[0] != "role":
        ordered_keys.remove("role")
        ordered_keys.insert(0, "role")
    return "\n\n".join(COMPONENT_SPECS[key]["text"] for key in ordered_keys)


def _hash_prompt(system_prompt: str, user_format: str) -> str:
    payload = json.dumps({"system": system_prompt, "user_format": user_format}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_cumulative_versions() -> dict[str, PromptVersionSpec]:
    """V0 ~ V6 누적 프롬프트 사전을 생성합니다."""
    versions: dict[str, PromptVersionSpec] = {}
    accumulated: list[str] = []
    prev_ver: str | None = None

    for ver_id, comp_key in CUMULATIVE_ORDER:
        accumulated.append(comp_key)
        comp_tuple = tuple(accumulated)
        spec = COMPONENT_SPECS[comp_key]
        sys_prompt = assemble_system_prompt(comp_tuple)
        versions[ver_id] = PromptVersionSpec(
            version_id=ver_id,
            experiment_type="cumulative",
            parent_version=prev_ver,
            technique=spec["technique"],
            added_element=spec["added_element"],
            removed_element=None,
            purpose=spec["purpose"],
            components=comp_tuple,
            system_prompt=sys_prompt,
            user_format=USER_FORMAT,
            prompt_sha256=_hash_prompt(sys_prompt, USER_FORMAT),
        )
        prev_ver = ver_id
    return versions


def build_ablation_versions(base_version_id: str) -> dict[str, PromptVersionSpec]:
    """최고 성능 버전(V*)에서 base를 제외한 각 구성 요소를 1개씩 제거한 LOO Ablation 세트를 생성합니다."""
    cumulative = build_cumulative_versions()
    if base_version_id not in cumulative:
        raise ValueError(f"알 수 없는 버전입니다: {base_version_id} (가능: {list(cumulative)})")

    winner = cumulative[base_version_id]
    removable = [k for k in winner.components if k != "base"]
    if not removable:
        raise ValueError(f"{base_version_id}에는 제거할 추가 구성 요소가 없습니다.")

    ablations: dict[str, PromptVersionSpec] = {}
    for drop_key in removable:
        remaining = tuple(k for k in winner.components if k != drop_key)
        spec = COMPONENT_SPECS[drop_key]
        vid = f"{base_version_id}_no_{drop_key}"
        sys_prompt = assemble_system_prompt(remaining)
        ablations[vid] = PromptVersionSpec(
            version_id=vid,
            experiment_type="ablation",
            parent_version=base_version_id,
            technique=f"-{spec['technique']}",
            added_element="-",
            removed_element=spec["added_element"],
            purpose=f"{base_version_id}에서 '{spec['added_element']}' 제거 시 성능 하락(기여도) 측정",
            components=remaining,
            system_prompt=sys_prompt,
            user_format=USER_FORMAT,
            prompt_sha256=_hash_prompt(sys_prompt, USER_FORMAT),
        )
    return ablations


def verify_few_shot_no_dev_leakage(dev_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """V5 Few-shot 예시(train.jsonl qid=1)가 Dev 문항/문서와 0건 겹침인지 검증합니다."""
    dev_qids = {int(r["question_id"]) for r in dev_rows}
    dev_src_docs = {int(r["source_doc_id"]) for r in dev_rows}
    dev_doc_ids = {d for r in dev_rows for d in r.get("expected_document_ids", [])}

    qid_leak = FEW_SHOT_SOURCE_META["question_id"] in dev_qids
    src_leak = FEW_SHOT_SOURCE_META["source_doc_id"] in dev_src_docs
    doc_leak = FEW_SHOT_SOURCE_META["document_id"] in dev_doc_ids

    if qid_leak or src_leak or doc_leak:
        raise ValueError(
            f"V5 Few-shot 예시가 Dev 데이터와 겹칩니다! "
            f"(qid_leak={qid_leak}, src_leak={src_leak}, doc_leak={doc_leak})"
        )
    return {
        "few_shot_source": FEW_SHOT_SOURCE_META,
        "dev_rows_checked": len(dev_rows),
        "zero_leakage_verified": True,
    }
