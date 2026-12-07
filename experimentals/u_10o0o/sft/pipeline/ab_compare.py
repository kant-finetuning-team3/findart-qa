"""P0 공식 기준선과 현행 SFT 기준선(c5) 대비 후보 모델의 유지율·오류 보강률 A/B 대시보드를 생성한다."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import DEFAULT_CONFIG_DIR, load, load_policy, require, save_new  # noqa: E402

GRADE_RANK = {"미흡": 0, "부분 충족": 1, "완전 충족": 2}
TARGETED_ERRORS = (
    "대상·계정 혼동",
    "대상 행 누락",
    "근거 한계 처리 오류",
    "지문 밖 주장",
    "단위·환산 오류",
)


def make_blind_ab_chunks(
    *,
    incumbent_packet_path: Path,
    candidate_packet_path: Path,
    incumbent_name: str,
    candidate_name: str,
    out_dir: Path,
    seed: int = 20261205,
    chunk_size: int = 10,
) -> dict[str, Any]:
    """현행 기준선과 후보 패킷을 문항별 무작위 좌우 배치해 동일 배치 쌍대 블라인드 청크를 만든다."""
    allowed_errors = list(load_policy(DEFAULT_CONFIG_DIR)["errors"])
    inc_packet = load(incumbent_packet_path)
    cand_packet = load(candidate_packet_path)

    inc_by_qid = {int(c["question_id"]): c for c in inc_packet["cases"]}
    cand_by_qid = {int(c["question_id"]): c for c in cand_packet["cases"]}
    require(
        set(inc_by_qid) == set(cand_by_qid) and bool(inc_by_qid),
        "기준선 패킷과 후보 패킷의 question_id 집합이 일치하지 않습니다.",
    )

    rng = random.Random(seed)
    blind_map: dict[str, dict[str, dict[str, str]]] = {}
    items: list[dict[str, Any]] = []
    for qid in sorted(cand_by_qid):
        inc_case = inc_by_qid[qid]
        cand_case = cand_by_qid[qid]
        require(
            inc_case["task"]["question"] == cand_case["task"]["question"],
            f"문항 {qid}의 질문 텍스트가 일치하지 않습니다.",
        )
        if rng.random() < 0.5:
            left_name, left_case = candidate_name, cand_case
            right_name, right_case = incumbent_name, inc_case
        else:
            left_name, left_case = incumbent_name, inc_case
            right_name, right_case = candidate_name, cand_case

        blind_map[str(qid)] = {
            "cand_1": {"model": left_name, "request_id": left_case["request_id"]},
            "cand_2": {"model": right_name, "request_id": right_case["request_id"]},
        }
        items.append(
            {
                "question_id": qid,
                "question": cand_case["task"]["question"],
                "key": cand_case["task"]["key"],
                "gold_evidence": cand_case["task"]["gold_evidence"],
                "contexts": cand_case["task"]["contexts"],
                "allowed_errors": allowed_errors,
                "cand_1_answer": left_case["task"]["answer"],
                "cand_2_answer": right_case["task"]["answer"],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_new(out_dir / "blind_map.json", blind_map)
    num_chunks = (len(items) + chunk_size - 1) // chunk_size
    for idx in range(num_chunks):
        chunk = items[idx * chunk_size : (idx + 1) * chunk_size]
        (out_dir / f"chunk_{idx:02d}.json").write_text(
            json.dumps(chunk, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    return {
        "total_items": len(items),
        "chunks": num_chunks,
        "incumbent": incumbent_name,
        "candidate": candidate_name,
        "out_dir": str(out_dir),
    }


def unblind_ab_outputs(
    *,
    blind_dir: Path,
    packet_paths: dict[str, Path],
    prompt_path: Path,
    out_judge_paths: dict[str, Path],
    judge_model: str = "antigravity-blind-pure-llm-subagent",
    judge_revision: str = "pure-judge-v1-6anchors",
) -> dict[str, int]:
    """블라인드 채점 출력(out_*.json)을 blind_map.json으로 역매핑해 모델별 judge JSON을 저장한다."""
    blind_map = load(blind_dir / "blind_map.json")
    prompt_sha = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
    judge_meta = {
        "model": judge_model,
        "revision": judge_revision,
        "judge_mode": "pure_llm",
        "prompt_sha256": prompt_sha,
    }

    rows_by_model: dict[str, dict[int, dict[str, Any]]] = {
        name: {} for name in packet_paths
    }
    out_files = sorted(blind_dir.glob("out_*.json"))
    require(bool(out_files), f"블라인드 출력 파일이 없습니다: {blind_dir}")
    for fp in out_files:
        for item in load(fp):
            qid = int(item["question_id"])
            mapping = blind_map[str(qid)]
            for side in ("cand_1", "cand_2"):
                info = mapping[side]
                model_name = info["model"]
                if model_name in rows_by_model:
                    rows_by_model[model_name][qid] = {
                        "question_id": qid,
                        "request_id": info["request_id"],
                        "result": item[side],
                    }

    counts: dict[str, int] = {}
    for name, packet_path in packet_paths.items():
        packet = load(packet_path)
        ordered_qids = [int(c["question_id"]) for c in packet["cases"]]
        require(
            len(rows_by_model[name]) == len(ordered_qids),
            f"{name} 역매핑 문항 수 불일치: {len(rows_by_model[name])} != {len(ordered_qids)}",
        )
        out_obj = {
            "protocol": packet["protocol"],
            "judge": judge_meta,
            "rows": [rows_by_model[name][qid] for qid in ordered_qids],
        }
        save_new(out_judge_paths[name], out_obj)
        counts[name] = len(ordered_qids)
    return counts


def _index_score(score_obj: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(q["question_id"]): q for q in score_obj["questions"]}


def _summarize_model(
    by_qid: dict[int, dict[str, Any]],
    *,
    diag54: set[int] | None = None,
    gen66: set[int] | None = None,
    ctx_lens: dict[int, int] | None = None,
) -> dict[str, Any]:
    total = len(by_qid)
    grades = Counter(q["grade"] for q in by_qid.values())
    errors = Counter(
        err for q in by_qid.values() for err in (q.get("auto", {}).get("errors") or [])
    )
    hall = sum(
        1
        for q in by_qid.values()
        if "실제 지문 밖 주장" in (q.get("diagnostics") or [])
    )
    len_trunc = sum(
        1
        for q in by_qid.values()
        if (q.get("generation") or {}).get("finish_reason") not in (None, "stop")
    )
    summary: dict[str, Any] = {
        "total": total,
        "fully_met": grades["완전 충족"],
        "partly_met": grades["부분 충족"],
        "insufficient": grades["미흡"],
        "pending": grades.get(None, 0),
        "full_rate": round(grades["완전 충족"] / total * 100, 1) if total else 0.0,
        "hallucination_diag": hall,
        "length_trunc": len_trunc,
        "errors": dict(errors),
        "targeted_error_sum": sum(errors.get(tag, 0) for tag in TARGETED_ERRORS),
    }
    if diag54 is not None and gen66 is not None:
        d_ok = sum(
            1 for qid in diag54 if qid in by_qid and by_qid[qid]["grade"] == "완전 충족"
        )
        g_ok = sum(
            1 for qid in gen66 if qid in by_qid and by_qid[qid]["grade"] == "완전 충족"
        )
        summary["diag54"] = {
            "ok": d_ok,
            "n": len(diag54),
            "rate": round(d_ok / max(len(diag54), 1) * 100, 1),
        }
        summary["gen66"] = {
            "ok": g_ok,
            "n": len(gen66),
            "rate": round(g_ok / max(len(gen66), 1) * 100, 1),
        }
    if ctx_lens:
        buckets: dict[str, dict[str, Any]] = {}
        for label, lo, hi in (
            ("<3k", 0, 3000),
            ("3k-6k", 3000, 6000),
            ("6k+", 6000, 10**9),
        ):
            qids = [qid for qid in by_qid if lo <= ctx_lens.get(qid, 0) < hi]
            ok = sum(1 for qid in qids if by_qid[qid]["grade"] == "완전 충족")
            buckets[label] = {
                "ok": ok,
                "n": len(qids),
                "rate": round(ok / len(qids) * 100, 1) if qids else None,
            }
        summary["ctx_buckets"] = buckets
    return summary


def compute_pair_retention_fix(
    base_by_qid: dict[int, dict[str, Any]],
    cand_by_qid: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """기준 모델 대비 후보 모델의 기정답 유지율(Retention), 오류 보강률(Fix Rate), 3단계 전이를 산출한다."""
    qids = sorted(set(base_by_qid) & set(cand_by_qid))
    require(
        len(qids) == len(base_by_qid) == len(cand_by_qid),
        "비교 문항 집합이 일치하지 않습니다.",
    )

    base_pass = [q for q in qids if base_by_qid[q]["grade"] == "완전 충족"]
    base_fail = [q for q in qids if base_by_qid[q]["grade"] != "완전 충족"]

    retained = [q for q in base_pass if cand_by_qid[q]["grade"] == "완전 충족"]
    dropped = [q for q in base_pass if cand_by_qid[q]["grade"] != "완전 충족"]
    fixed = [q for q in base_fail if cand_by_qid[q]["grade"] == "완전 충족"]
    still_fail = [q for q in base_fail if cand_by_qid[q]["grade"] != "완전 충족"]

    imp = same = reg = pend = 0
    transitions: list[dict[str, Any]] = []
    for q in qids:
        g0 = base_by_qid[q]["grade"]
        g1 = cand_by_qid[q]["grade"]
        if g0 not in GRADE_RANK or g1 not in GRADE_RANK:
            pend += 1
            continue
        if GRADE_RANK[g1] > GRADE_RANK[g0]:
            imp += 1
            direction = "improved"
        elif GRADE_RANK[g1] < GRADE_RANK[g0]:
            reg += 1
            direction = "regressed"
        else:
            same += 1
            direction = "unchanged"
        if g0 != g1:
            transitions.append(
                {
                    "question_id": q,
                    "direction": direction,
                    "base_grade": g0,
                    "cand_grade": g1,
                    "base_errors": base_by_qid[q].get("auto", {}).get("errors", []),
                    "cand_errors": cand_by_qid[q].get("auto", {}).get("errors", []),
                    "cand_reason": (
                        cand_by_qid[q]
                        .get("auto", {})
                        .get("detail", {})
                        .get("reason", "")
                    ),
                }
            )

    return {
        "total": len(qids),
        "base_pass_count": len(base_pass),
        "base_fail_count": len(base_fail),
        "retained_count": len(retained),
        "retention_rate": round(len(retained) / len(base_pass) * 100, 1)
        if base_pass
        else 100.0,
        "dropped_ids": dropped,
        "fixed_ids": fixed,
        "fix_rate": round(len(fixed) / len(base_fail) * 100, 1) if base_fail else 0.0,
        "still_fail_count": len(still_fail),
        "net_full_gain": len(fixed) - len(dropped),
        "three_level": {
            "improved": imp,
            "unchanged": same,
            "regressed": reg,
            "pending": pend,
        },
        "changed_items": transitions,
    }


WATCH_QIDS: tuple[int, ...] = (11032, 11741, 10696, 13822)


def evaluate_promotion_gates(
    *,
    p0_summary: dict[str, Any],
    inc_summary: dict[str, Any],
    cand_summary: dict[str, Any],
    vs_incumbent: dict[str, Any],
    dev2_gate_passed: bool | None = None,
    min_net_gain: int = 2,
    max_dropped: int = 4,
    min_retention_rate: float | None = None,
    require_targeted_reduction: bool = True,
) -> dict[str, Any]:
    """승격 게이트(순이득·유지율/gen66·표적 오류 감소·선택 Dev-2)를 자동 판정한다."""
    g1_net = vs_incumbent["net_full_gain"] >= min_net_gain
    gen66_ok = True
    if "gen66" in cand_summary and "gen66" in p0_summary:
        gen66_ok = cand_summary["gen66"]["ok"] >= p0_summary["gen66"]["ok"]
    ret_ok = (
        vs_incumbent["retention_rate"] >= min_retention_rate
        if min_retention_rate is not None
        else len(vs_incumbent["dropped_ids"]) <= max_dropped
    )
    g2_retain = ret_ok and gen66_ok
    g3_target = cand_summary["targeted_error_sum"] < inc_summary["targeted_error_sum"]
    g4_dev2 = dev2_gate_passed

    core_pass = (
        g1_net and g2_retain and (g3_target if require_targeted_reduction else True)
    )
    overall = core_pass and (g4_dev2 is not False)
    ret_rule = (
        f">= {min_retention_rate}%"
        if min_retention_rate is not None
        else f"이탈 {len(vs_incumbent['dropped_ids'])}건 <= {max_dropped}"
    )
    return {
        "G1_net_gain_vs_c5": {
            "pass": g1_net,
            "detail": f"순이득 {vs_incumbent['net_full_gain']:+d} (기준 >= +{min_net_gain})",
        },
        "G2_retention_and_gen66": {
            "pass": g2_retain,
            "detail": f"유지율 {vs_incumbent['retention_rate']}% ({ret_rule}), gen66>=P0={gen66_ok}",
        },
        "G3_targeted_errors_reduced": {
            "pass": g3_target,
            "detail": f"표적 5대 오류 합계 {inc_summary['targeted_error_sum']} -> {cand_summary['targeted_error_sum']}",
        },
        "G4_dev2_holdout": {
            "pass": g4_dev2,
            "detail": "미실행(Dev-1 우승 후보 선별 후 확인)"
            if g4_dev2 is None
            else ("통과" if g4_dev2 else "미달"),
        },
        "verdict": "PROMOTE" if overall else "HOLD",
    }


def _summarize_watch_qids(
    p0_q: dict[int, dict[str, Any]],
    inc_q: dict[int, dict[str, Any]],
    cand_q: dict[int, dict[str, Any]],
    watch_qids: tuple[int, ...],
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    inc_ok = 0
    cand_ok = 0
    for qid in watch_qids:
        if qid not in cand_q:
            continue
        g_p0 = p0_q.get(qid, {}).get("grade", "-")
        g_inc = inc_q.get(qid, {}).get("grade", "-")
        g_cand = cand_q[qid]["grade"]
        if g_inc == "완전 충족":
            inc_ok += 1
        if g_cand == "완전 충족":
            cand_ok += 1
        items.append(
            {"question_id": qid, "p0": g_p0, "incumbent": g_inc, "candidate": g_cand}
        )
    return {
        "items": items,
        "inc_full_count": inc_ok,
        "cand_full_count": cand_ok,
        "net_delta": cand_ok - inc_ok,
    }


def select_v7_stage1_winner(
    scorecards: list[dict[str, Any]],
    *,
    min_net_gain: int = 3,
    min_retention_rate: float = 95.0,
) -> dict[str, Any]:
    """Dev-1(120) 블라인드 결과에서 v7 1단계 승격 게이트 통과 최상위 1개 후보를 선별한다."""
    ranked: list[dict[str, Any]] = []
    for sc in scorecards:
        cname = sc["candidate_name"]
        cand_sum = sc["summaries"][cname]
        p0_sum = sc["summaries"]["p0"]
        vs_inc = sc["vs_incumbent"]
        gates = evaluate_promotion_gates(
            p0_summary=p0_sum,
            inc_summary=sc["summaries"][sc["incumbent_name"]],
            cand_summary=cand_sum,
            vs_incumbent=vs_inc,
            min_net_gain=min_net_gain,
            min_retention_rate=min_retention_rate,
            require_targeted_reduction=False,
        )
        watch = sc.get("watch_qids") or {}
        ranked.append(
            {
                "candidate_name": cname,
                "stage1_pass": gates["verdict"] == "PROMOTE",
                "fully_met": cand_sum["fully_met"],
                "net_full_gain": vs_inc["net_full_gain"],
                "retention_rate": vs_inc["retention_rate"],
                "gen66_ok": cand_sum.get("gen66", {}).get("ok"),
                "watch_net_delta": watch.get("net_delta", 0),
                "gates": gates,
            }
        )

    ranked.sort(
        key=lambda r: (
            1 if r["stage1_pass"] else 0,
            r["net_full_gain"],
            r["retention_rate"],
            r["watch_net_delta"],
            r["fully_met"],
        ),
        reverse=True,
    )
    winner = next((r["candidate_name"] for r in ranked if r["stage1_pass"]), None)
    return {
        "unlock_dev2": winner is not None,
        "selected_candidate": winner,
        "criteria": {
            "min_net_gain_vs_c5": min_net_gain,
            "min_retention_rate": min_retention_rate,
            "require_gen66_ge_p0": True,
        },
        "ranking": ranked,
    }


def build_ab_scorecard(
    *,
    p0_score: dict[str, Any],
    incumbent_score: dict[str, Any],
    candidate_score: dict[str, Any],
    candidate_name: str,
    incumbent_name: str = "c5",
    incumbent_samebatch_score: dict[str, Any] | None = None,
    diag54: set[int] | None = None,
    gen66: set[int] | None = None,
    ctx_lens: dict[int, int] | None = None,
    dev2_gate_passed: bool | None = None,
    min_net_gain: int = 2,
    max_dropped: int = 4,
    min_retention_rate: float | None = None,
    require_targeted_reduction: bool = True,
    watch_qids: tuple[int, ...] = WATCH_QIDS,
) -> tuple[dict[str, Any], str]:
    """P0·현행 기준선·후보 모델의 A/B 분석 JSON과 한눈에 보는 마크다운 대시보드를 생성한다."""
    p0_q = _index_score(p0_score)
    inc_q = _index_score(incumbent_score)
    inc_pair_q = (
        _index_score(incumbent_samebatch_score) if incumbent_samebatch_score else inc_q
    )
    cand_q = _index_score(candidate_score)

    p0_sum = _summarize_model(p0_q, diag54=diag54, gen66=gen66, ctx_lens=ctx_lens)
    inc_sum = _summarize_model(
        inc_pair_q, diag54=diag54, gen66=gen66, ctx_lens=ctx_lens
    )
    cand_sum = _summarize_model(cand_q, diag54=diag54, gen66=gen66, ctx_lens=ctx_lens)

    vs_inc = compute_pair_retention_fix(inc_pair_q, cand_q)
    vs_p0 = compute_pair_retention_fix(p0_q, cand_q)
    watch_summary = _summarize_watch_qids(p0_q, inc_pair_q, cand_q, watch_qids)
    gates = evaluate_promotion_gates(
        p0_summary=p0_sum,
        inc_summary=inc_sum,
        cand_summary=cand_sum,
        vs_incumbent=vs_inc,
        dev2_gate_passed=dev2_gate_passed,
        min_net_gain=min_net_gain,
        max_dropped=max_dropped,
        min_retention_rate=min_retention_rate,
        require_targeted_reduction=require_targeted_reduction,
    )

    all_tags = list(load_policy(DEFAULT_CONFIG_DIR)["errors"])
    error_delta = [
        {
            "error": tag,
            "p0": p0_sum["errors"].get(tag, 0),
            "incumbent": inc_sum["errors"].get(tag, 0),
            "candidate": cand_sum["errors"].get(tag, 0),
            "delta_vs_inc": cand_sum["errors"].get(tag, 0)
            - inc_sum["errors"].get(tag, 0),
            "delta_vs_p0": cand_sum["errors"].get(tag, 0)
            - p0_sum["errors"].get(tag, 0),
        }
        for tag in all_tags
    ]

    report_json = {
        "candidate_name": candidate_name,
        "incumbent_name": incumbent_name,
        "samebatch_paired": incumbent_samebatch_score is not None,
        "summaries": {"p0": p0_sum, incumbent_name: inc_sum, candidate_name: cand_sum},
        "vs_incumbent": vs_inc,
        "vs_p0": vs_p0,
        "watch_qids": watch_summary,
        "error_delta": error_delta,
        "gates": gates,
    }

    lines = [
        f"# A/B 비교 대시보드: `{candidate_name}` vs `{incumbent_name}` (현행 기준선) & `P0` (공식 기준선)",
        "",
        f"- **최종 승격 판정**: **`{gates['verdict']}`** ({'동일 배치 쌍대 블라인드 기준' if incumbent_samebatch_score else '동결 채점 비교 기준'})",
        "",
        "## 1. 전체 및 슬라이스 요약",
        "",
        "| 모델 | 전체 완전충족 | 부분 | 미흡 | `diag54` | `gen66` | 한도종료 / `지문 밖` 진단 | 표적 5대 오류 합계 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, s in (
        ("P0 (공식 기준)", p0_sum),
        (f"{incumbent_name} (현행 기준)", inc_sum),
        (f"**{candidate_name}**", cand_sum),
    ):
        d_str = (
            f"{s['diag54']['ok']}/{s['diag54']['n']} ({s['diag54']['rate']}%)"
            if "diag54" in s
            else "-"
        )
        g_str = (
            f"{s['gen66']['ok']}/{s['gen66']['n']} ({s['gen66']['rate']}%)"
            if "gen66" in s
            else "-"
        )
        lines.append(
            f"| {label} | {s['fully_met']}/{s['total']} ({s['full_rate']}%) | {s['partly_met']} | {s['insufficient']} | {d_str} | {g_str} | {s['length_trunc']} / {s['hallucination_diag']} | {s['targeted_error_sum']} |"
        )

    if ctx_lens:
        lines.extend(
            [
                "",
                "### 컨텍스트 길이별 완전충족률",
                "",
                "| 길이 구간 | P0 | " + incumbent_name + " | " + candidate_name + " |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for bk in ("<3k", "3k-6k", "6k+"):
            p0_b = p0_sum["ctx_buckets"][bk]
            in_b = inc_sum["ctx_buckets"][bk]
            ca_b = cand_sum["ctx_buckets"][bk]
            lines.append(
                f"| `{bk}` (n={ca_b['n']}) | {p0_b['ok']} ({p0_b['rate']}%) | {in_b['ok']} ({in_b['rate']}%) | {ca_b['ok']} ({ca_b['rate']}%) |"
            )

    lines.extend(
        [
            "",
            "## 2. 맞춘 것 유지율(Retention) vs 오류 보강률(Fix Rate)",
            "",
            "| 비교 기준 | 기정답 유지 (`Retention`) | 기정답 이탈 (`Dropped`) | 기존 오답 보강 (`Fixed`) | 순이득 (`Δ`) | 3단계 전이 (`개선/유지/악화`) |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
            f"| **vs `{incumbent_name}`** | **{vs_inc['retained_count']}/{vs_inc['base_pass_count']} ({vs_inc['retention_rate']}%)** | {len(vs_inc['dropped_ids'])}건 | **+{len(vs_inc['fixed_ids'])}/{vs_inc['base_fail_count']} ({vs_inc['fix_rate']}%)** | **{vs_inc['net_full_gain']:+d}** | {vs_inc['three_level']['improved']} / {vs_inc['three_level']['unchanged']} / {vs_inc['three_level']['regressed']} |",
            f"| **vs `P0`** | {vs_p0['retained_count']}/{vs_p0['base_pass_count']} ({vs_p0['retention_rate']}%) | {len(vs_p0['dropped_ids'])}건 | +{len(vs_p0['fixed_ids'])}/{vs_p0['base_fail_count']} ({vs_p0['fix_rate']}%) | {vs_p0['net_full_gain']:+d} | {vs_p0['three_level']['improved']} / {vs_p0['three_level']['unchanged']} / {vs_p0['three_level']['regressed']} |",
            "",
            f"- **`{incumbent_name}` 대비 새로 맞힌 문항 (`Fixed`)**: `{vs_inc['fixed_ids']}`",
            f"- **`{incumbent_name}` 대비 이탈한 문항 (`Dropped`)**: `{vs_inc['dropped_ids']}`",
            "",
            "## 3. 오류 유형별 증감 (`P0 → "
            + incumbent_name
            + " → "
            + candidate_name
            + "`)",
            "",
            "| 오류 태그 | `P0` | `"
            + incumbent_name
            + "` | `"
            + candidate_name
            + "` | `Δ vs "
            + incumbent_name
            + "` | `Δ vs P0` |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in error_delta:
        star = " (표적)" if row["error"] in TARGETED_ERRORS else ""
        lines.append(
            f"| {row['error']}{star} | {row['p0']} | {row['incumbent']} | {row['candidate']} | {row['delta_vs_inc']:+d} | {row['delta_vs_p0']:+d} |"
        )

    lines.extend(["", "## 4. 승격 게이트 판정", ""])
    for gname in (
        "G1_net_gain_vs_c5",
        "G2_retention_and_gen66",
        "G3_targeted_errors_reduced",
        "G4_dev2_holdout",
    ):
        g = gates[gname]
        badge = (
            "PASS"
            if g["pass"] is True
            else ("HOLD" if g["pass"] is False else "PENDING")
        )
        lines.append(f"- **{gname}**: `{badge}` — {g['detail']}")

    if watch_summary["items"]:
        lines.extend(
            [
                "",
                "## 5. 핵심 회귀 감시 문항 회복 추이",
                "",
                "| 문항 ID | `P0` | `"
                + incumbent_name
                + "` | `"
                + candidate_name
                + "` |",
                "| --- | --- | --- | --- |",
            ]
        )
        for item in watch_summary["items"]:
            lines.append(
                f"| `Q{item['question_id']}` | {item['p0']} | {item['incumbent']} | {item['candidate']} |"
            )

    return report_json, "\n".join(lines) + "\n"


def _load_dev1_slices(
    dev_ids_path: Path, split_json_path: Path
) -> tuple[set[int], set[int]]:
    dev_ids = set(load(dev_ids_path))
    split = load(split_json_path)
    gen66 = set(split["general_dev"])
    diag54 = dev_ids - gen66
    return diag54, gen66


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_blind = sub.add_parser(
        "make-blind-ab", help="동일 배치 쌍대 블라인드 A/B 채점 청크 생성"
    )
    p_blind.add_argument("--incumbent-packet", type=Path, required=True)
    p_blind.add_argument("--candidate-packet", type=Path, required=True)
    p_blind.add_argument("--incumbent-name", default="c5")
    p_blind.add_argument("--candidate-name", required=True)
    p_blind.add_argument("--out-dir", type=Path, required=True)
    p_blind.add_argument("--seed", type=int, default=20261205)

    p_unblind = sub.add_parser("unblind-ab", help="블라인드 A/B 채점 출력 역매핑")
    p_unblind.add_argument("--blind-dir", type=Path, required=True)
    p_unblind.add_argument("--incumbent-packet", type=Path, required=True)
    p_unblind.add_argument("--candidate-packet", type=Path, required=True)
    p_unblind.add_argument("--incumbent-name", default="c5")
    p_unblind.add_argument("--candidate-name", required=True)
    p_unblind.add_argument("--prompt", type=Path, required=True)
    p_unblind.add_argument("--out-incumbent-judge", type=Path, required=True)
    p_unblind.add_argument("--out-candidate-judge", type=Path, required=True)

    p_score = sub.add_parser("scorecard", help="P0·c5·후보 A/B 대시보드 생성")
    p_score.add_argument("--p0-score", type=Path, required=True)
    p_score.add_argument("--incumbent-score", type=Path, required=True)
    p_score.add_argument("--incumbent-samebatch-score", type=Path, default=None)
    p_score.add_argument("--candidate-score", type=Path, required=True)
    p_score.add_argument("--candidate-name", required=True)
    p_score.add_argument("--incumbent-name", default="c5")
    p_score.add_argument("--packet", type=Path, default=None)
    p_score.add_argument(
        "--dev-ids", type=Path, default=PIPELINE_DIR / "configs/dev_ids.json"
    )
    p_score.add_argument(
        "--split-json",
        type=Path,
        default=ROOT / "data/experiments/sft_p0_v2/split.json",
    )
    p_score.add_argument("--out-md", type=Path, required=True)
    p_score.add_argument("--out-json", type=Path, required=True)
    p_score.add_argument("--min-net-gain", type=int, default=2)
    p_score.add_argument("--max-dropped", type=int, default=4)
    p_score.add_argument("--min-retention-rate", type=float, default=None)
    p_score.add_argument("--no-require-targeted", action="store_true")

    p_win = sub.add_parser("v7-select", help="v7 1단계 게이트 통과 최상위 후보 선별")
    p_win.add_argument("--scorecards", type=Path, nargs="+", required=True)
    p_win.add_argument("--min-net-gain", type=int, default=3)
    p_win.add_argument("--min-retention-rate", type=float, default=95.0)
    p_win.add_argument("--out-json", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "make-blind-ab":
        info = make_blind_ab_chunks(
            incumbent_packet_path=args.incumbent_packet,
            candidate_packet_path=args.candidate_packet,
            incumbent_name=args.incumbent_name,
            candidate_name=args.candidate_name,
            out_dir=args.out_dir,
            seed=args.seed,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
    elif args.cmd == "unblind-ab":
        info = unblind_ab_outputs(
            blind_dir=args.blind_dir,
            packet_paths={
                args.incumbent_name: args.incumbent_packet,
                args.candidate_name: args.candidate_packet,
            },
            prompt_path=args.prompt,
            out_judge_paths={
                args.incumbent_name: args.out_incumbent_judge,
                args.candidate_name: args.out_candidate_judge,
            },
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
    elif args.cmd == "v7-select":
        cards = [load(fp) for fp in args.scorecards]
        sel = select_v7_stage1_winner(
            cards,
            min_net_gain=args.min_net_gain,
            min_retention_rate=args.min_retention_rate,
        )
        if args.out_json.exists():
            args.out_json.unlink()
        save_new(args.out_json, sel)
        print(json.dumps(sel, ensure_ascii=False, indent=2))
    else:
        diag54 = gen66 = None
        if args.dev_ids.is_file() and args.split_json.is_file():
            diag54, gen66 = _load_dev1_slices(args.dev_ids, args.split_json)
        ctx_lens = None
        if args.packet and args.packet.is_file():
            pkt = load(args.packet)
            ctx_lens = {
                int(c["question_id"]): sum(
                    len(x["text"]) for x in c["task"]["contexts"]
                )
                for c in pkt["cases"]
            }
        rep_json, rep_md = build_ab_scorecard(
            p0_score=load(args.p0_score),
            incumbent_score=load(args.incumbent_score),
            incumbent_samebatch_score=(
                load(args.incumbent_samebatch_score)
                if args.incumbent_samebatch_score
                else None
            ),
            candidate_score=load(args.candidate_score),
            candidate_name=args.candidate_name,
            incumbent_name=args.incumbent_name,
            diag54=diag54,
            gen66=gen66,
            ctx_lens=ctx_lens,
            min_net_gain=args.min_net_gain,
            max_dropped=args.max_dropped,
            min_retention_rate=args.min_retention_rate,
            require_targeted_reduction=not args.no_require_targeted,
        )
        save_new(args.out_json, rep_json)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(rep_md, encoding="utf-8")
        print(rep_md)


if __name__ == "__main__":
    main()
