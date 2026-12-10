"""검수 완료된 300문항 코호트에서 최종 SFT 공통 Test 200 ID 목록을 재현한다."""

import json
import random
from pathlib import Path


POOL_FILE = Path(__file__).with_name("sampling-pool.json")
SEED = 42


def select_ids(pool):
    errors = sorted(pool["p0_errors"])
    stable = sorted(pool["correct_in_both_runs"])
    recovered = sorted(pool["correct_only_in_p0"])
    all_ids = errors + stable + recovered
    if (len(errors), len(stable), len(recovered)) != (130, 95, 75):
        raise ValueError(
            "Expected the reviewed cohort of 130 errors, 95 stable and 75 recovered answers"
        )
    if any(type(qid) is not int for qid in all_ids) or len(set(all_ids)) != len(all_ids):
        raise ValueError("Expected distinct integer question IDs across the three groups")

    rng = random.Random(SEED)
    stable_controls = rng.sample(stable, 39)
    recovered_controls = rng.sample(recovered, 31)
    return sorted(errors + stable_controls + recovered_controls)


def format_ids(ids):
    lines = [", ".join(map(str, ids[start : start + 20])) for start in range(0, len(ids), 20)]
    return "[\n  " + ",\n  ".join(lines) + "\n]"


if __name__ == "__main__":
    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    print(format_ids(select_ids(pool)))
