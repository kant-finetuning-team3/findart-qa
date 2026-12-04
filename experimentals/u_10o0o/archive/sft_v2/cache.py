"""Check prior GPU records against the exact current prompt before reusing them."""
import json
import zipfile
from prepare import BASE, EXP, OUT, read, rows, save_once, sha
from build import prompt_hash


def main():
    with zipfile.ZipFile(OUT/"inputs-v2.zip") as z:
        cfg, prompts = [json.loads(z.read(n+".json")) for n in ("config","prompts")]
    by_id = {r["question_id"]:r for r in prompts}
    records = []
    def add(stage, q, answer, raw):
        item = by_id[q]
        records.append(dict(stage=stage, question_id=q, answer=answer, answer_sha256=sha(answer.encode()),
                            prompt_sha256=prompt_hash(item["messages"]), document_id=item["document_id"],
                            input_tokens=raw["input_tokens"], generated_tokens=raw["generated_tokens"],
                            finish_reason=raw.get("finish_reason", "length" if raw["generated_tokens"]==raw["max_new_tokens"] else "stop"),
                            source="historical_gpu"))
    for name,stage in [("base","p0"),("epoch1","history-e1"),("epoch2","history-e2")]:
        for r in rows(BASE/f"{name}.jsonl"):
            q=r["question_id"]
            if q not in by_id:
                continue
            assert r["context_sha256"]==by_id[q]["document_id"] and r["status"]=="ok"
            add(stage,q,r["answer"],r)
    def checked(q,r):
        a=by_id[q]
        assert r["system_prompt"]==a["messages"][0]["content"] and r["user_prompt_sha256"]==sha(a["messages"][1]["content"].encode())
        assert r["answer_sha256"]==sha(r["answer"].encode()) and r["document_id"]==a["document_id"]
        assert all(r[k]==cfg[k] for k in ("model","generation","revision")) and r["gpu"]==cfg["runtime"]["gpu"]
        assert all(r["versions"].get(k)==v for k,v in cfg["runtime"]["versions"].items())
        add("p0",q,r["answer"],r)
    with zipfile.ZipFile(EXP/"sft_original_v4_probe/colab_originals_58.zip") as z:
        for n in sorted(z.namelist()):
            if n.endswith("_p0.json"):
                checked(int(n.split("_")[0]),json.loads(z.read(n)))
    verified=EXP/"sft_rare_aug_p0_v1"
    for r in rows(verified/"selected_candidates.jsonl"):
        q=r["example_id"]
        checked(q,read(verified/"colab"/f"{q}_p0.json"))
    assert len({(r["stage"],r["question_id"]) for r in records})==len(records)==157
    save_once(OUT/"historical-cache.json", records)
    save_once(OUT/"cache-index.json", [dict(stage=r["stage"],question_id=r["question_id"],answer_sha256=r["answer_sha256"]) for r in records])
    print("Verified historical outputs:",len(records))


if __name__ == "__main__":
    main()
