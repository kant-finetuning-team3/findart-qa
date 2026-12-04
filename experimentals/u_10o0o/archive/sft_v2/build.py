"""Build the answer-blind Colab inputs and a separate, WSL-only assessment ledger."""
import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from prepare import BASE, Corpus, EXP, HERE, OUT, ROOT, freeze_general, read, rows, save_once, sha


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def prompt_hash(messages):
    return sha(encoded(messages))


def write_package(path, files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, value in files.items():
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            archive.writestr(info, encoded(value), compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)
    raw = buffer.getvalue()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Input package already exists with different contents: {path}")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    return sha(raw)


def build():
    corpus = Corpus()
    natural = freeze_general(corpus)["question_ids"]
    split = read(OUT / "split.json")
    assert natural == split["general_dev"]
    cfg = read(ROOT / "configs/sft-baseline/v1.json")
    with zipfile.ZipFile(BASE / "inputs.zip") as z:
        old_train = json.loads(z.read("train.json"))
        old_dev = json.loads(z.read("dev.json"))
        assert cfg == json.loads(z.read("baseline.json"))
    assert sha((BASE / "inputs.zip").read_bytes()) == read(BASE / "run.json")["input_sha256"]
    legacy = {r["question_id"]: r for r in rows(EXP / "sft_original_v3/train_provenance.jsonl")}
    old_dev_labels = {r["question_id"]: r for r in rows(EXP / "sft_original_v3/dev_by_type.jsonl")}
    official = {r["question_id"]: r for r in read(ROOT / "configs/evaluation/v1/answer-key.json")["items"]}
    by_probe = {r["question_id"]: r for r in read(OUT / "probe-assessments.json")}
    extra = {r["question_id"]: r for r in split["additional_train"]}
    rare = EXP / "sft_rare_aug_p0_v1"
    augmented = {r["example_id"]: r for r in rows(rare / "selected_candidates.jsonl")}
    assert set(augmented) == {r["example_id"] for r in rows(rare / "assessments.jsonl") if r["status"] == "재현"}
    with (HERE / "teacher-edits.tsv").open() as f:
        edits = {int(r["question_id"]): r for r in csv.DictReader(f, delimiter="\t")}
    # Exclude the two previously used questions linked transitively to protected disclosures.
    replacements = {9819: 3117, 6584: 8753}
    assert all(corpus.group(i) in corpus.protected for i in replacements)
    assert all(corpus.group(i) not in corpus.protected for i in replacements.values())
    historical_error = next(r for r in rows(EXP / "sft_data_v1/errors_134.jsonl") if r["question_id"] == 3117)
    normal = next(r for r in rows(EXP / "sft_original_v2/assessments.jsonl") if r["question_id"] == 8753 and r["question"] == corpus.qa[8753]["question"])
    assert historical_error["primary_error"] == normal["target_ability"] == "답변 내 모순" and normal["grade"] == "완전 충족"
    pools = dict(clean47=[replacements.get(i,i) for i in legacy], augmented9=list(augmented), probe_train=split["probe_train"],
                 extra89=list(extra), diagnostic31=[replacements.get(r["question_id"], r["question_id"]) for r in old_dev],
                 probe_dev=split["probe_dev"], general_dev=natural)
    train_ids = sum((pools[k] for k in ("clean47","augmented9","probe_train","extra89")), [])
    dev_ids = sum((pools[k] for k in ("diagnostic31","probe_dev","general_dev")), [])
    assert len(set(train_ids)) == len(train_ids) == 180 and len(set(dev_ids)) == len(dev_ids) == 120
    assert not set(train_ids) & set(dev_ids) and set(edits) - {9819} <= set(train_ids)
    prompts, key, targets, original_targets = [], [], {}, {}
    by_id = {}
    for q in train_ids + dev_ids:
        aug = augmented.get(q)
        parent = aug["parent_question_id"] if aug else q
        qa = corpus.qa[parent]
        k = official[parent]
        doc_id, = qa["expected_document_ids"]
        assert k["document_id"] == doc_id
        doc = corpus.docs[doc_id]["text"]
        assert sha(doc.encode()) == doc_id
        lines = doc.splitlines()
        group = corpus.group(parent)
        assert group not in corpus.protected and parent not in corpus.test_ids
        question = aug["question"] if aug else qa["question"]
        messages = [dict(role="system", content=cfg["prompt"]["system_prompt"]),
                    dict(role="user", content=cfg["prompt"]["user_template"].format(
                        company=qa["company"], doc_type=qa["doc_type"], context=doc, question=question))]
        rec = dict(question_id=q, document_id=doc_id, messages=messages)
        prompts.append(rec)
        by_id[q] = rec
        subset = next(name for name, members in pools.items() if q in members)
        meta = dict(question_id=q, parent=parent, group=group, document_id=doc_id, question=question,
                    subset=subset, prompt_sha256=prompt_hash(messages))
        if aug:
            evidence = aug["evidence"]
            assert corpus.groups[aug["group"]] == group and aug["document_id"] == doc_id
            previous = read(rare / "colab" / f"{q}_p0.json")
            assert previous["user_prompt_sha256"] == sha(messages[1]["content"].encode())
            assert previous["system_prompt"] == messages[0]["content"] and previous["revision"] == cfg["revision"]
            teacher = aug["teacher_answer"]
            meta.update(ability=aug["target_error"], p0_status="표적 오류 재현", p0_answer_sha256=previous["answer_sha256"])
        else:
            evidence = [dict(line=n, quote=lines[n-1]) for n in k["evidence_lines"]]
            teacher = " ".join(f["expect"] for f in k["facts"])
            meta["official_facts"] = k["facts"]
            if q in legacy:
                r = legacy[q]
                teacher = r["teacher_answer"]
                meta.update(ability=r["target_ability"], selection=r["selected_as"], prior_grade=r["grade"])
                evidence = r["source_lines"]
            elif q in (3117,8753):
                meta.update(ability="답변 내 모순", selection="기존 오류" if q == 3117 else "정상 대조",
                            replaced_id=9819 if q == 3117 else 6584)
            elif q in by_probe:
                r = by_probe[q]
                meta.update(ability=r["primary"], planned=r["planned"], p0_status=r["task_grade"], errors=r["errors"])
            elif q in old_dev_labels:
                meta["ability"] = old_dev_labels[q]["target_ability"]
            elif q in extra:
                meta.update(ability=extra[q]["selection"], p0_status="추론 전 후보")
            else:
                meta["ability"] = "결과를 보지 않고 추출한 원문"
        assert evidence and all(0 < e["line"] <= len(lines) and e["quote"].strip() == lines[e["line"]-1].strip() for e in evidence), q
        if q in train_ids:
            original_targets[str(q)] = teacher
            if q in edits:
                edit = edits[q]
                indexes = [int(n) for n in edit["evidence_lines"].split(",") if n]
                if indexes:
                    assert all(0 < n <= len(lines) for n in indexes), q
                    evidence = [dict(line=n, quote=lines[n-1]) for n in indexes]
                assert edit["answer"] != teacher and edit["answer"].strip()
                meta["teacher_change"] = edit["reason"]
                teacher = edit["answer"]
            assert teacher.strip()
            targets[str(q)] = teacher
            meta["teacher_sha256"] = sha(teacher.encode())
        meta["evidence"] = evidence
        key.append(meta)
    for r in old_train:
        q = r["question_id"]
        if q not in replacements:
            assert dict(by_id[q], answer=original_targets[str(q)]) == r
    assert [by_id[r["question_id"]] for r in old_dev if r["question_id"] not in replacements] == [r for r in old_dev if r["question_id"] not in replacements]
    train_groups = {r["group"] for r in key if r["question_id"] in train_ids}
    dev_groups = {r["group"] for r in key if r["question_id"] in dev_ids}
    assert not train_groups & dev_groups
    group_for = {r["question_id"]: r["group"] for r in key}
    dev_subgroups = [{group_for[q] for q in pools[n]} for n in ("diagnostic31", "probe_dev", "general_dev")]
    assert sum(map(len,dev_subgroups)) == len(dev_groups)
    normalize = lambda q: re.sub(r"[^\w]", "", q).casefold()
    train_text = {normalize(r["question"]) for r in key if r["question_id"] in train_ids}
    shared_text = [r["question_id"] for r in key if r["question_id"] in dev_ids and normalize(r["question"]) in train_text]
    weights = {f"adapter-epoch{i}": read(BASE / "sha256.json")[f"adapter-epoch{i}/adapter_model.safetensors"] for i in (1,2)}
    p = OUT / "inputs-v2.zip"
    digest = write_package(p, {"config.json": cfg, "prompts.json": prompts, "pools.json": pools,
                               "teachers.json": targets, "legacy-teachers.json": {str(i):original_targets[str(i)] for i in pools["clean47"]},
                               "legacy-weights.json": weights, "training.json": read(BASE / "run.json")["training"]})
    save_once(OUT / "evaluation-key.json", key)
    save_once(OUT / "input-manifest.json", dict(sha256=digest, counts={n:len(x) for n,x in pools.items()},
              train_groups=len(train_groups), dev_groups=len(dev_groups), protected_test_ids=len(corpus.test_ids),
              original_train_edits=sum(q in edits and q in train_ids for q in legacy), edits=len(edits.keys() & set(train_ids)),
              replacements=replacements,
              identical_normalized_question_text_across_split=shared_text, general_ids_sha256=freeze_general(corpus)["sha256_sorted_ids"]))
    print(p, digest, "groups",len(train_groups),len(dev_groups),"matched question text", shared_text)
    return p


if __name__ == "__main__":
    build()
