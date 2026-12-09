"""보류(review_needed) 문항 사람 판정 화면: 4개 조건의 보류 답을 문항별로 모아 조건을 가린 채 보여 준다.
같은 문항에서 답 문장이 똑같으면 한 칸으로 합친다. 조건 매핑은 pending_key.json(판정 후 개봉)."""
import html, json, os, random
from pathlib import Path
# 작업 폴더(kant_project_4) 루트: KANT_WS 환경 변수가 없으면 이 파일 위치에서 계산한다.
WS = Path(os.environ.get("KANT_WS") or Path(__file__).resolve().parents[5])
D = WS / "student-fastapi/step5_eval/test200_scoring"
OUT = D / "pending_review"
ARMS = {"base": ("base_packet.json", "base_score.json"), "exp2": ("exp2_packet.json", "exp2_score.json"),
        "p0lock": ("v14/v14_packet.json", "v14/v14_score.json"), "b512g": ("v14_b512g/packet.json", "v14_b512g/score.json")}
cases, pend = {}, {}
for arm, (pk, sc) in ARMS.items():
    for c in json.load(open(D / pk, encoding="utf-8"))["cases"]:
        cases.setdefault(int(c["question_id"]), {})[arm] = c["task"]
    for q in json.load(open(D / sc, encoding="utf-8"))["review_needed"]["question_ids"]:
        pend.setdefault(int(q), []).append(arm)
rng = random.Random(20261209)
qids = sorted(pend); rng.shuffle(qids)
key, secs, slots = {}, [], []
E = html.escape
for n, q in enumerate(qids, 1):
    hid = f"P{n:02d}"; t = next(iter(cases[q].values()))
    assert all(cases[q][a]["question"] == t["question"] for a in cases[q])  # 같은 문항·같은 키
    groups = {}
    for a in pend[q]:
        groups.setdefault((cases[q][a]["answer"] or "").strip(), []).append(a)
    items = list(groups.items()); rng.shuffle(items)
    key[hid] = {"question_id": q, "labels": {}}
    facts = "".join(f"<li>{E(f['id'])} ({E(f['kind'])}): {E(f['expect'])}</li>" for f in t["key"]["facts"])
    notes = f"<li>메모: {E(str(t['key']['notes']))}</li>" if t["key"].get("notes") else ""
    # shortcut: 지문 전체는 화면 용량 때문에 빼고 패킷 파일 경로만 안내한다(오전 25문항 화면과 같은 구성)
    body = [f'<section id="{hid}"><h2>{hid}</h2><p><b>질문</b> {E(t["question"])}</p><ul class="facts">{facts}{notes}</ul>',
            f'<details><summary>정답 근거</summary><pre>{E(json.dumps(t.get("gold_evidence"), ensure_ascii=False, indent=1))}</pre></details>',
            "<div class=\"ans\">"]
    for i, (ans, arms) in enumerate(items):
        lab = "ABCD"[i]; k = f"{hid}-{lab}"; key[hid]["labels"][lab] = arms; slots.append(k)
        radios = "".join(f'<label><input type="radio" name="{k}" value="{v}"> {v}</label>' for v in ("완전", "부분", "미흡", "보류"))
        body.append(f'<div><h3>답 {lab}</h3><pre>{E(ans)}</pre><div class="grade">{radios}<input class="note" data-k="{k}" placeholder="근거 한 줄 (선택)"></div></div>')
    secs.append("".join(body) + "</div></section>")
assert len(slots) == len(set(slots))
css = open(D / "human_review/human_review.html", encoding="utf-8").read().split("<style>")[1].split("</style>")[0]
js = ("const SL=" + json.dumps(slots) + ",IDS=" + json.dumps([f"P{i:02d}" for i in range(1, len(qids)+1)]) + ";let st={};try{st=JSON.parse(localStorage.getItem('hr_pending')||'{}')}catch(x){}"
 "function save(){try{localStorage.setItem('hr_pending',JSON.stringify(st))}catch(x){}render();}"
 "document.querySelectorAll('input[type=radio]').forEach(r=>{if(st[r.name]&&st[r.name].g===r.value)r.checked=true;r.addEventListener('change',()=>{st[r.name]=Object.assign(st[r.name]||{},{g:r.value});save();});});"
 "document.querySelectorAll('.note').forEach(n=>{n.value=(st[n.dataset.k]||{}).n||'';n.addEventListener('input',()=>{st[n.dataset.k]=Object.assign(st[n.dataset.k]||{},{n:n.value});save();});});"
 "function render(){let c=SL.filter(k=>(st[k]||{}).g).length,nav='';IDS.forEach(h=>{const ok=SL.filter(k=>k.startsWith(h+'-')).every(k=>(st[k]||{}).g);document.getElementById(h).classList.toggle('done',ok);nav+=`<a href=\"#${h}\">${ok?'✔':'○'}${h}</a>`;});"
 "document.getElementById('cnt').textContent=`완료 ${c}/${SL.length} 칸`;document.getElementById('nav').innerHTML=nav;}window.getVerdicts=()=>st;render();")
page = (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>test-200 보류 문항 사람 판정 (블라인드)</title><style>{css}</style></head><body>'
        f'<h1>test-200 보류 문항 사람 판정 (블라인드)</h1><p class="rule">대상: 4개 조건(Base·Exp2·v14 p0lock·v14 b512g) 중 AI Judge가 등급을 정하지 못한(보류) 답 전부. '
        f'문항 {len(qids)}개, 판정 칸 {len(slots)}개. 답 A·B…는 어느 조건인지 가려져 있고 순서는 무작위이며, 같은 답 문장은 한 칸으로 합쳤습니다. '
        '기준: 필수 사실 모두 맞힘 = <b>완전</b>, 일부 = <b>부분</b>, 핵심 틀림·누락 = <b>미흡</b>, 채점표·지문 충돌 등으로 판단 불가 = <b>보류</b>. 모두 고른 뒤 "판정 완료"라고 알려 주세요.</p>'
        + "".join(secs) + f'<div id="bar"><b id="cnt"></b><span id="nav"></span></div><script>{js}</script></body></html>')
OUT.mkdir(exist_ok=True)
assert not (OUT / "pending_key.json").exists(), "기존 키 덮어쓰기 금지"
(OUT / "pending_review.html").write_text(page, encoding="utf-8")
(OUT / "pending_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print("questions", len(qids), "slots", len(slots), "per-arm", {a: sum(a in v for v in pend.values()) for a in ARMS})
