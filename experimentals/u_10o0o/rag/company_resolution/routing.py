"""Resolve entity scope before requesting a standalone query from the planner."""
import re

from retrieval import ACRONYM, named


FOLLOW = re.compile(r"^(?:그럼|그러면|거기|그 회사|이 회사|전기[는도]|전년[은도]|같은 기준)")
REDISPLAY = re.compile(r"^(?:방금|이전|직전|그|같은|답변?|내용|결과|을|를|만|다시|표로|목록으로|요약해서|정리해|보여|줘|주세요|해줘|[\s.!?])+$")
CONFIRM = re.compile(r"^(?:응|네|그래|맞아|맞습니다|그 회사|말한 게|을|를|이|가|야|예요|이에요|[, .!?])*$")


def plan(action, company=None, raw=None, origin=None, **extra):
    return {"action": action, "company": company, "raw": raw, "origin": origin,
            "user_confirmed": origin in {"explicit", "code", "confirmed"}, **extra}


def route(q, state, catalog, cfg, arm):
    previous = state.get("plan", {})
    active = previous.get("company")
    exact = [c for c in catalog.companies if named(q, c)]
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)", q)
    explicit_codes = re.findall(r"(?:종목|기업|회사|법인)\s*코드\s*[:：]?\s*(\d{6})(?!\d)", q)
    known = {name for code in codes for name in catalog.codes.get(code, ())}
    if explicit_codes and any(len(catalog.codes.get(c, ())) != 1 for c in explicit_codes):
        return plan("clarify", reason="명시한 코드를 카탈로그에서 유일하게 확인할 수 없습니다.")
    if exact and known and not known.issubset(exact):
        return plan("clarify", candidates=sorted(known.union(exact)), reason="회사명과 종목코드가 다른 발행사를 가리킵니다.")
    pending = state.get("pending_confirmation")
    if pending and re.fullmatch(r"(?:응|네|그래|맞아|맞아요|맞습니다|[, .!])+", q) and q.strip(" ,.!"):
        return plan("confirm", pending, pending, "confirmed")
    if len(exact) == 1 and CONFIRM.fullmatch(q.replace(exact[0], "")):
        return plan("confirm", exact[0], exact[0], "confirmed")
    if REDISPLAY.fullmatch(q) and any(x in q for x in ("표로", "목록으로", "다시", "요약해서")):
        return {**previous, "action": "redisplay"} if state.get("contexts") else plan("clarify", reason="이 대화에 재표시할 공시 답변이 없습니다.")
    if len(exact) > 1:
        return plan("search", reason="복수 회사를 언급해 단일 발행사 제한을 적용하지 않습니다.")
    if exact:
        company = exact[0]
        name = re.escape(company)
        mentioned = (re.search(name + r"\s*(?:그룹\s*컨소시엄|지분\s*(?:추가\s*)?(?:취득|매입|매각))", q)
                     or re.search(r"(?:최대주주인|거래상대방인|거래상대방은|투자대상인)\s*" + name, q)
                     or re.search(name + r"의\s*계열사\s*계\s*지분율", q)
                     or re.search(r"(?:예시?|예를 들면)\s*[:：]\s*" + name, q))
        if mentioned and not known and not re.search(name + r"(?:이|가)\s*(?:제출|공시|발행)", q):
            return plan("search", mentioned_company=company, reason="본문에서 찾을 거래·비교 대상입니다.")
        return plan("search", company, company, "explicit")
    if len(known) == 1:
        return plan("search", next(iter(known)), next(c for c in codes if c in catalog.codes), "code")
    if len(known) > 1:
        return plan("search", reason="복수의 등록 종목코드를 언급했습니다.")
    for token in ACRONYM.findall(q):
        prefix = [c for c in catalog.companies if c.startswith(token)]
        if len(prefix) > 1:
            return plan("clarify", raw=token, candidates=prefix, reason="같은 접두사를 쓰는 발행사가 여럿입니다.")
    subject = re.search(r"(?<![A-Za-z가-힣])([A-Za-z가-힣]+?)(?:의|이\s*낸|가\s*낸)", q)
    raw = subject[1] if subject else None
    acronyms = ACRONYM.findall(q)
    if not raw and acronyms:
        raw = acronyms[0]
    if any(t in catalog.body_terms for t in acronyms) and (not raw or raw.upper() in catalog.body_terms):
        return plan("search", reason="공시 본문에 쓰인 약어를 그대로 검색합니다.")
    if raw:
        ranks, clear = catalog.lookup(raw, cfg)
        candidate = ranks[0]["company"] if ranks else None
        latin_unknown = raw.isascii() and raw.upper() == raw
        if clear or latin_unknown:
            strict = bool(re.search(r"(?:에서만|공시만|정확히|한정)", q))
            if clear and not strict and (arm == "catalog-first-turn" or candidate == active):
                origin = "history" if candidate == active else "catalog"
                reason = "직전 회사와 표기가 가깝습니다." if origin == "history" else "발행사 목록의 단독 근접 후보입니다."
                return plan("search", candidate, raw, origin, candidates=ranks, reason=reason)
            return plan("clarify", raw=raw, candidates=ranks if clear else [], suggestion=candidate if clear else None,
                        reason="사용자가 요청한 발행사를 확인해야 합니다.")
    if FOLLOW.search(q):
        if active:
            return {**previous, "action": "search", "followup": True}
        if not state.get("contexts"):
            return plan("clarify", reason="이어갈 회사 또는 지표를 알려주세요.")
    if active and state.get("awaiting_topic"):
        return {**previous, "action": "search", "followup": True}
    return plan("search")


def previous_topic(q, current, state):
    if not state.get("query") or current["action"] != "search":
        return None
    old = state.get("plan", {}).get("company")
    company = current["company"]
    if old and company and old != company:
        # A bare correction keeps the metric; fresh information in the same turn replaces it.
        correction = r"(?:아니[, ]*)?" + re.escape(company) + r"(?:였어|야|입니다|예요|이에요)[.! ]*"
        comparison = r"(?:(?:그럼|그러면|같은 기준으로)\s*)?" + re.escape(company) + r"(?:은|는|도)(?:요)?[?!. ]*"
        if re.fullmatch(correction, q) or re.fullmatch(comparison, q):
            return state["query"].replace(old, company)
        return None
    if current.get("followup") or (old == company and company and FOLLOW.search(q)):
        return state["query"]
    if not company and not old and FOLLOW.search(q):
        return state["query"]
    return None
