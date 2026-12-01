"""Headline matcher: wording + detail guards, fact-check precedence, page context, judge, high-stakes rule."""
import asyncio
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from config import settings
from db.headlines import HeadlineIndex
from services import headline_match as hm
from services.budget import GeminiCallBudget
from services.feeds import normalize_item
from services.text_compare import containment, diff_details, negated, numbers

TODAY = date(2026, 12, 1)


def _row(title, url, summary="", published="2026-11-30", tier=None, section=""):
    from services.retrieval import source_tier_for_url
    from services.verdict_rules import publisher_group_for_url
    from urllib.parse import urlparse

    return {
        "id": url[-12:], "url": url, "canonical_url": url, "publisher": urlparse(url).hostname.removeprefix("www."),
        "publisher_group": publisher_group_for_url(url), "source_tier": tier or source_tier_for_url(url),
        "title": title, "summary": summary, "published_at": published, "section": section,
        "is_fact_check": False, "fc_rating": "",
    }


def _index(tmp_path, *rows):
    index = HeadlineIndex(tmp_path / "h.sqlite3")
    index.upsert(list(rows))
    return index


def _match(claim, index, **kw):
    return asyncio.run(hm.match_claim(claim, index=index, today=TODAY, **kw))


PHIL = _row("VP Sara Duterte to take witness stand in impeachment trial on Dec. 4",
            "https://www.philstar.com/headlines/2026/11/29/1/sara-witness", published="2026-11-29")
GMA = _row("Sara Duterte to testify in impeachment trial on Dec. 4",
           "https://www.gmanetwork.com/news/topstories/nation/2/sara-testify/story/", published="2026-11-29")
RICE = _row("Senate approves P20 rice subsidy for poor families",
            "https://www.philstar.com/nation/2026/11/30/3/rice-subsidy", published="2026-11-30")


# ---------- text_compare ----------

def test_numbers_negation_and_containment():
    assert numbers("P4 billion, 7,641 islands, 12.5% on Dec. 4, 2026") == {"4000000000", "7641", "12.5%"}
    assert negated("Marcos did not sign") and negated("Hindi totoo") and not negated("Marcos signed")
    assert containment("Sara Duterte testify impeachment", "VP Sara Duterte to testify at impeachment trial") == 1.0
    assert containment("rice subsidy approved", "completely different story") == 0.0


def test_diff_details_name_each_changed_field():
    t = TODAY
    assert diff_details("rice costs 20 pesos", "Rice costs 45 pesos in Manila", "", t)[0] == {
        "field": "number", "claim_value": "20", "published_value": "45"}
    assert [d["field"] for d in diff_details("Rodrigo Duterte testifies", "Sara Duterte testifies", "", t)] == ["person"]
    assert [d["field"] for d in diff_details("Senate approved the bill", "Senate rejects bill", "", t)] == ["outcome"]
    assert [d["field"] for d in diff_details("Marcos signed the law", "Marcos did not sign the law", "", t)] == ["negation"]
    assert diff_details("Marcos signed the law", "Marcos signs the law", "", t) == []
    unverified = diff_details("DOH 4 billion budget", "DOH budget approved", "", t)
    assert unverified == [{"field": "number", "claim_value": "4000000000", "published_value": ""}]


# ---------- decisions ----------

def test_exact_and_truncated_selection_match(tmp_path):
    index = _index(tmp_path, PHIL)
    full = _match("VP Sara Duterte to take witness stand in impeachment trial on Dec. 4", index)
    assert (full.kind, full.decisive, full.independent_count) == ("exact", True, 1)
    cut = _match("Sara Duterte to take the witness stand in impeachment trial", index)
    assert cut.kind in {"exact", "near"} and cut.decisive
    payload = hm.build_payload(full)
    assert payload["verdict"] == "reported" and "Philstar" in payload["explanation"]
    assert payload["headline_match"]["matched_url"].startswith("https://www.philstar.com")


def test_filipino_alias_claim_matches_english_headline(tmp_path):
    index = _index(tmp_path, PHIL)
    decision = _match("VP Sara haharap sa impeachment trial Dec. 4 witness stand", index)
    assert decision.decisive and decision.best.publisher == "philstar.com"


def test_two_independent_outlets_become_supported(tmp_path):
    index = _index(tmp_path, PHIL, GMA)
    decision = _match("Sara Duterte to testify in impeachment trial on Dec. 4", index)
    assert decision.decisive and decision.independent_count == 2
    payload = hm.build_payload(decision)
    assert payload["verdict"] == "supported" and "Reported by" in payload["explanation"]
    assert len(decision.also_reported_by) == 1


def test_short_selection_needs_two_outlets(tmp_path):
    only_one = _match("Sara Duterte witness stand impeachment", _index(tmp_path, PHIL))
    assert only_one.decisive is False and "short_selection" in only_one.warnings


def test_changed_number_is_altered_not_approved(tmp_path):
    index = _index(tmp_path, RICE)
    decision = _match("Senate approves P45 rice subsidy for poor families", index)
    assert decision.kind == "altered" and decision.decisive
    assert decision.differences[0] == {"field": "number", "claim_value": "45", "published_value": "20"}
    payload = hm.build_payload(decision)
    assert payload["verdict"] == "contradicted" and "altered headline" in payload["explanation"]
    assert payload["evidence"][0]["relevance"] == "contradicting"


@pytest.mark.parametrize("claim,field", [
    ("House rejects P20 rice subsidy for poor families", "outcome"),
    ("Senate does not approve P20 rice subsidy for poor families", "negation"),
])
def test_outcome_and_negation_changes_are_altered(tmp_path, claim, field):
    decision = _match(claim, _index(tmp_path, RICE))
    assert decision.kind == "altered"
    assert field in {d["field"] for d in decision.differences}


def test_changed_person_is_altered(tmp_path):
    decision = _match("Rodrigo Duterte to take witness stand in impeachment trial on Dec. 4", _index(tmp_path, PHIL))
    assert decision.kind == "altered" and decision.differences[0]["field"] == "person"


def test_unrelated_story_is_not_a_match(tmp_path):
    decision = _match("Typhoon signal raised over Batanes as storm approaches", _index(tmp_path, PHIL, RICE))
    assert decision.kind == "none" and decision.decisive is False


def test_fact_check_headline_repeating_claim_is_contradicted(tmp_path):
    fc = _row("FACT CHECK: Senate approves P20 rice subsidy FALSE", "https://verafiles.org/articles/rice-subsidy-false",
              tier="fact_checker")
    fc["is_fact_check"], fc["fc_rating"] = True, "false"
    decision = _match("Senate approves P20 rice subsidy for poor families", _index(tmp_path, fc))
    assert decision.kind == "fact_check" and decision.decisive
    payload = hm.build_payload(decision)
    assert payload["verdict"] == "contradicted" and "Rated false" in payload["explanation"]
    # When an outlet also reports the text as is, the evidence conflicts: the full pipeline must weigh it.
    conflicting = _match("Senate approves P20 rice subsidy for poor families", _index(tmp_path / "c", RICE, fc))
    assert conflicting.decisive is False and "conflicting_headlines" in conflicting.warnings


def test_unrated_fact_check_article_is_not_support(tmp_path):
    fc = _row("Senate approves P20 rice subsidy for poor families explained", "https://www.tsek.ph/rice-explained",
              tier="fact_checker")
    fc["is_fact_check"] = True
    decision = _match("Senate approves P20 rice subsidy for poor families", _index(tmp_path, fc))
    assert decision.decisive is False


def test_opinion_sections_never_match(tmp_path):
    opinion = _row(RICE["title"], "https://www.philstar.com/opinion/2026/11/30/9/rice", section="opinion")
    assert _match("Senate approves P20 rice subsidy for poor families", _index(tmp_path, opinion)).decisive is False


def test_old_headline_is_flagged_as_recirculated(tmp_path):
    old = _row(RICE["title"], "https://www.philstar.com/nation/2026/09/01/5/rice", published="2026-09-01")
    decision = _match("Senate approves P20 rice subsidy for poor families", _index(tmp_path, old))
    assert decision.kind == "old" and decision.decisive
    payload = hm.build_payload(decision)
    assert "may be recirculated" in payload["warnings"][0]


def test_high_stakes_needs_two_independent_outlets(tmp_path):
    one = _row("Senator died in Cebu hospital after long illness", "https://www.philstar.com/nation/2026/11/30/7/senator-dies")
    two = _row("Senator died in Cebu hospital after long illness, family says", "https://www.rappler.com/nation/senator-dies/")
    claim = "Senator died in Cebu hospital after long illness"
    single = _match(claim, _index(tmp_path, one))
    assert single.decisive is False and "high_stakes_single_outlet" in single.warnings
    both = _match(claim, _index(tmp_path / "two", one, two))
    assert both.decisive and both.independent_count == 2


# ---------- page context ----------

def _page(url, selection=True, title="Sara to testify in impeachment trial"):
    return SimpleNamespace(url=url, title=title, site_name="Philstar", published_time="2026-11-30", selection_in_article=selection)


def test_page_context_selection_inside_article_matches(tmp_path):
    ctx = _page("https://www.philstar.com/headlines/2026/11/30/9/page")
    decision = _match("Prosecutors said cross examination will be rigorous for the witness", _index(tmp_path), page_context=ctx)
    assert decision.decisive and decision.via == "page" and decision.best.publisher == "philstar.com"


def test_page_context_ignored_outside_article_or_untrusted(tmp_path):
    claim = "Prosecutors said cross examination will be rigorous for the witness"
    outside = _match(claim, _index(tmp_path / "a"), page_context=_page("https://www.philstar.com/x/1", selection=False))
    assert outside.decisive is False
    untrusted = _match(claim, _index(tmp_path / "b"), page_context=_page("https://evil.example.com/x"))
    assert untrusted.decisive is False


# ---------- fallbacks and judge ----------

def test_search_fallback_used_when_index_is_empty(tmp_path, monkeypatch):
    async def fake_search(focus, deadline):
        return [hm.candidate_from_row(RICE, via="search")]

    monkeypatch.setattr(hm, "_search_candidates", fake_search)
    decision = _match("Senate approves P20 rice subsidy for poor families", _index(tmp_path))
    assert decision.decisive and decision.via == "search"


def test_judge_confirms_paraphrase_but_cannot_override_differences(tmp_path, monkeypatch):
    paraphrase = _row("Senate OKs P20 rice subsidy for poor families", "https://www.rappler.com/nation/rice-ok/")
    index = _index(tmp_path, paraphrase)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    calls = []

    async def fake_judge(focus, candidates, budget):
        calls.append([c.title for c in candidates])
        return {c.key for c in candidates}

    monkeypatch.setattr(hm, "judge_paraphrases", fake_judge)
    claim = "Senate approves P20 rice subsidy for poor families"
    decision = _match(claim, index, budget=GeminiCallBudget(3))
    assert calls == [["Senate OKs P20 rice subsidy for poor families"]]  # borderline wording went to the judge
    assert decision.kind == "paraphrase" and decision.decisive

    # Without a judge confirmation the borderline wording is not approved.
    async def reject_all(focus, candidates, budget):
        return set()

    monkeypatch.setattr(hm, "judge_paraphrases", reject_all)
    assert _match(claim, index, budget=GeminiCallBudget(3)).decisive is False

    # A detail difference found by the code stays "altered" even if a judge would say "same report".
    async def confirm_all(focus, candidates, budget):
        return {c.key for c in candidates}

    monkeypatch.setattr(hm, "judge_paraphrases", confirm_all)
    altered = _match("Senate approves P45 rice subsidy for poor families", _index(tmp_path / "x", RICE), budget=GeminiCallBudget(3))
    assert altered.kind == "altered"


def test_judge_budget_is_extra_and_respects_flag(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    budget = GeminiCallBudget(3)
    cand = hm.candidate_from_row(RICE)

    async def boom(*a, **k):
        raise ValueError("bad json")

    monkeypatch.setattr(hm, "generate_json", boom)
    assert asyncio.run(hm.judge_paraphrases("x y z", [cand], budget)) == set()
    assert budget.used == 1 and budget.max_calls == 4  # judge call is on top of the pipeline's 3
    monkeypatch.setitem(settings.VERDICT_POLICY["headline_match"], "use_llm_judge", False)
    assert asyncio.run(hm.judge_paraphrases("x y z", [cand], GeminiCallBudget(3))) == set()


def test_match_claim_never_raises(tmp_path, monkeypatch):
    class Broken:
        def search(self, *a, **k):
            raise RuntimeError("db down")

    decision = asyncio.run(hm.match_claim("Senate approves P20 rice subsidy for poor families", index=Broken(), today=TODAY))
    assert decision.decisive is False


def test_feed_rows_flow_into_the_matcher(tmp_path):
    raw = {"title": "Senate approves P20 rice subsidy for poor families | Philstar.com",
           "link": "https://www.philstar.com/nation/2026/11/30/3/rice-subsidy", "description": "", "published": "Mon, 30 Nov 2026 10:00:00 +0800",
           "categories": []}
    row = normalize_item(raw, "philstar.com", TODAY)
    decision = _match("Senate approves P20 rice subsidy for poor families", _index(tmp_path, row))
    assert decision.kind == "exact"


# ---------- lessons from the real-headline evaluation ----------

def test_unrelated_article_lead_cannot_approve_a_claim(tmp_path):
    """The lead of another story using the same words must not match a short claim."""
    other = _row("Palace comments on trial appearance of the Vice President",
                 "https://www.gmanetwork.com/news/9/palace/story/",
                 summary="Senate Impeachment Court will hear VP Sara testify and Senate witness stand details")
    real = _row("VP Sara will testify at Senate Impeachment Court on December 4",
                "https://www.mindanews.com/2026/11/sara-testify/", published="2026-11-29")
    decision = _match("VP Sara will testify at Senate Impeachment Court on December 11", _index(tmp_path, other, real))
    assert decision.kind == "altered" and decision.differences[0]["field"] == "date"


def test_claim_with_unsupported_outcome_word_is_not_approved_as_near(tmp_path):
    real = _row("Rodrigo Duterte pleads not guilty to crimes against humanity case before ICC",
                "https://www.rappler.com/world/duterte-pleads/")
    decision = _match("Duterte pleads not guilty as trial closes", _index(tmp_path, real))
    assert decision.decisive is False  # "closes" appears nowhere in the headline: needs a judge, never auto-approved


def test_new_outcome_pairs_are_detected():
    for claim, title, field in [
        ("Group lowers concerns on Bonifacio Day", "Group raises concerns on Bonifacio Day", "outcome"),
        ("Spanish right loses majority in key vote", "Spanish right wins majority in key vote", "outcome"),
        ("Trial closes as Duterte pleads", "Trial opens as Duterte pleads", "outcome"),
    ]:
        assert [d["field"] for d in diff_details(claim, title, "", TODAY)] == [field], claim


def test_truncated_headline_is_not_flagged_for_negation_it_left_out(tmp_path):
    real = _row("Rodrigo Duterte humarap sa unang araw ng kanyang paglilitis sa ICC; naghain ng not guilty plea",
                "https://www.gmanetwork.com/news/8/duterte/story/")
    decision = _match("Rodrigo Duterte humarap sa unang araw ng kanyang paglilitis sa ICC", _index(tmp_path, real))
    assert decision.decisive and decision.kind in {"exact", "near"}
    # ...but dropping a negation that is inside the copied part is still an alteration
    lotto = _row("PCSO Lotto Results: No winners of major jackpot draws on Monday, Nov. 30",
                 "https://www.gmanetwork.com/news/7/lotto/story/")
    assert _match("PCSO Lotto Results: winners of major jackpot draws on Monday, Nov. 30", _index(tmp_path / "l", lotto)).kind == "altered"


def test_analysis_titles_with_false_in_running_text_carry_no_rating():
    from services.feeds import detect_fact_check

    assert detect_fact_check("‘He’s coming home’: 20 months of false claims about Duterte’s ICC case", "fact_checker") == (True, "")
    assert detect_fact_check("FALSE: Marcos signed new martial law order", "fact_checker") == (True, "false")
    assert detect_fact_check("Fact check: Hindi totoo na nagbitiw si Marcos", "fact_checker") == (True, "false")
    assert detect_fact_check("Graphic on ICC convicting Duterte FAKE", "fact_checker") == (True, "false")
    assert detect_fact_check("MISLEADING: Rice price claim", "fact_checker") == (True, "misleading")
    assert detect_fact_check("Marcos denies false claims about rice", "national_news") == (False, "")


def test_old_fact_checks_stay_searchable_but_old_news_does_not(tmp_path):
    index = HeadlineIndex(tmp_path / "h.sqlite3")
    old_fc = _row("NO Marcos order for PH to rejoin ICC", "https://www.tsek.ph/no-marcos-order", published="2025-06-30", tier="fact_checker")
    old_fc["is_fact_check"], old_fc["fc_rating"] = True, "false"
    old_news = _row("Marcos order for PH to rejoin ICC rumored", "https://www.philstar.com/nation/2025/06/30/1/rumor", published="2025-06-30")
    index.upsert([old_fc, old_news])
    hits = index.search("Marcos order rejoin ICC", since=date(2025, 12, 1))
    assert [h["publisher"] for h in hits] == ["tsek.ph"]
    decision = asyncio.run(hm.match_claim("Marcos order for PH to rejoin ICC", index=index, today=TODAY))
    assert decision.kind == "fact_check" and decision.decisive


def test_shared_surname_headline_cannot_confirm_which_family_member(tmp_path):
    real = _row("Duterte pleads not guilty to crimes against humanity at ICC trial", "https://www.manilatimes.net/2026/03/duterte-pleads/")
    index = _index(tmp_path, real)
    assert _match("Sara Duterte pleads not guilty to crimes against humanity at ICC trial", index).decisive is False
    assert _match("Rodrigo Duterte pleads not guilty to crimes against humanity at ICC trial", index).decisive is False
    # a claim that names only the surname is fine
    assert _match("Duterte pleads not guilty to crimes against humanity at ICC trial", index).decisive is True


def test_short_full_headline_is_decisive_but_a_fragment_is_not(tmp_path):
    short_title = _row("Sara to testify in impeachment trial on December 4", "https://www.philstar.com/headlines/2026/11/29/9/short")
    index = _index(tmp_path, short_title)
    assert _match("Sara to testify in impeachment trial on December 4", index).decisive is True  # 4 content words, whole headline
    long_title = _row("House prosecutors: No special treatment for VP Sara on witness stand during trial",
                      "https://www.philstar.com/headlines/2026/11/30/8/long")
    fragment = _match("VP Sara witness stand trial", _index(tmp_path / "f", long_title))
    assert fragment.decisive is False and "short_selection" in fragment.warnings


def test_altered_date_is_shown_in_plain_words(tmp_path):
    decision = _match("Sara to testify in impeachment trial on December 9",
                      _index(tmp_path, _row("Sara to testify in impeachment trial on December 4",
                                            "https://www.philstar.com/headlines/2026/11/29/9/short")))
    assert decision.kind == "altered"
    assert "Dec 4, 2026" in hm.build_payload(decision)["explanation"]


def test_claimed_year_that_the_publication_date_contradicts_is_altered(tmp_path):
    real = _row("Midwife slain, nurse injured in Central Mindanao gun attacks",
                "https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain", published="2026-11-30")
    index = _index(tmp_path, real)
    assert _match("Midwife slain, nurse injured in gun attacks in Central Mindanao", index).decisive is True
    stale = _match("Midwife slain, nurse injured in gun attacks in Central Mindanao in 2022", index)
    assert stale.kind == "altered" and stale.differences[0] == {
        "field": "date", "claim_value": "2022", "published_value": "2026-11-30"}
    # the headline itself naming that year is not a conflict
    named = _row("Midwife slain, nurse injured in Central Mindanao gun attacks recalled in 2022 probe",
                 "https://www.rappler.com/nation/recalled-2022/", published="2026-11-30")
    assert _match("Midwife slain, nurse injured in gun attacks in Central Mindanao in 2022", _index(tmp_path / "n", named)).kind != "altered"


def test_place_the_headline_never_mentions_is_not_approved(tmp_path):
    real = _row("Midwife slain, nurse injured in Central Mindanao gun attacks",
                "https://www.philstar.com/nation/2026/11/30/2573700/midwife-slain", published="2026-11-30")
    long_claim = "Midwife slain, nurse injured in gun attacks in Cebu City"
    decision = _match(long_claim, _index(tmp_path, real))
    assert decision.decisive is False or decision.kind == "altered"
    assert decision.kind != "exact" and not (decision.decisive and decision.kind in {"near", "exact", "paraphrase"})
    # the place the headline does name is fine
    assert _match("Midwife slain, nurse injured in gun attacks in Central Mindanao", _index(tmp_path / "ok", real)).decisive is True


def test_related_fact_check_makes_a_plain_match_defer_to_the_full_pipeline(tmp_path):
    official = _row("DOH advisory: Davao City polio vaccination suspended on Nov 21", "https://doh.gov.ph/news/polio-suspended",
                    published="2026-11-21")
    fc = _row("FACT CHECK: Davao City polio immunization was not suspended", "https://verafiles.org/articles/davao-polio",
              published="2026-11-22", tier="fact_checker")
    fc["is_fact_check"] = True  # the rating sits in the article body, not in the headline
    claim = "DOH advisory: Davao City polio vaccination suspended on Nov 21"
    assert _match(claim, _index(tmp_path / "a", official)).decisive is True
    deferred = _match(claim, _index(tmp_path / "b", official, fc))
    assert deferred.decisive is False and "related_fact_check" in deferred.warnings
