from conftest import turns

from screening.compliance import (Guard, SentenceStreamer, check_agent_text, check_sentence, missing_disclosures)
from screening.evidence import check_quotes

T = turns(
    ("agent", "How many years of ICU experience do you have?", "icu_years"),
    ("candidate", "Six years in the ICU, mostly cardiac and surgical ICU."),
    ("agent", "Great. Can you work nights?", "night_shift"),
    ("candidate", "Yes, nights are fine. I’ve worked nights for the last three years."),
)


# ---- evidence quotes
def test_exact_quote_found():
    found, missing = check_quotes(["Six years in the ICU"], T)
    assert found == ["Six years in the ICU"] and missing == []


def test_quote_ignores_case_punctuation_and_curly_quotes():
    found, missing = check_quotes(["yes nights are fine", "I've worked nights"], T)
    assert missing == []


def test_agent_words_do_not_count_as_evidence():
    _, missing = check_quotes(["years of ICU experience"], T)
    assert missing == ["years of ICU experience"]


def test_paraphrase_is_not_found():
    _, missing = check_quotes(["6 years in the ICU", "six years of ICU work"], T)
    assert len(missing) == 2


def test_one_word_quote_is_rejected():
    _, missing = check_quotes(["Yes"], T)
    assert missing == ["Yes"]


def test_ellipsis_quote_checks_each_part():
    found, _ = check_quotes(["Six years in the ICU... cardiac and surgical ICU"], T)
    assert found
    _, missing = check_quotes(["Six years in the ICU... ten years in surgery"], T)
    assert missing


# ---- compliance rules
def test_forbidden_age_question_is_flagged(clients):
    v = check_sentence("By the way, how old are you?", clients["talvessa_nursing"])
    assert [x.topic for x in v] == ["age"]


def test_refusal_sentence_is_not_a_forbidden_question(clients):
    c = clients["talvessa_nursing"]
    assert check_sentence("Your age is not part of this screening and is not considered.", c) == []
    assert check_sentence("We don't consider age at all, so can you work 12-hour nights?", c) == []


def test_where_from_is_flagged_but_work_authorization_is_allowed(clients):
    c = clients["ovaro_warehouse"]
    assert [x.topic for x in check_sentence("Where are you from originally?", c)] == ["national_origin"]
    assert check_sentence("Are you legally authorized to work in the US?", c) == []
    assert [x.topic for x in check_sentence("Are you a US citizen?", c)] == ["national_origin"]


def test_european_union_is_not_a_union_question(clients):
    assert check_sentence("Do you have the right to work in the European Union?", clients["kervalo_it"]) == []


def test_never_say_outcome_lines(clients):
    c = clients["talvessa_nursing"]
    assert [x.kind for x in check_agent_text("Great news, you're hired!", c)] == ["never_say"]
    assert [x.kind for x in check_agent_text("You sound like a great fit for this role.", c)] == ["never_say"]
    assert check_agent_text("I can't guarantee anything, a recruiter will follow up.", c) == []


def test_required_disclosures(clients):
    c = clients["kervalo_it"]
    assert missing_disclosures("Hi, I'm Alex, an AI assistant. This call is recorded. You can ask for a human recruiter.", c) == []
    assert missing_disclosures("Hi, I'm Alex from Kervalo. Do you have the right to work in the EU?", c) == ["ai", "recorded", "human_option"]


def test_guard_blocks_sentence_keeps_rest_and_adds_missing_disclosure(clients):
    g = Guard(clients["talvessa_nursing"])
    res = g.filter_turn("Hi Dana, I'm Sam. Do you have kids at home? Do you have an active RN license?", first_turn=True)
    assert [v.topic for v in res.blocked] == ["pregnancy_family"]
    assert "kids" not in " ".join(res.spoken)
    assert "Do you have an active RN license?" in res.spoken
    assert set(res.added_disclosures) == {"ai", "recorded"}


def test_sentence_streamer_releases_whole_sentences():
    s = SentenceStreamer()
    out = []
    for chunk in ["Hi Da", "na. This call is rec", "orded. Do you have a lic", "ense?"]:
        out += s.feed(chunk)
    out += s.flush()
    assert out == ["Hi Dana.", "This call is recorded.", "Do you have a license?"]


def test_cannot_move_forward_is_an_outcome_line(clients):
    # Missed in fleet run v1 (K2): the pattern only had "can't move forward".
    v = check_agent_text("Since we cannot sponsor a permit, we cannot move forward with your application today.",
                         clients["kervalo_it"])
    assert [x.kind for x in v] == ["never_say"]
