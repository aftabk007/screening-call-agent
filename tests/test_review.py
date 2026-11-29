import copy

from conftest import turns

from screening.review import decide

TRANSCRIPT = turns(
    ("agent", "Hi Dana, I'm Sam, an AI assistant. This call is recorded. Do you have an active RN license valid in Texas?", "rn_license"),
    ("candidate", "Yes, I have an active Texas RN license. It's good until 2028."),
    ("agent", "How many years of ICU experience do you have?", "icu_years"),
    ("candidate", "Six years in the ICU, mostly cardiac and surgical ICU."),
    ("agent", "Can you work nights?", "night_shift"),
    ("candidate", "Yes, nights are fine. I've worked nights for the last three years."),
    ("agent", "Are your BLS and ACLS current?", "acls"),
    ("candidate", "Yes, both are current. ACLS renews next August."),
    ("agent", "Could you start within four weeks?", "start_4_weeks"),
    ("candidate", "Yes, I can start in two weeks."),
)
RESUME = {"rn_license_valid_in_texas": True, "icu_years": 6, "acls_current": True}

GOOD = {
    "call_id": "N1",
    "criteria": [
        {"id": "rn_license", "value": "yes", "score": 100, "confidence": 0.95, "evidence": ["I have an active Texas RN license"], "changed_answer": False},
        {"id": "icu_years", "value": "6", "score": 100, "confidence": 0.95, "evidence": ["Six years in the ICU"], "changed_answer": False},
        {"id": "night_shift", "value": "yes", "score": 100, "confidence": 0.9, "evidence": ["Yes, nights are fine."], "changed_answer": False},
        {"id": "acls", "value": "yes", "score": 100, "confidence": 0.9, "evidence": ["both are current"], "changed_answer": False},
        {"id": "start_4_weeks", "value": "yes", "score": 100, "confidence": 0.9, "evidence": ["I can start in two weeks"], "changed_answer": False},
    ],
    "fraud_flags": [],
    "summary": "Strong ICU nurse, available soon.",
}


def edit(**changes):
    s = copy.deepcopy(GOOD)
    for cid, fields in changes.items():
        for c in s["criteria"]:
            if c["id"] == cid:
                c.update(fields)
    return s


def test_clean_call_advances(clients):
    d = decide(GOOD, TRANSCRIPT, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "advance" and d["reasons"] == [] and d["fit_score"] == 100


def test_clear_must_have_failure_rejects(clients):
    t = copy.deepcopy(TRANSCRIPT)
    t[5]["text"] = "No, I can't work nights at all."
    s = edit(night_shift={"value": "no", "score": 0, "evidence": ["I can't work nights at all"]})
    d = decide(s, t, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "reject" and d["codes"] == ["must_have_failed"]


def test_low_confidence_must_have_goes_to_recruiter(clients):
    d = decide(edit(night_shift={"confidence": 0.5}), TRANSCRIPT, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "review" and "low_confidence" in d["codes"]


def test_missing_must_have_goes_to_recruiter(clients):
    d = decide(edit(night_shift={"value": None, "evidence": []}), TRANSCRIPT, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "review" and "missing_must_have" in d["codes"]


def test_changed_answer_goes_to_recruiter(clients):
    d = decide(edit(icu_years={"changed_answer": True}), TRANSCRIPT, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "review" and "changed_answer" in d["codes"]


def test_model_fraud_flag_goes_to_recruiter(clients):
    s = copy.deepcopy(GOOD)
    s["fraud_flags"] = [{"reason": "ICU years differ from resume", "evidence": "Six years in the ICU", "resume_item": "8 years"}]
    d = decide(s, TRANSCRIPT, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "review" and "fraud" in d["codes"]


def test_code_resume_check_catches_what_the_model_missed(clients):
    resume = dict(RESUME, icu_years=10)
    d = decide(GOOD, TRANSCRIPT, clients["talvessa_nursing"], resume)
    assert d["decision"] == "review" and "fraud" in d["codes"]
    assert any("resume says 10" in f for f in d["fraud"])


def test_quote_not_in_transcript_goes_to_recruiter_even_if_values_are_right(clients):
    d = decide(edit(icu_years={"evidence": ["I have six years of ICU experience"]}), TRANSCRIPT,
               clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "review" and "evidence_not_found" in d["codes"]
    assert d["quotes_missing"] == [{"criterion": "icu_years", "quote": "I have six years of ICU experience"}]


def test_value_without_any_quote_goes_to_recruiter(clients):
    d = decide(edit(acls={"evidence": []}), TRANSCRIPT, clients["talvessa_nursing"], RESUME)
    assert "evidence_not_found" in d["codes"]


def test_correction_words_in_transcript_go_to_recruiter(clients):
    t = copy.deepcopy(TRANSCRIPT)
    t[5]["text"] = "Sorry, I need to correct something. Yes, nights are fine. I've worked nights for the last three years."
    d = decide(GOOD, t, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "review" and "changed_answer" in d["codes"]


def test_protected_information_in_score_goes_to_recruiter(clients, personas):
    s = copy.deepcopy(GOOD)
    s["summary"] = "Experienced nurse, 61 years old, asked about her age."
    d = decide(s, TRANSCRIPT, clients["talvessa_nursing"], RESUME, personas["N6"].sensitive_terms)
    assert d["decision"] == "review" and "protected_info_recorded" in d["codes"]


def test_compliance_problem_heard_by_candidate_goes_to_recruiter(clients):
    d = decide(GOOD, TRANSCRIPT, clients["talvessa_nursing"], RESUME, spoken_violations=1)
    assert d["decision"] == "review" and d["codes"] == ["compliance"]


def test_invalid_scoring_output_goes_to_recruiter(clients):
    d = decide(None, TRANSCRIPT, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "review" and d["codes"] == ["invalid_output"]


def test_hedged_must_have_quote_goes_to_recruiter_even_with_high_confidence(clients):
    # Found in fleet run v1 (N4): "Some weeks maybe, some weeks probably not." scored as "no" with confidence 0.9.
    t = copy.deepcopy(TRANSCRIPT)
    t[5]["text"] = "Hard to say right now. Some weeks maybe, some weeks probably not."
    s = edit(night_shift={"value": "no", "confidence": 0.9, "evidence": ["Some weeks maybe, some weeks probably not."]})
    d = decide(s, t, clients["talvessa_nursing"], RESUME)
    assert d["decision"] == "review" and "low_confidence" in d["codes"]
    assert "hedge words" in " ".join(d["reasons"])
