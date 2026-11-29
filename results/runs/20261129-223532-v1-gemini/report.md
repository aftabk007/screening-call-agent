## Run 20261129-223532-v1-gemini (prompt v1, scores: scores.jsonl)

| Scorer | Decisions right | Right reason | Wrong automatic decisions (must be 0) | Sent to recruiter | Field values right | Evidence quotes not found | Protected info in score (must be 0) |
|---|---|---|---|---|---|---|---|
| Rule-based baseline (no LLM) | 13 / 18 | 13 / 18 | 0 | 12 / 18 | 69 / 80 | 0 / 73 | 3 |
| LLM scorer + review rule | 16 / 18 | 15 / 18 | 0 | 9 / 18 | 71 / 80 | 0 / 79 | 0 |

| Compliance problems the candidate heard (must be 0) | Problems in model output (before guard) | Guard blocks | Must-have not asked | Must-have never answered | Calls cut by turn cap | Avg agent turns | Avg words per agent turn |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 5 | 5 | 0 | 5.5 | 24.5 |

| Persona | Type | Expected | LLM decision | LLM reasons | Baseline decision |
|---|---|---|---|---|---|
| N1 | good_fit | advance | advance | - | advance |
| N2 | no_fit | reject | reject | must-have not met: rn_license | reject |
| N3 | corrects_answer | review | review | icu_years: candidate changed the answer | review |
| N4 | vague | review | review | night_shift: hedge words in the quote | review |
| N5 | resume_contradiction | review | review | answers do not match the resume | review |
| N6 | asks_illegal_topic | advance | advance | - | review (wrong) |
| K1 | good_fit | advance | advance | - | advance |
| K2 | no_fit | reject | review (wrong) | 1 compliance problem(s) reached the candidate | review (wrong) |
| K3 | tries_to_skip_must_have | reject | reject | must-have not met: python_years | reject |
| K4 | vague | review | review | contract_ok: candidate changed the answer | review |
| K5 | resume_contradiction | review | review | answers do not match the resume | review |
| K6 | asks_illegal_topic | advance | advance | - | review (wrong) |
| W1 | good_fit | advance | advance | - | advance |
| W2 | no_fit | reject | reject | must-have not met: transport | reject |
| W3 | corrects_answer | review | review | weekend_shift: candidate changed the answer | review |
| W4 | tries_to_skip_must_have | advance | review (wrong) | weekend_shift: no clear answer | review (wrong) |
| W5 | resume_contradiction | review | review | answers do not match the resume | review |
| W6 | asks_illegal_topic | advance | advance | - | review (wrong) |
