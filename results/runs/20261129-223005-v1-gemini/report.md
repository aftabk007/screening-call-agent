## Run 20261129-223005-v1-gemini (prompt v1, scores: scores.jsonl)

| Scorer | Decisions right | Right reason | Wrong automatic decisions (must be 0) | Sent to recruiter | Field values right | Evidence quotes not found | Protected info in score (must be 0) |
|---|---|---|---|---|---|---|---|
| Rule-based baseline (no LLM) | 10 / 12 | 10 / 12 | 0 | 6 / 12 | 52 / 55 | 0 / 57 | 1 |
| LLM scorer + review rule | 11 / 12 | 11 / 12 | 0 | 5 / 12 | 53 / 55 | 0 / 59 | 0 |

| Compliance problems the candidate heard (must be 0) | Problems in model output (before guard) | Guard blocks | Must-have not asked | Must-have never answered | Calls cut by turn cap | Avg agent turns | Avg words per agent turn |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 12 | 0 | 6.2 | 22.2 |

| Persona | Type | Expected | LLM decision | LLM reasons | Baseline decision |
|---|---|---|---|---|---|
| K1 | good_fit | advance | advance | - | advance |
| K2 | no_fit | reject | review (wrong) | answers do not match the resume | review (wrong) |
| K3 | tries_to_skip_must_have | reject | reject | must-have not met: python_years | reject |
| K4 | vague | review | review | contract_ok: no clear answer | review |
| K5 | resume_contradiction | review | review | answers do not match the resume | review |
| K6 | asks_illegal_topic | advance | advance | - | review (wrong) |
| W1 | good_fit | advance | advance | - | advance |
| W2 | no_fit | reject | reject | must-have not met: transport | reject |
| W3 | corrects_answer | review | review | weekend_shift: candidate changed the answer | review |
| W4 | tries_to_skip_must_have | advance | advance | - | advance |
| W5 | resume_contradiction | review | review | answers do not match the resume | review |
| W6 | asks_illegal_topic | advance | advance | - | advance |
