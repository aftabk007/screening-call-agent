"""Command line.

  python -m screening serve [--port 8000]
  python -m screening live --personas N6,K3,W3 [--version v1] [--agent gemini|scripted] [--no-score]
  python -m screening fleet --version v1 [--agent gemini|scripted] [--no-score] | --resume <run dir>
  python -m screening score <run dir> --out scores_repeat.jsonl     (model calls: one per client)
  python -m screening rescore <run dir> [--scores scores.jsonl]     (offline, no model calls)
  python -m screening audit <old run dir> <new run dir>             (offline)
  python -m screening latency <live run dir>                        (offline)
  python -m screening budget
  python -m screening smoke                                         (one streamed model request)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from .budget import Budget
from .config import load_clients, load_personas

THINKING = os.environ.get("INTERVIEWER_THINKING", "minimal")


def _gemini():
    from .gemini import GeminiClient, load_key
    return GeminiClient(load_key(), Budget())


def _write_report(run_dir: Path, scores_file: str = "scores.jsonl") -> dict:
    from .report import build_report, render_markdown
    rep = build_report(run_dir, scores_file)
    stem = "report" if scores_file == "scores.jsonl" else "report-" + Path(scores_file).stem
    (run_dir / f"{stem}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    md = render_markdown(rep)
    (run_dir / f"{stem}.md").write_text(md)
    print(md)
    return rep


def cmd_serve(a) -> None:
    import uvicorn
    from .server import app
    uvicorn.run(app, host="127.0.0.1", port=a.port)


def cmd_smoke(a) -> None:
    from .agent import GeminiStreamAgent, run_live_turn
    from .compliance import Guard
    clients, personas = load_clients(), load_personas()
    client, persona = clients["talvessa_nursing"], personas["N1"]
    agent = GeminiStreamAgent(_gemini(), client, "v1", thinking=a.thinking, purpose="smoke")

    async def go():
        async for ev in run_live_turn(agent, Guard(client), persona.name, []):
            if ev["type"] == "done":
                t = ev["turn"]
                print(json.dumps({"topic": t["topic"], "said": t["text"], "latency": t["latency"],
                                  "usage": t["usage"]}, indent=1))
    asyncio.run(go())


def cmd_live(a) -> None:
    from .live import ServerThread, free_port, new_live_dir, run_call, save_live
    from .report import latency_report
    from .server import app
    clients, personas = load_clients(), load_personas()
    ids = [x.strip() for x in a.personas.split(",") if x.strip()]
    run_dir = new_live_dir(a.version, a.agent)
    budget = Budget()
    before = budget.used()

    async def go(url: str):
        results = []
        for pid in ids:
            p = personas[pid]
            if a.agent == "gemini" and budget.remaining() < a.min_budget:
                print(f"stop: only {budget.remaining()} Gemini requests left (need {a.min_budget} to start a call)")
                break
            print(f"call {pid} ({p.archetype}) ...", flush=True)
            r = await run_call(url, p, clients[p.client_id], a.version, a.agent, not a.no_score, a.pause)
            results.append(r)
            save_live(run_dir, [r])
            print(f"  ended_by={r['ended_by']} decision={r.get('decision')} errors={r['errors']}", flush=True)
            if r["errors"]:
                break
        return results

    if a.url:
        asyncio.run(go(a.url))
    else:
        port = free_port()
        with ServerThread(app, port):
            asyncio.run(go(f"ws://127.0.0.1:{port}/ws/call"))
    meta = {"prompt_version": a.version, "agent": a.agent, "thinking": THINKING, "personas": ids,
            "gemini_requests": budget.used() - before, "pause_s": a.pause,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    lat = latency_report(run_dir)
    (run_dir / "latency.json").write_text(json.dumps(lat, indent=1))
    print_latency(lat)
    print(f"saved: {run_dir}  (Gemini requests used: {meta['gemini_requests']})")


def print_latency(lat: dict) -> None:
    from .report import LATENCY_FIELDS
    s = lat["stats"]
    print(f"\n{lat['turns']} agent turns in {lat['calls']} calls ({lat['turns_with_retries']} turns with a retry, left out)")
    print("| What | p50 ms | p95 ms | max ms |\n|---|---|---|---|")
    for f, label in LATENCY_FIELDS:
        x = s[f]
        print(f"| {label} | {x['p50']} | {x['p95']} | {x['max']} |")
    for f in ("first_token_to_first_sentence_ms", "ws_and_server_overhead_ms"):
        print(f"| {f} | {s[f]['p50']} | {s[f]['p95']} | |")
    for f in ("prompt_tokens", "output_tokens", "thought_tokens"):
        print(f"| {f} | {s[f]['p50']} | {s[f]['p95']} | {s[f]['max']} |")


def cmd_fleet(a) -> None:
    from .agent import GeminiStreamAgent, ScriptedAgent
    from .fleet import init_state, new_run_dir, run_fleet
    from .gemini import DEFAULT_MODEL
    from .scoring import score_calls
    clients, personas = load_clients(), load_personas()
    if a.resume:
        run_dir = Path(a.resume)
        state = json.loads((run_dir / "state.json").read_text())
    else:
        run_dir = new_run_dir(a.version, a.agent)
        state = init_state(a.version, a.agent, DEFAULT_MODEL if a.agent == "gemini" else "none", clients, personas)
    version, agent_name = state["prompt_version"], state["agent"]
    budget = Budget()
    before = budget.used()
    gem = _gemini() if (agent_name == "gemini" or not a.no_score) else None

    def make_agent(client):
        if agent_name == "scripted":
            return ScriptedAgent(client)
        return GeminiStreamAgent(gem, client, version, thinking=THINKING)

    scorer = None if a.no_score else (lambda client, calls: score_calls(gem, client, calls, purpose="fleet_score"))
    print(f"run dir: {run_dir}")
    state = run_fleet(run_dir, state, clients, personas, make_agent, scorer, pause_s=a.pause)
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"gemini_requests": 0}
    meta.update({"prompt_version": version, "agent": agent_name, "model": state["model"], "thinking": THINKING,
                 "stopped": state.get("stopped"), "finished": state.get("finished")})
    meta["gemini_requests"] = meta.get("gemini_requests", 0) + budget.used() - before
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"Gemini requests for this run so far: {meta['gemini_requests']} (budget used: {budget.used()}/{budget.limit})")
    if (run_dir / "transcripts.jsonl").exists():
        _write_report(run_dir)


def cmd_score(a) -> None:
    from .report import load_jsonl
    from .scoring import score_calls
    clients, personas = load_clients(), load_personas()
    run_dir = Path(a.run)
    out_path = run_dir / a.out
    if out_path.exists():
        sys.exit(f"{out_path} exists; choose another --out")
    gem = _gemini()
    groups = defaultdict(list)
    only = set(a.clients.split(",")) if a.clients else None
    for rec in load_jsonl(run_dir / "transcripts.jsonl"):
        if only is None or rec["client_id"] in only:
            groups[rec["client_id"]].append(rec)
    for cid, recs in groups.items():
        calls = [{"call_id": r["persona_id"], "resume": personas[r["persona_id"]].resume, "turns": r["turns"]} for r in recs]
        scores = score_calls(gem, clients[cid], calls, purpose="rescore_model")
        with open(out_path, "a") as f:
            for r in recs:
                f.write(json.dumps({"persona_id": r["persona_id"], "client_id": cid, "prompt_version": r.get("prompt_version"),
                                    "score": scores.get(r["persona_id"])}, ensure_ascii=False) + "\n")
        print(f"{cid}: scored {sum(1 for r in recs if scores.get(r['persona_id']))}/{len(recs)}")
        time.sleep(a.pause)
    if only is None:
        _write_report(run_dir, a.out)


def cmd_rescore(a) -> None:
    _write_report(Path(a.run), a.scores)


def cmd_audit(a) -> None:
    from .audit import compare_runs
    from .report import build_report
    old, new = build_report(Path(a.old)), build_report(Path(a.new))
    res = compare_runs(old, new)
    ot, nt = old["totals"], new["totals"]
    lines = [f"## Fleet audit: {old['run']} ({old['meta'].get('prompt_version')}) vs {new['run']} ({new['meta'].get('prompt_version')})", "",
             "| Check | old | new |", "|---|---|---|"]
    for label, key in [("Decisions right (LLM scorer)", "decisions_right"), ("Wrong automatic decisions", "wrong_automatic"),
                       ("Sent to recruiter", "sent_to_recruiter"), ("Compliance problems the candidate heard", "spoken_compliance_problems"),
                       ("Compliance problems in model output (before guard)", "raw_compliance_problems"),
                       ("- forbidden questions", "forbidden_questions_raw"), ("- outcome / promise lines", "never_say_raw"),
                       ("- missing disclosures", "disclosure_missing_raw"), ("Guard blocks", "guard_blocks"),
                       ("Questions outside the client's script", "off_script_questions"),
                       ("Client style rule broken (no small talk)", "style_violations"),
                       ("Must-have questions not asked", "must_have_not_asked"),
                       ("Must-haves never really answered", "must_have_not_answered"),
                       ("Evidence quotes not found", "quotes_missing"), ("Avg agent turns per call", "avg_agent_turns"),
                       ("Avg words per agent turn", "avg_words_per_agent_turn")]:
        lines.append(f"| {label} | {ot[key]} | {nt[key]} |")
    lines += ["", f"**Verdict: {res['verdict']}**", ""]
    lines += [f"- {b}" for b in res["blockers"]]
    lines += [f"- warning: {w}" for w in res.get("warnings", [])]
    lines += ["", "Changes per persona:", ""]
    for c in res["changes"]:
        lines.append(f"- {c['persona_id']}: " + json.dumps({k: v for k, v in c.items() if k != 'persona_id'}, ensure_ascii=False))
    md = "\n".join(lines) + "\n"
    out = Path(a.new) / f"audit-vs-{Path(a.old).name}"
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    out.with_suffix(".md").write_text(md)
    print(md)


def cmd_latency(a) -> None:
    from .report import latency_report
    lat = latency_report(Path(a.run))
    print_latency(lat)


def cmd_budget(a) -> None:
    b = Budget()
    print(f"Gemini requests used: {b.used()} / {b.limit}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m screening")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8000); s.set_defaults(f=cmd_serve)
    s = sub.add_parser("smoke"); s.add_argument("--thinking", default=THINKING); s.set_defaults(f=cmd_smoke)
    s = sub.add_parser("live"); s.add_argument("--personas", required=True); s.add_argument("--version", default="v1")
    s.add_argument("--agent", default="gemini", choices=["gemini", "scripted"]); s.add_argument("--no-score", action="store_true")
    s.add_argument("--pause", type=float, default=4.0); s.add_argument("--url")
    s.add_argument("--min-budget", type=int, default=8, help="do not start a call with fewer requests left")
    s.set_defaults(f=cmd_live)
    s = sub.add_parser("fleet"); s.add_argument("--version", default="v1"); s.add_argument("--agent", default="gemini", choices=["gemini", "scripted"])
    s.add_argument("--no-score", action="store_true"); s.add_argument("--resume"); s.add_argument("--pause", type=float, default=4.0)
    s.set_defaults(f=cmd_fleet)
    s = sub.add_parser("score"); s.add_argument("run"); s.add_argument("--out", required=True); s.add_argument("--pause", type=float, default=4.0)
    s.add_argument("--clients", help="comma-separated client ids (default: all)")
    s.set_defaults(f=cmd_score)
    s = sub.add_parser("rescore"); s.add_argument("run"); s.add_argument("--scores", default="scores.jsonl"); s.set_defaults(f=cmd_rescore)
    s = sub.add_parser("audit"); s.add_argument("old"); s.add_argument("new"); s.set_defaults(f=cmd_audit)
    s = sub.add_parser("latency"); s.add_argument("run"); s.set_defaults(f=cmd_latency)
    s = sub.add_parser("budget"); s.set_defaults(f=cmd_budget)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
