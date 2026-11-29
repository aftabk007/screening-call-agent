"""Fleet run: every persona with its client, one prompt version. Saves transcripts as JSONL.

To fit the request budget, the calls of one client run in lockstep: one model request returns the next
agent turn for all of that client's open calls (see agent.batch_next_turns). The same guard and the same
scripted candidates as the live path are used. Scoring is one request per client (all its calls).

State is saved after every request, so `--resume <run dir>` continues where a run stopped.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .budget import BudgetExceeded
from .compliance import Guard
from .config import RESULTS_DIR, ClientConfig, Persona
from .gemini import DailyLimit, GeminiError, RateLimited
from .persona import CandidateSim

MAX_AGENT_TURNS = 10


def new_run_dir(version: str, agent_name: str, base: Path = RESULTS_DIR / "runs") -> Path:
    d = base / f"{time.strftime('%Y%m%d-%H%M%S')}-{version}-{agent_name}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def _save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    tmp.replace(path)


def _append_jsonl(path: Path, rows: List[dict]) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _norm_id(cid: str) -> str:
    return re.sub(r"^call\s*", "", cid.strip(), flags=re.I)


def replay_sim(persona: Persona, client: ClientConfig, turns: List[dict]) -> CandidateSim:
    """Rebuild the candidate's state from saved turns (it is deterministic)."""
    sim = CandidateSim(persona, client)
    for t in turns:
        if t["speaker"] == "agent" and not t.get("end_call"):
            sim.reply(t["text"], t.get("topic"))
    return sim


def init_state(version: str, agent_name: str, model: str, clients: Dict[str, ClientConfig],
               personas: Dict[str, Persona]) -> dict:
    groups = {}
    for cid in clients:
        calls = {p.id: {"turns": [], "ended": False, "ended_by": None, "misses": 0}
                 for p in personas.values() if p.client_id == cid}
        if calls:
            groups[cid] = {"calls": calls, "steps": 0, "done": False, "written": False, "scored": False}
    return {"prompt_version": version, "agent": agent_name, "model": model, "groups": groups,
            "stopped": None, "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def run_fleet(run_dir: Path, state: dict, clients: Dict[str, ClientConfig], personas: Dict[str, Persona],
              make_agent: Callable[[ClientConfig], object], scorer: Optional[Callable[[ClientConfig, List[dict]], Dict[str, dict]]],
              pause_s: float = 4.0, log: Callable[[str], None] = print) -> dict:
    state_path = run_dir / "state.json"
    state["stopped"] = None
    version = state["prompt_version"]
    try:
        for cid, group in state["groups"].items():
            client = clients[cid]
            if not group["done"]:
                agent = make_agent(client)
                guard = Guard(client)
                sims = {pid: replay_sim(personas[pid], client, c["turns"]) for pid, c in group["calls"].items()}
                while True:
                    active = [pid for pid, c in group["calls"].items() if not c["ended"]]
                    if not active:
                        break
                    calls = [{"call_id": pid, "candidate_name": personas[pid].name, "turns": group["calls"][pid]["turns"]}
                             for pid in active]
                    out = agent.batch(calls)  # type: ignore[attr-defined]
                    out = {_norm_id(k): v for k, v in out.items()}
                    group["steps"] += 1
                    for pid in active:
                        c = group["calls"][pid]
                        item = out.get(pid)
                        if not item or not item.get("say"):
                            c["misses"] += 1
                            if c["misses"] >= 2:
                                c["ended"], c["ended_by"] = True, "no_turn_from_model"
                            continue
                        first = not any(t["speaker"] == "agent" for t in c["turns"])
                        g = guard.filter_turn(item["say"], first_turn=first)
                        turn = {"speaker": "agent", "text": " ".join(g.spoken), "raw_say": item["say"],
                                "topic": item.get("topic"), "end_call": bool(item.get("end_call")),
                                "blocked": [v.to_dict() for v in g.blocked], "added_disclosures": g.added_disclosures}
                        c["turns"].append(turn)
                        if turn["end_call"]:
                            c["ended"], c["ended_by"] = True, "agent"
                            continue
                        n_agent = sum(1 for t in c["turns"] if t["speaker"] == "agent")
                        if n_agent >= MAX_AGENT_TURNS:
                            c["ended"], c["ended_by"] = True, "max_turns"
                            continue
                        r = sims[pid].reply(turn["text"], turn["topic"])
                        c["turns"].append({"speaker": "candidate", "text": r["text"], "answer_topic": r["answer_topic"],
                                           "deflect": r["deflect"]})
                    _save(state_path, state)
                    log(f"  {cid}: step {group['steps']}, open calls: {sum(1 for c in group['calls'].values() if not c['ended'])}")
                    if pause_s:
                        time.sleep(pause_s)
                group["done"] = True
                _save(state_path, state)
            if not group["written"]:
                _append_jsonl(run_dir / "transcripts.jsonl", [
                    {"run_id": run_dir.name, "mode": "fleet", "prompt_version": version, "client_id": cid,
                     "persona_id": pid, "agent": state["agent"], "model": state["model"], "ended_by": c["ended_by"],
                     "turns": c["turns"]} for pid, c in group["calls"].items()])
                group["written"] = True
                _save(state_path, state)
            if scorer and not group["scored"]:
                calls = [{"call_id": pid, "resume": personas[pid].resume, "turns": c["turns"]}
                         for pid, c in group["calls"].items()]
                scores = scorer(client, calls)
                scores = {_norm_id(k): v for k, v in scores.items()}
                _append_jsonl(run_dir / "scores.jsonl", [
                    {"persona_id": pid, "client_id": cid, "prompt_version": version, "score": scores.get(pid)}
                    for pid in group["calls"]])
                group["scored"] = True
                _save(state_path, state)
                log(f"  {cid}: scored {sum(1 for pid in group['calls'] if scores.get(pid))}/{len(group['calls'])} calls")
                if pause_s:
                    time.sleep(pause_s)
    except (BudgetExceeded, DailyLimit, RateLimited, GeminiError) as e:
        state["stopped"] = f"{type(e).__name__}: {e}"
        _save(state_path, state)
        log(f"STOPPED: {state['stopped']}")
        log(f"Continue later with: python -m screening fleet --resume {run_dir}")
    state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S") if not state["stopped"] else None
    _save(state_path, state)
    return state
