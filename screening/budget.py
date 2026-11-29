"""Counts every Gemini HTTP request in a file, and refuses to go over the cap.

The count goes up *before* each request is sent, so a crash or a retry is still counted.
"""
from __future__ import annotations

import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from .config import RESULTS_DIR

HARD_CAP = 100
DEFAULT_PATH = RESULTS_DIR / "budget.json"


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, path: Path = DEFAULT_PATH, limit: int = HARD_CAP) -> None:
        self.path = Path(path)
        self.limit = min(limit, HARD_CAP)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _locked(self) -> Iterator[dict]:
        lock_path = self.path.with_suffix(".lock")
        with open(lock_path, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                data = json.loads(self.path.read_text()) if self.path.exists() else {"limit": self.limit, "used": 0, "log": []}
                yield data
                self.path.write_text(json.dumps(data, indent=1) + "\n")
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def used(self) -> int:
        if not self.path.exists():
            return 0
        return int(json.loads(self.path.read_text()).get("used", 0))

    def remaining(self) -> int:
        return max(0, self.limit - self.used())

    def take(self, purpose: str) -> int:
        with self._locked() as data:
            if data["used"] >= self.limit:
                raise BudgetExceeded(f"Gemini request budget used up ({data['used']}/{self.limit}).")
            data["used"] += 1
            n = data["used"]
            data["log"].append({"n": n, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "purpose": purpose, "status": "sent"})
        return n

    def note(self, n: int, status: str, extra: Optional[dict] = None) -> None:
        with self._locked() as data:
            for row in reversed(data["log"]):
                if row["n"] == n:
                    row["status"] = status
                    if extra:
                        row.update(extra)
                    break
