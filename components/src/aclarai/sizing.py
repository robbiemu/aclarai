"""Fixed-space, local batching advice. No prompts, request identifiers or event log."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from aclarai_obsidian import atomic_file, canonical

from .handoff import load
from .workflow import Held, fingerprint

LOCAL = "local"
MAX_PROFILES = 16
MAX_LOCAL = 128
# The reviewed model adapter still accepts at most 24 records in a single call.
MAX_MODEL = 24
COLD = 24


def check_size(value: object, limit: int) -> None:
    if value != "auto" and (type(value) is not int or not 1 <= value <= limit):
        raise Held(f"expected auto or 1–{limit} facts per batch")


class Sizing:
    """An exponentially weighted estimator per renderer / model configuration.

    Keep a bounded set of profiles in recency order. Replacing this file can
    only affect future suggestions. It cannot authorize, resume or bill work.
    """

    def __init__(
        self,
        state: Path,
        model: str = LOCAL,
        *,
        override: int | str | None = None,
        effort: str = "",
        simulation: bool = False,
    ):
        self.path = state / (
            "batch-statistics.json" if model == LOCAL else "model-statistics.json"
        )
        self.limit = MAX_LOCAL if model == LOCAL else MAX_MODEL
        self.key = fingerprint([model, effort, simulation])
        policy = state / "batch-policy.json"
        if override is None and os.path.lexists(policy):
            config = load(policy)
            if (
                not isinstance(config, dict)
                or set(config) != {"models"}
                or not isinstance(config["models"], dict)
            ):
                raise Held("invalid batch policy")
            override = config["models"].get(model, "auto")
            check_size(override, self.limit)
        self.override = "auto" if override is None else override
        check_size(self.override, self.limit)
        self.raw = None
        self.profiles: list[dict[str, Any]] = []
        if os.path.lexists(self.path):
            record = load(self.path)
            self.raw = canonical(record)
            entries = record["profiles"]
            if (
                record["checksum"] != fingerprint(entries)
                or len(entries) > MAX_PROFILES
                or len({row["id"] for row in entries}) != len(entries)
            ):
                raise Held("invalid sizing data")
            self.profiles = entries
        self.stats: dict[str, Any] = next(
            (s for s in self.profiles if s["id"] == self.key),
            {
                "id": self.key,
                "samples": 0,
                "target": COLD,
                "seconds": 0.0,
                "rate": 0.0,
                "variance": 0.0,
                "success": 1.0,
                "tokens": 0.0,
                "streak": 0,
                "baseline": 0.0,
            },
        )
        if (
            type(self.stats["target"]) is not int
            or not 1 <= self.stats["target"] <= self.limit
        ):
            raise Held("invalid batch target")

    @property
    def target(self) -> int:
        return int(self.stats["target"] if self.override == "auto" else self.override)

    def report(self) -> dict[str, Any]:
        s = self.stats
        return {
            "facts_per_batch": self.target,
            "recommended": s["target"],
            "automatic": self.override == "auto",
            "samples": s["samples"],
            "seconds_per_batch": round(s["seconds"], 3),
            "input_tokens_per_fact": round(s["tokens"], 2),
            "facts_per_second": round(s["rate"], 2),
            "success": round(s["success"], 4) if s["samples"] else None,
        }

    def observe(
        self,
        facts: int,
        seconds: float,
        *,
        ok: bool = True,
        input_tokens: int = 0,
        pressure: bool = False,
    ) -> None:
        """Learn only from real attempts. Small final remainders cannot justify growth."""
        s = self.stats
        seconds = max(1e-6, seconds)
        rate = facts / seconds if ok else 0.0
        alpha = 0.2 if s["samples"] else 1.0
        delta = rate - s["rate"]
        s["variance"] = (1 - alpha) * (s["variance"] + alpha * delta * delta)
        s["rate"] += alpha * delta
        s["seconds"] += alpha * (seconds - s["seconds"])
        s["tokens"] += alpha * (input_tokens / facts - s["tokens"])
        s["success"] += alpha * (float(ok) - s["success"])
        s["samples"] = min(s["samples"] + 1, 2**63 - 1)
        # Require several full trials before probing a larger target. Back off
        # promptly on pressure, or a sustained throughput regression beyond noise.
        if not ok or pressure or seconds > 30:
            s["target"] = max(1, min(facts, s["target"]) * 3 // 4)
            s["streak"] = 0
            s["baseline"] = 0.0
        elif facts >= s["target"]:
            s["streak"] += 1
            if s["streak"] >= 5:
                noise = math.sqrt(s["variance"] / 5)
                if s["rate"] + noise < s["baseline"] * 0.90:
                    s["target"] = max(1, s["target"] * 4 // 5)
                elif s["success"] >= 0.95:
                    s["target"] = min(
                        self.limit, s["target"] + max(1, s["target"] // 4)
                    )
                s["baseline"] = s["rate"]
                s["streak"] = 0
        if input_tokens:
            # Leave headroom for long facts before the adapter's byte check.
            s["target"] = min(s["target"], max(1, int(3000 / max(1.0, s["tokens"]))))
        self.profiles = [s, *(r for r in self.profiles if r["id"] != self.key)][
            :MAX_PROFILES
        ]
        text = canonical(
            {"profiles": self.profiles, "checksum": fingerprint(self.profiles)}
        )
        atomic_file(self.path.parent, self.path, text, self.raw)
        self.raw = text
