"""Records real runs so the site can play them without Docker, n8n or Python (``site/data/replays.js``).

The file holds the events of a live run and, for the example patients, the decisions of the 8 models and their 2D
maps. It is a script, not JSON, so ``site/index.html`` also works when it is opened directly from the folder.
"""
from __future__ import annotations

import json
import time

from . import flow
from .config import SITE_DIR
from .datasets import get_spec

DEFAULT = ["heart3", "heart4", "diabetes2", "kidney2", "liver3", "skin2"]    # every disease; heart4 and liver3 show rejected columns


def _round(o, k=4):
    if isinstance(o, float):
        return round(o, k)
    if isinstance(o, dict):
        return {a: _round(b, k) for a, b in o.items()}
    return [_round(v, k) for v in o] if isinstance(o, (list, tuple)) else o


def record(dataset: str) -> dict:
    run = flow.start(dataset, driver="python")
    while run.status not in ("done", "failed"):
        if run.status == "waiting" and run.approved is None:
            flow.answer(run.id, True)
        time.sleep(0.1)
    if run.status == "failed":
        raise RuntimeError(run.events[-1])
    setup = flow.decide_setup(dataset)
    decisions = []
    for p in setup["patients"]:
        d = {"models": {m: flow.decide(dataset, p["values"], m) for m in setup["models"]},
             "map": flow.decide_map(dataset, p["values"], *setup["axes"])}
        for m in d["models"].values():
            if m["trace"]["kind"] == "forest":
                m["trace"]["trees"] = m["trace"]["trees"][:24]
            m["why"]["reasons"] = m["why"]["reasons"][:10]
        decisions.append(d)
    return _round({"events": run.events, "setup": setup, "decisions": decisions})


def export(datasets: list[str] | None = None) -> None:
    out = {}
    for k in datasets or DEFAULT:
        out[get_spec(k).dataset_id] = record(k)
        print(f"  recorded {k}", flush=True)
    p = SITE_DIR / "data" / "replays.js"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("window.TDSP_REPLAYS = " + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"  {p} ({p.stat().st_size / 1e6:.1f} MB)")
