"""Numbers gathered by hand from papers and web pages, one row each, every one tied to an entry in sources.csv.

data/collected/results.csv   model results: source, table, benchmark, model, effort, score 0-1, $ per task
data/collected/humans.csv    human scores on benchmarks we already have models on
data/collected/national.csv  open-model leaderboards of language communities: board, model, score
data/collected/sources.csv   what to cite: title, link, licence, date retrieved. Also lists the big datasets.
Cost is per attempted task, never per solved task.

usage: collected   checks the files and prints the citation list
"""
import collections, csv, math, sys
from .fetch import DATA

DIR = DATA / "collected"
NO_MAKERS = "nomakers" in sys.argv
# People are fitted like models. "Average" and "expert" are different people, so they are separate entries.
HUMANS = {"average": ("human-average", "Average person"), "skilled": ("human-skilled", "Skilled non-specialist"), "expert": ("human-expert", "Domain expert"),
          "top": ("human-top", "Top performer")}
# US median hourly pay, 2025: all jobs; bachelor's degree; doctoral degree (weekly earnings / 40). Our assumption, not the papers'.
WAGE = {"average": 24.51, "skilled": 1578 / 40, "expert": 2307 / 40}
# Epoch boards outside its index: file -> (score column, score to 0-1). WebDev Arena, SciCode (an Artificial
# Analysis copy) and versions we have elsewhere are left out.
EPOCH = {"bool_q": ("Score", float), "common_sense_qa_2": ("Score", float), "science_qa": ("Score", float), "forecastbench": ("Overall score", lambda x: float(x) / 100),
         "video_mme": ("Overall (no subtitles)", float), "gbaeval": ("Overall score", float), "gdp_pdf": ("GDP.pdf score", float), "blueprint_bench_2": ("Score", float),
         "mindcube": ("Overall score", float), "spatialviz_bench": ("Overall score", float), "btf3": ("Pooled score", lambda x: 1 - float(x) / .25), "enigma_eval": ("Accuracy", float),
         "algotune": ("Score", lambda x: 1 - 1 / max(float(x), 1)), "vending_bench_2": ("Score", lambda x: 1 / (1 + 5000 / max(float(x), 1))), "hle": ("Accuracy", float),
         "lech_mazur_writing": ("Mean score", lambda x: float(x) / 10)}


def rows(name):
    with open(DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def without_makers(R):
    """Drop what companies say about their own models: sources that cover one company only, and in a company's own
    report its own models. A check on the ranking (frontier nomakers), never the published fit."""
    import re
    from .page import maker
    by = collections.defaultdict(list)
    for r in R:
        r["who"] = maker("", r["model"]) or r["model"]
        by[r["source"]].append(r)
    keep = []
    for S in by.values():
        said = collections.Counter(r["who"] for r in S if re.search(r"\bmaker", r["note"], re.I))
        whose = said.most_common(1)[0][0] if said else S[0]["who"] if len({r["who"] for r in S}) == 1 else None
        keep += [r for r in S if r["who"] != whose]
    return keep


def results():
    """({board: ({model name: score}, collection)}, [(model name, effort or None, cost source, log $ per task)])"""
    B, C = collections.defaultdict(dict), []
    R = rows("results.csv")
    for r in without_makers(R) if NO_MAKERS else R:
        if r["score"]:
            B[f"Wide: paper {r['benchmark']}"][r["model"] + (f" ({r['effort']})" if r["effort"] else "")] = float(r["score"])
        if r["cost_usd"]:
            C.append((r["model"], r["effort"] or None, f"Cost: {r['benchmark']}", math.log(float(r["cost_usd"]))))
    return {b: (v, "measured") for b, v in B.items() if len(v) >= 5}, C


def national():
    """{board: ({model: score 0-1}, "national")}: open-model leaderboards run by language communities, mostly fine-tunes."""
    out = collections.defaultdict(dict)
    for r in rows("national.csv"):
        out[f"Wide: national {r['board']}"][r["model"]] = float(r["score"])
    return {b: (v, "national") for b, v in out.items()}


def epoch(root):
    """{(config, board): score} for Epoch's boards outside its index."""
    from . import data
    got = collections.defaultdict(list)
    for f, (col, fix) in EPOCH.items():
        for r in data.rows(root / f"{f}_external.csv"):
            if data.num(r.get(col)) is not None and data.config(r):
                got[data.config(r), f"Wide: epoch {f}"].append(min(max(fix(r[col]), 0), 1))
    return {k: sum(v) / len(v) for k, v in got.items()}


def humans(root, boards):
    """({(human tier, board): score}, meta). Epoch's boards subtract the score of guessing; so do we here."""
    from . import data
    guess = {b["benchmark"]: (data.num(b["random_baseline"]) or 0, data.num(b["score_ceiling"]) or 1) for b in data.rows(root / "benchmark_metadata.csv") if b["in_eci"] == "True"}
    out, lost = {}, []
    for r in rows("humans.csv"):
        lo, hi = guess.get(r["board"], (0, 1))
        if r["board"] in boards:
            out[HUMANS[r["tier"]][0], r["board"]] = min(max((float(r["score"]) - lo) / (hi - lo), 0), 1)
        else:
            lost.append(r["board"])
    if lost:
        print("no such board, human score unused:", lost)
    return out, {v: dict(display_name=n, date="", organization="", accessibility="Human") for v, n in HUMANS.values()}


# Tests where the same benchmark gives people's score and time and models' score and cost:
# cost source -> (tier, score board, score of guessing that the board subtracts, label)
VERSUS = {"arc_agi": ("average", "ARC-AGI", 0, "ARC-AGI puzzles"), "arc_agi_2": ("average", "ARC-AGI-2", 0, "ARC-AGI-2 puzzles"),
          "Cost: gpqa-diamond": ("skilled", "GPQA diamond", .25, "GPQA science questions, outside their field"),
          "Cost: GAIA": ("skilled", "Wide: hal-gaia", 0, "GAIA web research"), "Cost: officeval": ("skilled", "Wide: paper officeval", 0, "OfficeVal office work"),
          "Cost: bettercallgpt": ("expert", "Wide: paper bettercallgpt", 0, "Finding issues in contracts"),
          "Cost: legal-invoice-approval": ("expert", "Wide: paper legal-invoice-approval", 0, "Checking legal invoices against billing rules"),
          "Cost: geoseek": ("skilled", "Wide: paper geoseek", 0, "Finding an event in satellite images"),
          "Cost: citeme-citeagent": ("skilled", "Wide: paper citeme-citeagent", 0, "Finding the paper a sentence cites")}


def versus(scores, costs, meta):
    """What a person costs on a test, and the cheapest model we have that scores at least as well for its own measured cost."""
    out, hc = [], human_costs()
    for src, (tier, board, guess, label) in VERSUS.items():
        me = scores.get((HUMANS[tier][0], board))
        both = [(y, math.exp(costs[c, src]), c) for (c, b), y in scores.items() if b == board and (c, src) in costs]
        if me is None or not both:
            print("no comparison for", label)
            continue
        raw, name = (lambda y: round(guess + (1 - guess) * y, 3)), lambda c: meta[c].get("display_name") or c
        match = min((t for t in both if t[0] >= me), key=lambda t: t[1], default=None)
        y, z, c = match or max(both)
        out.append(dict(test=label, tier=tier, score=raw(me), usd=round(hc[tier][src][0], 2), minutes=round(hc[tier][src][1], 1),
                        match=bool(match), model=name(c), model_score=raw(y), model_usd=round(z, 4), models=len(both)))
    return out


def human_costs():
    """{tier: {cost source: (dollars per task, minutes)}}: time people took x WAGE. Time limits are not time taken."""
    got = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows("human_time.csv"):
        if r["cost_source"]:
            assert r["minutes_per_task"] and r["tasks"] and "limit" not in r["time_kind"], r["benchmark"] + ": cost_source is only for rows with measured time"
            got[r["tier"]][r["cost_source"]].append((float(r["minutes_per_task"]), float(r["tasks"])))
    mins = {t: {s: sum(a * n for a, n in v) / sum(n for _, n in v) for s, v in d.items()} for t, d in got.items()}
    return {t: {s: (x / 60 * WAGE[t], x) for s, x in d.items()} for t, d in mins.items()}


def main():
    src = {s["source"]: s for s in rows("sources.csv")}
    n = collections.Counter(r["source"] for f in ("results.csv", "humans.csv", "humans_research.csv", "human_time.csv") for r in rows(f))
    assert not set(n) - set(src), f"no source entry: {set(n) - set(src)}"
    for k, s in src.items():
        assert s["url"], k
        print(f"- [{s['title']}]({s['url']}), retrieved {s['retrieved']}" + (f", {s['licence']}" if s["licence"] else "") + (f": {n[k]} numbers" if n[k] else f": {s['note']}"))


if __name__ == "__main__":
    main()
