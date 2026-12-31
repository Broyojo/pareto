"""Sources that report what a run actually cost, with the score from the same run.

OpenHands Index (github.com/OpenHands/openhands-index-results), Harness Leaderboard and Open Agent Leaderboard (Hugging
Face), plus the hand-gathered numbers in collected.py. Also the Open Japanese LLM Leaderboard, which has scores only.
"""
import collections, json, math, statistics
import duckdb
from . import collected


def boards_and_costs(root):
    """({board: ({model name: score 0-1}, collection)}, [(model name, effort or None, cost source, log $ per task)])"""
    d, B, C = root / "costs", collections.defaultdict(dict), []
    def cost(m, e, b, c):
        if c and c > 0:
            C.append((m, e, f"Cost: {b}", math.log(c)))
    if (d / "openhands.json").exists():
        for o in json.loads((d / "openhands.json").read_text()):
            if o["path"].startswith("results/"):   # one agent for every model
                for s in o["scores"]:
                    if s["score"]:   # one entry has 0 solved at $0.01: a broken run
                        B[f"Wide: openhands {s['benchmark']}"][o["meta"]["model"]] = s["score"] / 100
                        cost(o["meta"]["model"], None, f"openhands {s['benchmark']}", s.get("cost_per_instance"))
    f = d / "harness_cells.csv"
    if f.exists():   # the middle one of ~29 coding agents; those differ far less than models do
        for m, e, b, n, y, c in duckdb.sql(f"select model, effort, benchmark, count(*), median(rate), median(cost_per_trial) from '{f}' group by 1, 2, 3").fetchall():
            e = None if e == "default" else e
            B[f"Wide: harness {b}"][m + (f" ({e})" if e else "")] = y
            cost(m, e, f"harness {b}", c)
    f = d / "open-agent-leaderboard.parquet"
    if f.exists():   # scores are already in the catalog (exgentic)
        for m, b, c in duckdb.sql(f"select model_name, benchmark, median(average_agent_cost) from '{f}' where percent_finished > .3 group by 1, 2").fetchall():
            cost(m, None, f"openagent {b}", c)
    f = d / "llm-jp.parquet"
    if f.exists():
        r = duckdb.sql(f"select * from '{f}'")
        for row in r.fetchall():
            v = dict(zip(r.columns, row))
            for k, y in v.items():
                if k.endswith(("_exact_match", "_mathematical_equivalence", "_code_exec_sandbox")) and "_direct_" not in k and k != "drop_exact_match" and y is not None:
                    name = k.replace("_exact_match", "").replace("_mathematical_equivalence", "").replace("_code_exec_sandbox", "").replace("_cot", "").replace("hle_hle", "hle").replace("triviaqa_triviaqa", "triviaqa")
                    B[f"Wide: llm-jp {name}"][v["model"]] = min(max(float(y), 0), 1)
    f = root / "language/language.json"
    if f.exists():
        for lang, by in json.loads(f.read_text()).items():
            for m, v in by.items():
                B[f"Wide: language {lang}"][m] = statistics.fmean(v.values())
    more, c = collected.results()
    return more | {b: (v, "measured") for b, v in B.items() if len(v) >= 5}, C + c
