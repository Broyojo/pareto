"""Flatten every open result we can get into one table: data/catalog.parquet. Collecting only; choosing what
enters the index happens in extra.py.

Every Eval Ever (evaleval/EEE_datastore, MIT) gathers public leaderboards in one schema. Skipped: its copies of
Artificial Analysis and ARC Prize (their own terms forbid reuse, whatever the datastore's licence says), Papers
with Code (mostly old research models) and Epoch (we use the original).

usage: collect DATASTORE_CHECKOUT
"""
import json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
import duckdb
from .fetch import DATA

SKIP = {"artificial-analysis-llms", "arc-agi", "paperswithcode", "epoch-ai-benchmarking",
        # added upstream after December 26, 2026 and left out: agents, search or quantized copies mixed with plain models, relative or profit scores, or too few models
        "agentboard", "api-bank", "cellgemma-model-card", "duellab-gamebench-2", "forecastbench", "geneturing-revisited", "genesym-trap", "healthbench", "heretic-eval-bench",
        "massive-en-us-intent", "mle-bench", "skillsbench", "spof-bench", "swe-rebench", "workgrade"}
RENAMED = {"mmlu-pro": "MMLU-Pro", "ifeval": "IFEval"}   # upstream now spells these in lower case
COLS = ["collection", "benchmark", "metric", "model", "model_id", "effort", "agent", "score", "lo", "hi", "lower_better",
        "stderr", "cost", "cost_kind", "n", "updated", "retrieved", "source"]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def flatten(path):
    try:
        d = json.loads(pathlib.Path(path).read_text())
    except ValueError:
        return []
    m, out = d.get("model_info") or {}, []
    a = m.get("additional_details") or {}
    for e in d.get("evaluation_results") or []:
        s, c = e.get("score_details") or {}, e.get("metric_config") or {}
        x = {**a, **((e.get("generation_config") or {}).get("additional_details") or {}), **(s.get("details") or {})}
        kind = next((k for k in ("cost_per_test", "cost_per_task", "average_cost", "avg_cost_usd", "total_cost_usd", "total_cost", "cost_usd", "cost") if num(x.get(k)) is not None), None)
        u = s.get("uncertainty") or {}
        out.append([pathlib.Path(path).parts[-4] if len(pathlib.Path(path).parts) > 3 else "", e.get("evaluation_name"), c.get("metric_name") or c.get("evaluation_description"),
                    m.get("name"), m.get("id"), x.get("reasoning_effort") or x.get("compute_effort") or x.get("inference_effort"), x.get("agent_name") or x.get("agent_scaffold"),
                    num(s.get("score")), num(c.get("min_score")), num(c.get("max_score")), c.get("lower_is_better"),
                    num((u.get("standard_error") or {}).get("value")), num(x.get(kind)) if kind else None, kind, num(u.get("num_samples")),
                    x.get("benchmark_updated"), num(d.get("retrieved_timestamp")), (d.get("source_metadata") or {}).get("source_organization_name")])
    return out


def main():
    root = pathlib.Path(sys.argv[1]) / "data"
    files = [str(p) for c in sorted(root.iterdir()) if c.is_dir() and c.name not in SKIP for p in c.rglob("*.json")]
    q = duckdb.connect()
    q.execute("create table t (" + ",".join(f"{c} {'boolean' if c == 'lower_better' else 'double' if c in ('score', 'lo', 'hi', 'stderr', 'cost', 'n', 'retrieved') else 'varchar'}" for c in COLS) + ")")
    tmp = DATA / "catalog.jsonl"
    with ProcessPoolExecutor(3) as ex, open(tmp, "w") as f:
        for rows in ex.map(flatten, files, chunksize=300):
            f.writelines(json.dumps(dict(zip(COLS, r))) + "\n" for r in rows if r[7] is not None)
    # the datastore re-scrapes boards over time: keep the newest copy of each result
    q.execute(f"insert into t by name select * from read_json('{tmp}', columns={{{','.join(f'{c!r}: {t!r}' for c, t, *_ in q.execute('describe t').fetchall())}}})")
    # the same two sources also reach us through other aggregators
    for new, old in RENAMED.items():
        q.execute("update t set collection = ? where collection = ?", [old, new])
    q.execute("delete from t where regexp_matches(lower(benchmark), 'artificial.analysis|arc-agi|arc_agi|gdpval-aa|aa-briefcase|arcprize|[._]aa-|llm_stats\\.(emb|lmarena-text)$')")
    q.execute(f"""copy (select * from t qualify row_number() over (partition by collection, benchmark, metric, model, model_id, effort, agent order by retrieved desc) = 1)
                  to '{DATA / 'catalog.parquet'}' (format parquet)""")
    tmp.unlink()
    print(len(files), "files", q.execute(f"select count(*), count(distinct benchmark), count(distinct model), count(cost) from '{DATA / 'catalog.parquet'}'").fetchone())


if __name__ == "__main__":
    main()
