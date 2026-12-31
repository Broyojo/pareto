"""Sources beyond Epoch, chosen for hard tasks, recent models, and score + cost from the same run.

MathArena       CC BY-SA 4.0 datasets on Hugging Face (per attempt: correct, cost, tokens)
LMArena         CC BY 4.0 dataset on Hugging Face (Agent Arena has a median cost per task)
Terminal-Bench  public leaderboard page at tbench.ai (robots.txt allows it)

Not used: Artificial Analysis and ARC Prize, whose terms forbid scraping or compiling their data.
"""
import csv, datetime, json, re, time, urllib.error, urllib.request
import duckdb
from .fetch import DATA

SETS = [f"{k}-{m}" for k, ms in dict(arxivmath=["0826", "0926", "1026", "1126"], arxivlean=["0626", "0926", "1126"],
                                     brokenarxiv=["0826", "0926", "1026", "1126"]).items() for m in ms]


def get(url, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 30))


def matharena(out):
    q = duckdb.connect()
    q.execute("install httpfs; load httpfs; set http_retries=6; set http_retry_wait_ms=3000; set threads=2")
    for n in SETS:
        path = out / f"matharena_{n}.csv"
        if path.exists():
            continue
        tree = json.loads(get(f"https://huggingface.co/api/datasets/MathArena/{n}_outputs/parquet"))
        files = [f for c in tree.values() for s in c.values() for f in s]
        q.execute(f"copy (select model_name, problem_idx, correct::double correct, cost, input_tokens, output_tokens "
                  f"from read_parquet({files!r})) to '{path}' (header)")
        print(n, flush=True)
        time.sleep(1)


def terminal_bench(out):
    page = get("https://www.tbench.ai/").decode().replace('\\"', '"')
    rows = {}
    for m in re.finditer(r'"rank":\d+,"metadata":(\{.*?\}),"metrics":(\{.*?\}),"status":"display"', page):
        a, b = json.loads(m[1]), json.loads(m[2])
        k = (a["model_display"]["label"], a.get("reasoning_effort") or "none", a["agent_display"]["label"])
        rows[k] = [*k, b["accuracy"] / 100, b.get("total_cost_usd"), b["n_trials"], a["date"]]
    if len(rows) < 40:
        raise SystemExit(f"Terminal-Bench page changed: only {len(rows)} rows parsed")
    with open(out / "terminal_bench_4_1.csv", "w", newline="") as f:
        csv.writer(f).writerows([["model", "effort", "agent", "accuracy", "total_cost", "trials", "date"], *rows.values()])
    print("terminal-bench", len(rows), flush=True)


def lmarena(out):
    """Current boards only. Agent: effect on real users' sessions. The others: blind votes."""
    q, keep = duckdb.connect(), {"agent": "score, cost_per_task_p50 cost, session_count n", "webdev": "rating score, null cost, vote_count n",
                                 "text_style_control": "rating score, null cost, vote_count n"}
    (out / "lmarena").mkdir(exist_ok=True)
    for board, cols in keep.items():
        pq = out / "lmarena" / f"{board}.parquet"
        if not pq.exists():
            pq.write_bytes(get(f"https://huggingface.co/api/datasets/lmarena-ai/leaderboard-dataset/parquet/{board}/latest/0.parquet"))
        first = "null"
        if board == "agent":   # when a model first appeared, for models Epoch doesn't list yet
            full = out / "lmarena" / "agent_full.parquet"
            if not full.exists():
                full.write_bytes(get("https://huggingface.co/api/datasets/lmarena-ai/leaderboard-dataset/parquet/agent/full/0.parquet"))
            first = f"(select min(leaderboard_publish_date) from '{full}' f where f.model_name = t.model_name)"
        q.execute(f"copy (select model_name, category, license, {first} first_seen, {cols}, leaderboard_publish_date date from '{pq}' t) to '{out / f'lmarena_{board}.csv'}' (header)")
    print("lmarena", flush=True)


def release_dates(out):
    """LLM Stats' model list (free to reuse with credit): dates and open/closed for models Epoch lacks."""
    ms = json.loads(get("https://api.llm-stats.com/leaderboard/models"))
    (out / "llmstats_models.json").write_text(json.dumps([{k: m.get(k) for k in ("model_id", "name", "organization", "release_date", "is_open")} for m in ms]))
    print("llm-stats models", len(ms), flush=True)


def main():
    out = DATA / f"extra-{datetime.date.today()}"
    out.mkdir(parents=True, exist_ok=True)
    terminal_bench(out)
    lmarena(out)
    release_dates(out)
    matharena(out)


if __name__ == "__main__":
    main()
