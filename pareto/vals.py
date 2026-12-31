"""Vals AI results from the catalog: score, cost per test and effort from the same run."""
import re
import duckdb
from . import data
from .fetch import DATA

# Summary indexes repeat the results below them; the rest don't compare language models by task success.
SKIP = re.compile(r"index|router|provider|tts|voice|harness|web_search_backends|poker|rctbench"
                  r"|^proof_bench|^gpqa|^mmlu_pro|^mmmu")   # Epoch has these already, or nearly every model aces them
ALIASES = {"ember-1": "Ember-1", "muse-ember": "muse-ember-1.0", "ember-1-1": "muse-ember-1.1", "ergo-1.0-2026-12-11": "Amazon Ergo 1.0",
           "ergo-1.0": "Amazon Ergo 1.0", "mistral-large-4": "Mistral Large 4", "muse-wonder": "muse-wonder-1.0", "muse-spark-open": "Muse-Spark-Open-816B-A42B"}
# Settings that change the agent or tools rather than the model.
VARIANT = re.compile(r"claude-code|opencode|codex$|-pi$|antigravity|parallel|perplexity|-exa$|-range$|-law$|live|transcribe|-rc\d+$|internal|factory|-legal$|-fin$|cobalt|daybreak|[0-9a-f]{8}$")


# The AI research index is the only place its four tasks appear, so they are taken one by one. Models whose safeguards refused a
# task are listed there with an older model's result: https://www.vals.ai/benchmarks/rsi_index (Fable 5's equal Opus 4.8's to the cent).
RSI = ("compression", "harness_engineering", "lm_training", "post_training")
BORROWED = {(t, m) for t in RSI[::2] for m in ("claude-opus-5-6", "claude-fable-5")}


def family(slug):
    """Versions of one benchmark: vibe-code-v1-1-1 -> vibe-code. Terminal-Bench joins the other copies."""
    if slug.startswith("rsi-"):
        return "rsi"
    if slug.startswith("terminal-bench") and "science" not in slug:
        return "Terminal-Bench 4.1" if slug.startswith("terminal-bench-4") else "Terminal Bench"
    return re.sub(r"(-1-100)?(-v\d.*|_v\d.*|v\d(-\d)*)$", "", slug)


def rows(min_models=15):
    """Yield (benchmark, model name, effort or None, score 0-1, dollars per test or None)."""
    q = duckdb.sql(f"""select split_part(benchmark, '.', 2) b, model, effort, score, cost, stderr from '{DATA / 'catalog.parquet'}'
                       where collection = 'vals-ai' and split_part(benchmark, '.', 3) = 'overall' and updated >= '2026-07-01' order by retrieved""").fetchall()
    q += [(f"rsi-{t}", m, *r) for t, m, *r in duckdb.sql(f"""select split_part(benchmark, '.', 3), model, effort, score, cost, stderr from '{DATA / 'catalog.parquet'}'
                       where collection = 'vals-ai' and split_part(benchmark, '.', 2) = 'rsi_index' order by retrieved""").fetchall()
          if t in RSI and (t, m) not in BORROWED and (r[1] or t == "post_training")]   # a zero elsewhere is a run that produced nothing
    seen, models = {}, {}
    for b, m, e, s, c, _ in q:
        if (SKIP.search(b) and not b.startswith("rsi-")) or VARIANT.search(m):
            continue
        e = e if e in data.EFFORTS and e != "none" else None
        name = re.sub(r"-(\d)-(\d)(?=-|$)", r"-\1.\2", m.replace("_", "-")) if m.startswith("muse") else m.replace("ember_1_1", "ember-1-1")
        name = re.sub(r"-thinking$", "", name)
        t = name.rsplit("-", 1)
        if len(t) == 2 and not name.startswith("qwen") and t[1] in data.EFFORTS and (e in (None, t[1])):   # effort written into the name
            name, e = t
        name = ALIASES.get(name, name)
        seen[b, name, e] = (s / 100, c)     # newest wins
        models.setdefault(b, set()).add(name)
    # Some boards are listed twice with the same numbers. Keep the one with more models.
    boards = {}
    for (b, *k), v in seen.items():
        boards.setdefault(b, {})[tuple(k)] = v[0]
    kept = []
    for b in sorted(boards, key=lambda b: -len(boards[b])):
        twins = [k for k in kept if family(k) == family(b) and (both := boards[k].keys() & boards[b].keys())
                 and sum(boards[k][x] == boards[b][x] for x in both) > .3 * len(both)]
        if not twins:
            kept.append(b)
    for (b, name, e), (s, c) in seen.items():
        if b not in kept:
            continue
        # a run with no stated effort is redundant once the same model has stated ones
        if e is None and any((b, name, x) in seen for x in data.EFFORTS):
            continue
        if len(models[b]) >= min_models:
            yield b, name, e, s, c
