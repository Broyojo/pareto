"""Merge results ECI leaves out, plus MathArena, Terminal-Bench 4.1 and LMArena, into the Epoch tables."""
import collections, json, math, re
from . import boards, data, vals
from .fetch import DATA

# weight < 1: Epoch could not verify it, or flagged the previous version
WEIGHTS = {"CursorBench": .5, "Terminal-Bench 4.1": .5,
           "Agent Arena": .5, "Code Arena": .5, "Text Arena": .5, "ALE-Bench": .5, "Vals": .5, "SciCode": .5, **boards.WEIGHTS}
USE = ("cursor", "matharena", "tbench", "agent", "code", "vals", "kaggle")   # what the index uses; see validate.py
DROP_WORDS = {"claude", "tencent", "amazon", "google", "preview", "instruct", "it", "dsh", "think"}


# names that differ between sources; checked by hand against release dates
ALIASES = {"Hy4 Preview": "hy4-preview", "Hy4": "hy4-fp8-modal", "Amazon Ergo 1.0": "Ergo", "Inkling Small 2": "inkling-2-small",
           "Mistral Large 4": "mistral-large-4-0", "MiniMax M3": "MiniMax-M3", "minimax-m3": "MiniMax-M3", "Muse Wonder 1.0": "muse-wonder-1.0",
           "muse-wonder-1.0": "muse-wonder-1.0", "Muse Ember 1.0": "muse-ember-1.0", "Qwen3.8-Max-0902": "qwen3.8-max-0902"}


def norm(name):
    name = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", name.lower())
    toks = [t for t in re.split(r"[^a-z0-9.]+", name) if t and t not in DROP_WORDS]
    return "".join(re.sub(r"\.0$", "", t) for t in toks)


def resolver(meta):
    """(display name, effort) -> Epoch model version, or a new id if Epoch lacks the model."""
    byname = {}
    for v, r in meta.items():
        base, lvl = data.split(v)
        byname.setdefault((norm(re.sub(r"\(.*?\)", "", r["display_name"])), lvl), v)
    bases = {n: data.split(v)[0] for (n, _), v in byname.items()}

    def find(name, effort):
        n, e = norm(name), effort if effort in data.EFFORTS and effort != "none" else None
        if name in ALIASES:
            b = ALIASES[name]
            if b == "Ergo" or (not e and b in meta):
                return b
            return f"{b}_{e or 'unknown'}"
        if e:
            return byname.get((n, e)) or f"{bases.setdefault(n, name)}_{e}"
        # effort not stated: the plain version if the model has no levels, else unknown
        return byname.get((n, "default")) or f"{bases.setdefault(n, name)}_unknown"
    return find


def latest():
    d = sorted(DATA.glob("extra-*"))
    return d[-1] if d else None


def matharena_rows(root):
    """Yield (benchmark, name, effort, accuracy, mean cost, attempts, share of attempts cut short)."""
    for p in sorted(root.glob("matharena_*.csv")):
        g = collections.defaultdict(list)
        for r in data.rows(p):
            if data.num(r["correct"]) is not None:
                g[r["model_name"]].append(r)
        for name, rs in g.items():
            par = re.findall(r"\((.*?)\)", name)
            eff = next((t.strip().lower() for t in ",".join(par).split(",") if t.strip().lower() in data.EFFORTS), None)
            cost = [data.num(r["cost"]) or 0 for r in rs]
            yield (p.stem.replace("matharena_", "MathArena "), re.sub(r"\(.*?\)", "", name).strip(), eff,
                   sum(float(r["correct"]) for r in rs) / len(rs), sum(cost) / len(cost), len(rs),
                   sum((data.num(r["output_tokens"]) or 0) < 2000 for r in rs) / len(rs))


def squash(x, mid, scale):
    """Open-ended ratings onto 0-1. The model learns its own difficulty and slope, so only the shape matters."""
    return 1 / (1 + math.exp(-(x - mid) / scale))


def arena_name(name):
    """'DeepSeek-V4-Pro (High, 20260813)' -> ('DeepSeek-V4-Pro-0813', 'high')"""
    par = [t.strip() for t in ",".join(re.findall(r"\((.*?)\)", name)).split(",")]
    eff = next((t.lower() for t in par if t.lower() in data.EFFORTS), None)
    name = re.sub(r"\(.*?\)", "", name).strip()
    day = next((t for t in par if re.fullmatch(r"20\d{6}", t)), None)
    if day and name.startswith("DeepSeek"):
        name += "-" + day
    return re.sub(r"-20\d\d(\d{4})$", r"-\1", name), eff, any(t.lower() in ("thinking", "32k") for t in par)


def merge(scores, costs, meta, basket, use=USE, epoch_root=None, max_cut_short=.10):
    scores, costs, meta, basket = dict(scores), dict(costs), dict(meta), list(basket)
    find, root, log = resolver(meta), latest(), []
    f, known = root / "llmstats_models.json", {}
    for r in json.loads(f.read_text()) if f.exists() else []:
        known[norm(r["name"])] = known[norm(r["model_id"])] = r

    def add(bench, name, eff, score, cost, date="", org="", access=""):
        v = name if name in meta and not eff else find(name, eff)
        if v not in meta:
            sib = next((r for k, r in meta.items() if data.split(k)[0] == data.split(v)[0]), {})
            k = known.get(norm(name), {})
            date, org = k.get("release_date") or date, k.get("organization") or org
            access = "Open weights" if k.get("is_open") else access
            meta[v] = dict(display_name=f"{name} ({eff or 'unknown'})", date=sib.get("date") or date,
                           organization=sib.get("organization") or org, accessibility=sib.get("accessibility") or access)
        elif access and not meta[v].get("accessibility"):
            meta[v] = {**meta[v], "accessibility": access}
        log.append((bench, name, eff, v))
        if score is not None:
            scores[v, bench] = score
        if cost and cost > 0:
            costs[v, bench] = math.log(cost)
    if "cursor" in use:
        for r in data.rows(epoch_root / "cursorbench_external.csv"):
            if (s := data.num(r["Score"])) is not None:
                scores[data.config(r), "CursorBench"] = s
    if "matharena" in use:
        for b, name, eff, acc, cost, n, tiny in matharena_rows(root):
            # Many near-empty attempts means refusals or crashes, not ability. Drop the whole set for that
            # model; dropping only the failed attempts would inflate its score.
            if n >= 20 and tiny <= max_cut_short:
                add(b, name, eff, acc, cost)
                basket.append(b) if b not in basket else None
    if "tbench" in use:
        for r in data.rows(root / "terminal_bench_4_1.csv"):
            c = data.num(r["total_cost"])
            add("Terminal-Bench 4.1", r["model"], r["effort"], float(r["accuracy"]), c and c / float(r["trials"]), r["date"])
        basket.append("Terminal-Bench 4.1")
    for key, board, bench, cat in (("agent", "agent", "Agent Arena", "overall"), ("code", "webdev", "Code Arena", "webdev"),
                                   ("text", "text_style_control", "Text Arena", "hard_prompts")):
        if key in use:
            seen = collections.Counter()
            for r in data.rows(root / f"lmarena_{board}.csv"):
                name, eff, budget = arena_name(r["model_name"])
                if r["category"] != cat or budget or data.num(r["n"]) < 300:
                    continue
                x = float(r["score"])
                exact = r["model_name"] if r["model_name"] in meta else None
                add(bench, exact or name, None if exact else eff, .5 + x if key == "agent" else squash(x, 1450, 174), data.num(r["cost"]),
                    r["first_seen"], access="" if "ropriet" in r["license"] else "Open weights")
                seen[log[-1][3]] += 1
            for v, k in seen.items():
                if k > 1:   # several entries land on one model: we can't tell which is right, so use none
                    scores.pop((v, bench), None); costs.pop((v, bench), None)
            if key == "agent":
                basket.append(bench)
    if "vals" in use:
        for b, name, eff, score, cost in vals.rows():
            if name.lower().endswith("-thinking"):
                name = name[:-9]
            add(f"Vals {b}", name, eff, score, cost)
            basket.append(f"Vals {b}") if f"Vals {b}" not in basket else None
    for b, name, eff, score in boards.rows() if {"kaggle", "vendor"} & set(use) else []:
        if b.startswith("Vendor") <= ("vendor" in use) and (b.startswith("Vendor") or "kaggle" in use):
            add(b, name, eff, score, None)
    for key, f, col, bench, to01 in (("ale", "ale_bench", "Performance", "ALE-Bench", lambda x: squash(x, 1300, 700)),
                                     ("scicode", "scicode", "Score", "SciCode", float)):
        if key in use:
            for r in data.rows(epoch_root / f"{f}_external.csv"):
                if (x := data.num(r[col])) is not None and data.config(r):
                    scores[data.config(r), bench] = to01(x)
    # A regraded benchmark reuses the same runs: identical costs within a family are one measurement, not two.
    once = {}
    for (v, b), z in sorted(costs.items(), key=lambda t: t[0][1], reverse=True):   # newest version first
        if once.setdefault((v, data.family(b), round(z, 6)), b) != b:
            del costs[v, b]
    return scores, costs, meta, basket, log
