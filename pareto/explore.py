"""The data explorer: every score behind the index, by model and by benchmark.

dump()   at the end of a fit (frontier.py): out/explore.json, the scores and costs that went in and what the fit made of them
build()  with the page (page.py): site/explore.html -> out/explore.html, and its data in out/explore/, cut into small files
         so that opening a model or a benchmark loads only a few kilobytes
"""
import bisect, collections, csv, datetime, html, json, math, re, shutil
import numpy as np
from . import collected, data, fetch

SHARDS = 24
OUT = fetch.DATA.parent / "out"


def dump(S, P, costs, meta, m, sd, cost_all, called, view_fields, doms, images):
    q = lambda x: np.quantile(x, [.1, .5, .9], 0).T
    cap = 100 + 10 * (S["cap"] - m) / sd
    caps = q(cap).round(1)
    known = np.isin(np.arange(len(P["configs"])), P["ci"])
    usd = np.exp(q(cost_all))
    n = np.bincount(P["si"], minlength=len(P["configs"]))
    of = collections.defaultdict(list)
    for i, b in enumerate(P["base"]):
        of[b].append(i)
    field = [set() for _ in P["bases"]]
    for i, j in zip(P["si"], P["sj"]):
        field[P["base"][i]].add(int(P["bdom"][j]))
    models = []
    for b, name in enumerate(P["bases"]):
        ok = [i for i in of[b] if n[i] >= 3] or [max(of[b], key=lambda i: n[i])]
        i = max(ok, key=lambda i: caps[i][1])
        r = meta.get(P["configs"][i], {})
        by = {}
        for v in view_fields:
            d = doms.index(v)
            if d in field[b] and (v != "vision" or b in images):
                by[v] = q(100 + 10 * (S["cap"][:, i] + S["dev"][:, b, d] - m[:, 0]) / sd[:, 0]).round(1).tolist()
        models.append(dict(id=name, name=called(P["configs"][i], r), org=r.get("organization", ""), date=str(r.get("date") or "")[:10], seen=r.get("by", ""), open=r.get("accessibility", "").startswith("Open"),
                           cap=caps[i].tolist(), by=by, cost=usd[i].tolist() if known[i] else None, human=r.get("accessibility") == "Human"))
    hard = q(100 + 10 * (S["diff"] - m) / sd).round(1).tolist()
    real = ~P["price"]
    (OUT / "explore.json").write_text(json.dumps(dict(
        models=models, levels=[data.split(c)[1] for c in P["configs"]], base=[int(b) for b in P["base"]],
        benches=[[b, doms[d], *h] for b, d, h in zip(P["benches"], P["bdom"], hard)],
        scores=[[int(i), int(j), round(float(y), 4)] for i, j, y in zip(P["si"], P["sj"], P["y"])],
        sources=list(P["sources"]), costs=[[int(i), int(j), float(f"{math.exp(z):.4g}")] for i, j, z in zip(P["ci"][real], P["cj"][real], P["z"][real])])))


# where the benchmarks that did not come from a paper were collected
FROM = [(r"Wide: national (.*)", None), (r"Vendor: llm-stats|Vendor: SWE", "llm-stats"), (r"PwC:", "paperswithcode"), (r"Community:", "kaggle"), (r"Wide: hfopenllm", "open-llm-leaderboard"),
        (r"Wide: llm-jp", "llm-jp"), (r"Wide: arena", "arena"), (r"Wide: ugi", "ugi"), (r"Wide: openhands", "openhands"), (r"Vals", "vals"), (r"MathArena", "matharena"), (r"Harness", "harness"),
        (r"(Wide|Behaviour|Board): ", "eee"), (r"", "epoch")]


GROUPS = {"hfopenllm_v2": "Open LLM Leaderboard", "helm_lite": "HELM Lite", "helm_classic": "HELM Classic", "helm_capabilities": "HELM Capabilities", "helm_safety": "HELM Safety", "helm_mmlu": "HELM", "wild": "WildBench runs",
          "openeval": "OpenEval", "open-medical-llm": "Open Medical-LLM Leaderboard", "lm-harmony": "LM Harmony", "livebench": "LiveBench", "ugi": "UGI Leaderboard", "llm-jp": "Open Japanese LLM Leaderboard",
          "swissai_apertus_evals": "Apertus evaluations", "reward-bench": "RewardBench", "reward-bench-2": "RewardBench 2", "arena": "Arena", "open-benchmarks": "Kaggle", "bfcl": "BFCL", "judgebench": "JudgeBench",
          "openhands": "OpenHands Index", "tau-bench": "tau-bench", "deepmind": "Kaggle", "openai": "Kaggle", "epoch": "Epoch AI", "llm-stats": "LLM Stats"}


BOARDS = {"openvlm": "OpenVLM Leaderboard", "openpt": "Open Portuguese LLM Leaderboard", "oall": "Open Arabic LLM Leaderboard", "oall2": "Open Arabic LLM Leaderboard 2", "openjp": "Open Japanese LLM Leaderboard",
          "openko": "Open Ko-LLM Leaderboard", "openpl": "Open PL LLM Leaderboard", "rele": "ReLE", "aragen": "AraGen Leaderboard", "openke": "Open Kenyan LLM Leaderboard"}
WORDS = {w.lower(): w for w in """MMLU MMMU MBPP GSM8K GPQA AIME AIME24 AIME25 AMC HMMT IMO IPhO SWE ARC AGI HLE BBH BBEH AI2D OCRBench OCRBench-v2 DocVQA TextVQA ChartQA CharXiv InfographicVQA InfoVQA VQAv2 VizWiz GQA OKVQA A-OKVQA ScienceQA
MathVista MathVision MathVerse WeMath MMStar MMBench MME MMVP MMVet MVBench EgoSchema VideoMME POPE BLINK RealWorldQA HallusionBench HumanEval LiveCodeBench BigCodeBench LiveBench OlympiadBench IFEval IFBench BoolQ PIQA SIQA SciQ RACE
WinoGrande HellaSwag TriviaQA SimpleQA HotpotQA MuSiQue NaturalQuestions OpenBookQA CommonsenseQA StrategyQA TruthfulQA DROP SQuAD CMMLU C-Eval CEval AGIEval MuSR ZebraLogic BrowseComp GAIA WebArena VisualWebArena OSWorld AppWorld AndroidWorld ALFWorld WebShop
BFCL ToolBench LongBench RULER InfiniteBench FinQA TAT-QA ConvFinQA SQL BIRD NL2SQL NL2Bash COPA CoLA SST MNLI MultiNLI SNLI QNLI RTE WiC XNLI XCOPA MGSM FLORES WMT BLEU LLM LLMs VLM MLLM QA VQA MCQ EM F1 API CUDA GPU RTL HDL HTML CSS JSON XML PDF GUI UI UX 3D 2D 4D RAG KG
CT MRI US UK EU USMLE CFA CPA LSAT SAT GRE GMAT OCR ASR TTS CAD SVG LaTeX GitHub Python Java JavaScript TypeScript Rust C++ Kotlin Swift Lean Lean4 Coq Isabelle Verilog Fortran Kubernetes Linux Android iOS English Chinese Japanese Korean Arabic Hindi German French
Spanish Portuguese Italian Russian Polish Turkish Persian Vietnamese Thai Indonesian Bengali Urdu Tamil Telugu Swahili Kiswahili Estonian Ukrainian Greek Hebrew Dutch Danish Swedish Norwegian Finnish Czech Hungarian Romanian Sanskrit NYT CMS TY25 EN ZH CN NLP NLI NER POS SEO TPC TSP LogiQA ReClor FOLIO PrOntoQA AR-LSAT KorNAT""".split()}
SOLID = [k for k in WORDS if "-" in k]


def tidy(s):
    """A benchmark's short label as a name: "taxcalcbench-ty25" becomes "TaxcalcBench TY25"."""
    m = re.match(r"(\w+)-(.+)$", s)
    if m and m[1] in BOARDS:
        return f"{tidy(m[2])} ({BOARDS[m[1]]})"
    out = []
    for k in SOLID:
        s = re.sub(rf"(?<![\w-]){re.escape(k)}(?![\w])", WORDS[k].replace("-", "\u2011"), s)
    for w in s.split("-"):
        if w.lower() in WORDS:
            w = WORDS[w.lower()]
        elif w.endswith("bench") and w == w.lower() and len(w) > 5:
            w = w[0].upper() + w[1:-5] + "Bench"
        elif w == "bench" and out and " " not in out[-1]:
            out[-1] = out[-1][0].upper() + out[-1][1:] + "-Bench"
            continue
        elif not out:
            w = w[:1].upper() + w[1:]
        out.append(w)
    return " ".join(out).replace("\u2011", "-")


def title(b, known):
    """A benchmark's name for people, with the collection it was read from unless that was a paper."""
    if b in known:
        return known[b]
    if b.startswith("Vals rsi-"):
        return "Vals RSI Index: " + b[9:].replace("_", " ").replace("lm ", "LM ")
    kind, _, rest = b.partition(": ")
    if not rest:
        return b.replace("_", " ")
    if b.startswith("Wide: paper "):
        return tidy(re.sub(r"^Wide: paper ", "", b).replace("_", " "))
    if kind == "Community":
        return tidy(re.sub(r"^[\w-]+\.(?=.)", "", rest.removeprefix("kaggle.")).replace("_", "-")) + " (Kaggle)"
    if kind == "PwC":
        return tidy(rest.split(".", 1)[-1].replace("_", " ").replace(" ", "-")) + " (Papers with Code)"
    m = re.match(r"([\w-]+)[ .](.+)$", rest)
    if not m:
        return tidy(rest.replace("_", " ")) + " (Every Eval Ever)" * (kind != "Board")
    g, name = m.groups()
    if re.fullmatch(r"[\d.]+", name):   # a version, not a part of a collection
        return tidy(rest.replace("_", " ")) + {"Kaggle": " (Kaggle)", "Vendor": " (reported by makers)"}.get(kind, "")
    if g == "national":
        return tidy(name.replace("_", " "))
    name = re.sub(r"^(?:%s|%s-leaderboard|%s)\." % (re.escape(g), re.escape(g), re.escape(g.replace("-", "_"))), "", name).replace("_", " ")
    return f"{tidy(name)} ({GROUPS.get(g) or ('aiXamine' if g.startswith('aixamine') else g.replace('_', ' '))})"


def dear(by_b, cost, usual, M, B, base, level):
    """What each benchmark costs to run, next to what the same models usually cost: the middle over the models with a cost there.
    Where nobody reported one, go by its difficulty: harder benchmarks cost more."""
    out, H, Y = {}, [], []
    for j, L in by_b.items():
        by = collections.defaultdict(list)
        for i, _ in L:
            z, u = cost.get((i, j)), usual.get(M[base[i]]["id"])
            if z and u and not M[base[i]]["human"]:   # the middle level when the source names none
                by[base[i]].append(math.log(z) - (math.log(u[level(i)]) if level(i) in u else np.median(np.log(list(u.values())))))
        if by:
            out[j] = float(np.median([np.median(v) for v in by.values()]))
            if len(by) >= 3 and 50 <= B[j][3] <= 150:
                H.append((B[j][3] - 100) / 10)
                Y.append(out[j])
    fit, (lo, hi) = np.polyfit(H, Y, 2), np.quantile(H, [.03, .97])
    print(f"cost by difficulty from {len(H)} benchmarks:", *(f"{100 + 10 * h:.0f}: x{math.exp(np.polyval(fit, h)):.2f}" for h in np.linspace(lo, hi, 6)))
    return [float(f"{math.exp(out[j] if j in out else np.polyval(fit, min(hi, max(lo, (B[j][3] - 100) / 10)))):.4g}") for j in range(len(B))]


def tables(M, B, names, n_m, n_b, clean, maker):
    """The fitted results as plain tables in results/."""
    out = fetch.DATA.parent / "results"
    out.mkdir(exist_ok=True)

    def write(name, head, rows):
        with open(out / name, "w", encoding="utf8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(head)
            w.writerows(rows)

    ends = lambda k: [k + "_low", k, k + "_high"]
    cents = lambda c: [f"{x:.3g}" for x in c] if c else ["", "", ""]
    fields = ["coding", "research", "math", "science", "work", "medicine", "vision"]
    write("models.csv", ["model", "company", "released", "weights", "benchmarks", *ends("capability"), *ends("cost_usd"), *(x for f in fields for x in ends(f))],
          [[clean(m["name"]), maker(m["org"], m["name"]), m["date"], "open" if m["open"] else "closed", n_m[b], *m["cap"], *cents(m["cost"]), *(x for f in fields for x in m["by"].get(f, ["", "", ""]))]
           for b, m in sorted(enumerate(M), key=lambda t: (n_m[t[0]] < 20, -t[1]["cap"][1])) if not m["human"]])
    write("benchmarks.csv", ["benchmark", "field", "models", *ends("difficulty")], [[names[j], "general" if b[1] == "other" else b[1], n_b[j], *b[2:5]] for j, b in enumerate(B)])
    D = json.loads((OUT / "frontier.json").read_text())
    v = D["views"]["overall"]
    write("frontier.csv", ["model", "company", "released", "weights", *ends("capability"), *ends("cost_usd"), "cost_from", "enough_evidence", "chance_on_frontier", "chance_near_frontier"],
          [[clean(c["name"]), maker(c["org"], c["name"]), str(c["date"])[:10], "open" if c["open"] else "closed", *cap, *cents(c["cost"]), "list price only" if c["est"] else "reported costs", *(["no", "", ""] if c["thin"] else ["yes", p, near])]
           for c, cap, p, near in sorted(zip(D["configs"], v["cap"], v["all_any"]["p"], v["all_any"]["near"]), key=lambda t: -t[1][1])])


def slugs(names, kind, first=()):
    """An address for each. The names that come first keep the plain one."""
    seen, out = collections.Counter(), {}
    for k in sorted(range(len(names)), key=lambda k: k not in first):
        n = names[k]
        s = re.sub(r"[^a-z0-9]+", "-", n.lower().replace("+", " plus ")).strip("-")[:70] or "x"
        seen[s] += 1
        out[k] = f"{kind}-{s}" + (f"--{seen[s]}" if seen[s] > 1 else "")
    return [out[k] for k in range(len(names))]


def build(known, maker, clean, used):
    d = json.loads((OUT / "explore.json").read_text())
    root = OUT / "explore"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    put = lambda f, x: (root / f).write_text(json.dumps(x, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    src = [s for s in collected.rows("sources.csv") if s["title"] in used]   # those that went into this fit
    at = {s["source"]: k for k, s in enumerate(src)}
    papers = collections.defaultdict(dict)
    for r in collected.rows("results.csv"):
        papers[r["benchmark"]][r["source"]] = 1
    nation = sorted((s for s in at if "leaderboard" in s), key=len, reverse=True)

    def where(b):
        if b.startswith("Wide: paper "):
            return [at[s] for s in papers[b[12:]] if s in at]
        for pat, s in FROM:
            if re.match(pat, b):
                s = s or next((x for x in nation if b[15:].startswith(x) or x in b), "eee")
                return [at[s]] if s in at else []

    with open(fetch.DATA / "collected/links.csv", encoding="utf8", newline="") as f:   # a benchmark's own page, as its collection records it
        links = {r["benchmark"]: r["url"] for r in csv.DictReader(f)}
    M, B = d["models"], d["benches"]
    names = [title(b[0], known) for b in B]
    same = collections.Counter(n.lower() for n in names)
    names = [f"{n} (Epoch AI)" if same[n.lower()] > 1 and ": " not in b[0] else n for n, b in zip(names, B)]
    ms, bs = slugs([m["id"] for m in M], "model"), slugs(names, "benchmark", {j for j, b in enumerate(B) if b[0] in known})
    base = d["base"]
    by_b, by_m, cost, on = collections.defaultdict(list), collections.defaultdict(list), {}, {b[0]: j for j, b in enumerate(B)}
    spare = collections.defaultdict(list)   # costs on tasks for which there is no score
    for i, j, usd in d["costs"]:
        s = d["sources"][j]
        k = on.get("Wide: paper " + s.removeprefix("Cost: "), on.get(s))
        if k is not None:
            cost[i, k] = usd
        else:
            spare[base[i]].append([title(s.removeprefix("Cost: "), {}), d["levels"][i], usd])
    for i, j, y in d["scores"]:
        by_b[j].append((i, y))
    rank = {}
    for j, L in by_b.items():
        best = {}   # a model is ranked by its best level, among models only
        for i, y in L:
            if not M[base[i]]["human"]:
                best[base[i]] = max(y, best.get(base[i], -1))
        up = sorted(best.values())
        for i, y in L:
            rank[i, j] = [len(up) - bisect.bisect_right(up, y) + 1 - (best.get(base[i], -1) > y), len(up)]   # not counting its own better level
            by_m[base[i]].append((i, j, y))
    plain = [bool(data.NO_LEVELS.match(m["id"])) for m in M]
    level = lambda i: "" if d["levels"][i] in ("default", "unknown") or plain[base[i]] and d["levels"][i] in data.EFFORTS else d["levels"][i]
    for m, p in zip(M, plain):
        if p:
            m["name"] = re.sub(r" \((%s)\)$" % "|".join(data.EFFORTS), "", m["name"])
    lists = lambda n: [{} for _ in range(n)]
    sm, sb = lists(SHARDS), lists(SHARDS)
    for b, m in enumerate(M):
        rows = [[j, level(i), round(y, 3), *rank[i, j], cost.get((i, j))] for i, j, y in sorted(by_m[b], key=lambda t: (-len(by_b[t[1]]), t[1], -t[2]))]
        sm[b % SHARDS][b] = dict(by=m["by"], cap=m["cap"], cost=m["cost"] and [float(f"{x:.3g}") for x in m["cost"]], rows=rows, spare=spare[b])
    for j in range(len(B)):
        rows = [[base[i], level(i), round(y, 3), cost.get((i, j))] for i, y in sorted(by_b[j], key=lambda t: -t[1])]
        sb[j % SHARDS][j] = dict(hard=B[j][2:], src=where(B[j][0]), url=links.get(B[j][0], ""), rows=rows)
    for k in range(SHARDS):
        put(f"m{k}.json", sm[k])
        put(f"b{k}.json", sb[k])
    n_m = [len({(j) for _, j, _ in by_m[b]}) for b in range(len(M))]
    n_b = [len({base[i] for i, _ in by_b[j]}) for j in range(len(B))]
    usual = collections.defaultdict(dict)   # each model's cost per task over all benchmarks, by thinking level
    for c in json.loads((OUT / "frontier.json").read_text())["configs"]:
        usual[c["base"]].setdefault("" if c["effort"] in ("default", "unknown") or data.NO_LEVELS.match(c["base"]) else c["effort"], float(f"{c['cost'][1]:.3g}"))
    by_usual = dear(by_b, cost, usual, M, B, base, level)
    put("names.json", dict(models=[[clean(m["name"]), maker(m["org"], m["name"]), m["date"], int(m["open"]), m["cap"][1], n_m[b], ms[b], int(m["human"]), usual.get(m["id"], 0), m.get("seen", "")] for b, m in enumerate(M)],
                           benches=[[names[j], B[j][1], B[j][3], n_b[j], bs[j], int(B[j][0] in known), by_usual[j]] for j in range(len(B))]))
    put("sources.json", [[s["title"], s["url"], s["licence"]] for s in src])
    # the picture: each score by its model's release date and its benchmark's difficulty
    day = lambda s: datetime.date.fromisoformat((s + "-01-01")[:10] if len(s) == 4 else (s + "-01")[:10]).toordinal()
    dated = [day(m["date"]) if m["date"] else None for m in M]
    pts = [(dated[base[i]], B[j][3], y) for i, j, y in d["scores"] if dated[base[i]] and not M[base[i]]["human"]]
    x0, x1, y0, y1, nx, ny = day("2022-01-01"), max(p[0] for p in pts) + 1, 60, 140, 320, 130
    cell = collections.defaultdict(list)
    for x, h, y in pts:
        if x >= x0 and y0 <= h < y1:
            cell[int((x - x0) / (x1 - x0) * nx), int((h - y0) / (y1 - y0) * ny)].append(y)
    put("map.json", dict(from_="2022-01-01", to=datetime.date.fromordinal(x1).isoformat(), y=[y0, y1], n=[nx, ny], shown=sum(map(len, cell.values())),
                         cells=[[*k, len(v), round(100 * sum(v) / len(v))] for k, v in sorted(cell.items())]))
    tables(M, B, names, n_m, n_b, clean, maker)
    used = {s for j in range(len(B)) for s in where(B[j][0])}
    n = dict(scores=len(d["scores"]), models=sum(not m["human"] for m in M), benchmarks=len(B), sources=len(src))
    page = (fetch.DATA.parent / "site/explore.html").read_text(encoding="utf-8")
    for k, v in n.items():
        page = page.replace(f"<!--{k}-->", f"{v:,}")
    (OUT / "explore.html").write_text(page, encoding="utf-8")
    print(n, "sources reached", len(used), "map", len(cell), "size MB", round(sum(f.stat().st_size for f in root.iterdir()) / 1e6, 1))
    return n["models"]
