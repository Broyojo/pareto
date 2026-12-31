"""Community fine-tunes tested after the Open LLM Leaderboard closed (March 2025).

UGI Leaderboard (Apache 2.0): only its general-knowledge scores; the rest measures refusals, politics and writing style.
Local LLM Leaderboard (Hugging Face OpenEvals): agent benchmarks on fine-tunes and compressed versions of open models.
Compressed versions aren't separate models: each model or fine-tune gets its least compressed run, nothing below 4 bits.
"""
import collections, csv, json, math, re, urllib.request

UGI = "https://huggingface.co/spaces/DontPlanToEnd/UGI-Leaderboard/resolve/main/ugi-leaderboard-data.csv"
LOCAL = "https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/resolve/main/"
QUANT = r"(?:UD-|GSQ-RCO |QUASAR |Magnitude QAD |QAD-|EXL3 |Ora |oQ)?(?:FP\d+|BF16|MXFP\d|NVFP4|INT4|I?Q\d\w*|[\d.]+ ?bpw|4h-mtp|Ternary)$"


def fetch(root):
    d = root / "finetunes"
    d.mkdir(parents=True, exist_ok=True)
    for url, f in [(UGI, "ugi.csv")] + [(LOCAL + n, "local_" + n) for n in ("results.json", "index.json", "tb21.json", "tb41.json", "ple.json")]:
        urllib.request.urlretrieve(url, d / f)


def ugi(root):
    f = root / "finetunes/ugi.csv"
    return list(csv.DictReader(f.open(encoding="utf-8-sig"))) if f.exists() else []


def label(n):
    """'(reasoning_effort=high)' -> '(high)', '(thinking=enabled)' -> '(thinking)'"""
    n = re.sub(r"\(reasoning(?:_effort)?=(\w+)\)", r"(\1)", n)
    return re.sub(r"\((?:thinking=(?:enabled|True)|<think> prefill|[^()]* reasoning)\)", "(thinking)", n)


def ugi_dates(root):
    for r in ugi(root):
        p = r["Release Date"].split("/")
        if len(p) == 3:
            yield r["author/model_name"], f"{p[2]}-{int(p[0]):02d}-{int(p[1]):02d}"


def rank(q, api):
    """Lower is less compressed; None is too compressed to stand for the model."""
    if api: return 0
    n = re.search(r"\d+(\.\d+)?", q.split()[-1] if "bpw" not in q else q.replace("EXL3", ""))
    if "Ternary" in q or not n: return None
    n = float(n[0])
    return None if n < 4 else 1 + (16 - min(n, 16))


def local(root):
    """[(model, effort or None, table, row, rank)]"""
    T = {f: json.loads((root / f"finetunes/local_{f}.json").read_text())["rows"] for f in ("results", "tb21", "tb41", "ple") if (root / f"finetunes/local_{f}.json").exists()}
    full = {}   # short name on the board -> the model it stands for
    for r in T.get("tb21", []) + T.get("tb41", []) + T.get("results", []):   # the first two name the exact version
        short = re.sub(QUANT, "", re.sub(r"\s*\(.*\)$|\s+1M ctx.*$", "", r["model"])).strip()
        full.setdefault(short, r["repo"].split("/")[-1] if r.get("repo") and r["engine"] == "API" else None)
        if short.lower().replace(" ", "-") == r["family"].lower().replace(" ", "-") or r["family"].startswith(short + "-"):
            full[short] = full[short] or r["family"]
    out = []
    for t, rows in T.items():
        for r in rows:
            par = (re.search(r"\((.*)\)$", r["model"]) or [0, ""])[1]
            name = re.sub(r"\s*\(.*\)$|\s+1M ctx.*$", "", r["model"]).strip()
            q = re.search(QUANT, name)
            short = re.sub(QUANT, "", name).strip()
            k = rank(q[0], "API" in par) if q else 5
            if k is not None:
                e = next((x for x in re.split(r", ?", par) if x in ("low", "medium", "high", "xhigh", "max")), None)
                out.append((re.sub(r"^Muse Glimmer 1.5(?!-)", "Muse-Glimmer-1.5-30B", full.get(short) or short), e, t, r, k))
    return out


def boards(root):
    """{board: ({model name: score 0-1}, collection)}"""
    out = {}
    U = [r for r in ugi(root) if r["Textbook"]]
    for col in ("Textbook", "Pop Culture", "World Model") if U else ():
        v = {label(r["author/model_name"]): float(r[col]) / 100 for r in U if r[col]}
        out[f"Wide: ugi {col}"] = ({m: min(max(x, 0), 1) for m, x in v.items()}, "ugi")
    best = collections.defaultdict(dict)
    for m, e, t, r, k in local(root):
        if t == "results":
            y, b = r["pass_rate"], "deepswe" + ("" if r["harness"] == "Pi" else " terminus")
        else:
            y = r.get({"tb21": "tb21_score", "tb41": "tb41_score", "ple": "ple_score"}[t])
            b = {"tb21": "terminal-bench-2.1", "tb41": "terminal-bench-4.1", "ple": "ple"}[t]
            if t != "ple" and (r[t + "_scored"] or 0) < .9 * r[t + "_total"]:
                continue
        n = m + (f" ({e})" if e else "")
        if y is not None and k < best[b].get(n, (99,))[0]:
            best[b][n] = (k, y / 100)
    return out | {f"Wide: local {b}": ({m: y for m, (_, y) in v.items()}, "local") for b, v in best.items() if len(v) >= 5}


def costs(root):
    """Log $ per task for runs through an API. Rented-GPU runs are left out: they price an hour of hardware, not the model."""
    for m, e, t, r, _ in local(root):
        if t == "results" and r["cost_per_task"] and r["cost_basis"].startswith("API"):
            yield m, e, "Cost: local deepswe" + ("" if r["harness"] == "Pi" else " terminus"), math.log(r["cost_per_task"])


if __name__ == "__main__":
    from . import extra
    fetch(extra.latest())
