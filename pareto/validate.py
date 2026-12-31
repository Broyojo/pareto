"""Does each data source help? Hide results for recent models, refit, predict them.

Hides whole (model, benchmark family) groups, all effort levels at once, so nothing leaks from a sibling setting.
Hidden results come from Epoch, MathArena and Terminal-Bench, never from the sources being tested, and every
variant faces the same ones, on two random splits.
usage: validate [variant:split ...]     (no args: run everything, three at a time)
"""
import json, re, subprocess, sys, numpy as np, jax
from scipy.stats import spearmanr
from . import data, extra, fetch, model, wide

OUT = fetch.DATA.parent / "out"
RECENT = "2026-07-01"
BASE = ("cursor", "matharena", "tbench")
CORE = BASE + ("agent", "code")
VARIANTS = {"before": (CORE, True), "+vals": (CORE + ("vals",), True),
            "+vals+kaggle": (CORE + ("vals", "kaggle"), True), "everything": ("everything", True),
            "equal": ("everything", True), "unweighted": ("everything", True), "separate": ("everything", True),
            "newdata": ("everything", True), "newdata_round16": ("everything", True), "newdata_round17": ("everything", True), "newdata_round18": ("everything", True), "newdata_round19": ("everything", True), "newdata_round20": ("everything", True), "newdata_round21": ("everything", True), "newdata_round22": ("everything", True), "newdata_round23": ("everything", True), "newdata_round24": ("everything", True), "newdata_round25": ("everything", True), "newdata_round26": ("everything", True), "newdata_round27": ("everything", True), "newdata_round28": ("everything", True), "newdata_round29": ("everything", True), "newdata_round30": ("everything", True), "newdata_round31": ("everything", True), "newdata_round32": ("everything", True), "newdata_round33": ("everything", True), "newdata_round34": ("everything", True), "newdata_round35": ("everything", True), "newdata_round36": ("everything", True), "newdata_round37": ("everything", True), "newdata_round38": ("everything", True), "newdata_round39": ("everything", True), "newdata_round40": ("everything", True), "newdata_round41": ("everything", True), "newdata_round42": ("everything", True), "newdata_round43": ("everything", True), "newdata_round44": ("everything", True), "newdata_round45": ("everything", True), "newdata_round46": ("everything", True), "newdata_round47": ("everything", True), "newdata_round48": ("everything", True), "newdata_oldfields": ("everything", True), "newdata_fields": ("everything", True), "newdata_makers": ("everything", True), "newdata_round3": ("everything", True), "newdata_round4": ("everything", True), "newdata_round5": ("everything", True), "newdata_round6": ("everything", True), "newdata_round7": ("everything", True), "newdata_round8": ("everything", True), "newdata_round9": ("everything", True), "newdata_round10": ("everything", True), "newdata_round11": ("everything", True), "newdata_round12": ("everything", True), "newdata_round13": ("everything", True), "newdata_round14": ("everything", True), "newdata_capcost": ("everything", True), "newdata_round15": ("everything", True), "newdata_tokens": ("everything", True), "newdata+tunes": ("everything", True)}   # equal: all sources count the same; unweighted: repeats too; separate: equal, but capability and cost fitted apart; newdata: separate, after adding
                                                          # measured costs and fine-tunes; +tunes: fine-tunes inside the fit
SPLITS = (3, 4)
AGENTIC = {"Terminal-Bench 4.1", "CursorBench", "FrontierCode", "FrontierSWE", "MirrorCode", "Terminal Bench", "PostTrainBench",
           "ExploitBench", "OSWorld 2.0", "APEX-Agents", "GDPval-AA"}


def run(job):
    name, split = job.split(":")
    use, rich = VARIANTS[name]
    quirks = True
    root = fetch.latest()
    raw = data.load(root)
    scores, costs, meta, *_ = extra.merge(*raw, BASE, root)
    rng = np.random.default_rng(int(split))
    recent = lambda c: meta.get(c, {}).get("date", "") >= RECENT
    base = lambda c: data.split(c)[0]
    def pick(T, frac, need):
        groups = sorted({(base(c), data.family(b)) for c, b in T if recent(c)})
        per = {}
        for g, _ in groups: per[g] = per.get(g, 0) + 1
        groups = [g for g in groups if per[g[0]] >= need]
        chosen = {groups[i] for i in rng.choice(len(groups), int(len(groups) * frac), False)}
        return {k for k in T if (base(k[0]), data.family(k[1])) in chosen}, chosen
    (hs, gs), (hc, gc) = pick(scores, .2, 4), pick(costs, .35, 2)
    trs, trc, *_ = wide.everything(root, use_tokens=name == "newdata_tokens") if use == "everything" else extra.merge(*raw, use, root)
    unpriced = set()
    if use == "everything":   # also hide every measured cost of some models that have a list price
        listed = {base(c) for c, b in trc if b == wide.PRICE}
        full = sorted({base(c) for c, b in trc if b != wide.PRICE and base(c) in listed} - {g for g, _ in gc})
        unpriced = {full[i] for i in np.random.default_rng(int(split) + 100).choice(len(full), 30, False)}
    lost = {k: v for k, v in trc.items() if base(k[0]) in unpriced and k[1] != wide.PRICE}
    trc = {k: v for k, v in trc.items() if k not in lost}
    trs, trc = ({k: v for k, v in T.items() if (base(k[0]), data.family(k[1])) not in g} for T, g in ((trs, gs), (trc, gc)))   # other sites' copies too
    if use == "everything":
        trs, side = wide.split(trs)
        if name.endswith("+tunes"):
            on = {b for _, b in trs}
            trs |= {k: v for k, v in side.items() if k[1] in on}
    P = model.prepare(trs, trc, weights={} if use == "everything" and name != "everything" else wide.weights(), rich=rich, share=name != "unweighted", linked=not name.startswith(("separate", "newdata")), makers=name == "newdata_makers",
                      known=json.loads((OUT / "known.json").read_text()) if name == "newdata_capcost" else {})
    for seed in range(3):   # a chain occasionally gets stuck; never report such a fit
        S, diag = model.fit(P, *((600, 400) if use == "everything" else (600, 400)), chains=4, quirks=quirks, seed=seed)
        if diag["ok"]:
            break
    else:
        raise SystemExit(f"{job}: did not converge {diag}")
    ix = {n: {v: i for i, v in enumerate(P[n])} for n in ("configs", "benches", "sources")}
    out = {"diagnostics": diag, "n_scores": len(P["y"]), "n_costs": len(P["z"])}
    t = sorted(k for k in hs if k[0] in ix["configs"] and k[1] in ix["benches"])
    si, sj, y = np.array([ix["configs"][c] for c, _ in t]), np.array([ix["benches"][b] for _, b in t]), np.array([scores[k] for k in t])
    f = jax.vmap(lambda c, d, q, a, u: model.predict(P, c, d, q, a, si, sj, u))
    u = quirks * S["s_scell"][:, None] * rng.standard_normal((len(S["cap"]), len(t)))
    u = u + (S["sens"][:, sj] - 1) * S["eff"][:, P["lvl"][si]]
    mu = np.asarray(f(S["cap"], S["dev"], S["diff"], S["slope"], u))
    sim = mu + np.exp(S["lsd"][:, sj]) * rng.standard_t(5, mu.shape)
    cover = lambda y, s: float(((y >= np.quantile(s, .1, 0)) & (y <= np.quantile(s, .9, 0))).mean())
    hard = np.array([b in AGENTIC for _, b in t])
    out["raw"] = dict(score_keys=t, score_err=np.abs(y - mu.mean(0)).round(4).tolist(),
                      score_in=((y >= np.quantile(sim, .1, 0)) & (y <= np.quantile(sim, .9, 0))).tolist(), hard=hard.tolist())
    out["scores"] = dict(n=len(t), mean_abs_error=float(np.abs(y - mu.mean(0)).mean()), coverage_80=cover(y, sim))
    epoch_cost = {c for c, _ in costs.keys() - hc}
    t = sorted(k for k in hc if k[0] in epoch_cost and k[0] in ix["configs"] and k[1] in ix["sources"])
    ci, cj, z = np.array([ix["configs"][c] for c, _ in t]), np.array([ix["sources"][b] for _, b in t]), np.array([costs[k] for k in t])
    m = S["spend"][:, ci] + S["exp"][:, cj] + quirks * S["s_ccell"][:, None] * rng.standard_normal((len(S["cap"]), len(t)))
    m = m + (S["csens"][:, cj] - 1) * S["ceff"][:, P["lvl"][ci]]
    e = np.abs(z - np.median(m, 0))
    out["costs"] = dict(n=len(t), typical_factor=float(np.exp(np.median(e))), p90_factor=float(np.exp(np.quantile(e, .9))),
                        coverage_80=cover(z, m + S["csd"][:, cj] * rng.standard_t(5, m.shape)))
    sim = m + S["csd"][:, cj] * rng.standard_t(5, m.shape)
    if lost:   # one number per model: how far off is its overall cost level, judged from price alone?
        by = {}
        for (c, b), v in sorted(lost.items()):
            if c in ix["configs"] and b in ix["sources"]:
                i, j = ix["configs"][c], ix["sources"][b]
                by.setdefault(c, []).append(v - S["spend"][:, i] - S["exp"][:, j] - (S["csens"][:, j] - 1) * S["ceff"][:, P["lvl"][i]])
        off = {c: np.mean(v, 0) for c, v in by.items()}
        mid = np.abs([np.median(v) for v in off.values()])
        out["price_only"] = dict(models=len({base(c) for c in off}), settings=len(off), typical_factor=float(np.exp(np.median(mid))), p90_factor=float(np.exp(np.quantile(mid, .9))),
                                 bias=float(np.exp(np.median([np.median(v) for v in off.values()]))), coverage_80=float(np.mean([np.quantile(v, .1) <= 0 <= np.quantile(v, .9) for v in off.values()])))
        print(job, "price only", out["price_only"], flush=True)
    out["fit"] = {k: round(float(S[k].mean()), 3) for k in S if k.startswith("s_")}
    out["raw"] |= dict(cost_keys=t, cost_err=e.round(4).tolist(), cost_in=((z >= np.quantile(sim, .1, 0)) & (z <= np.quantile(sim, .9, 0))).tolist())
    (OUT / f"val_{job}.json").write_text(json.dumps(out))


def main():
    jobs = sys.argv[1:]
    if len(jobs) == 1:
        return run(jobs[0])
    jobs = jobs or [f"{n}:{s}" for n in VARIANTS for s in SPLITS]
    # finished fits are reused; delete out/val_* after changing data or model
    jobs = [j for j in jobs if not (OUT / f"val_{j}.json").exists()]
    for i in range(0, len(jobs), 2):
        ps = [subprocess.Popen([sys.executable, "-m", "pareto.validate", n]) for n in jobs[i:i + 2]]
        if any([p.wait() for p in ps]):
            raise SystemExit("a variant failed")
    report()


def report(VARIANTS=VARIANTS, against="before"):
    """Compare on results every variant could predict, with a bootstrap over (model, benchmark) groups."""
    VARIANTS = {n: v for n, v in VARIANTS.items() if all((OUT / f"val_{n}:{s}.json").exists() for s in SPLITS)}
    R = {n: [json.loads((OUT / f"val_{n}:{s}.json").read_text()) for s in SPLITS] for n in VARIANTS}
    def table(n, what, field):
        return {(s, *k): v for s, r in zip(SPLITS, R[n]) for k, v in zip(r["raw"][f"{what}_keys"], r["raw"][field])}
    res, rng = {}, np.random.default_rng(0)
    for what in ("score", "cost"):
        T = {n: (table(n, what, f"{what}_err"), table(n, what, f"{what}_in")) for n in VARIANTS}
        keys = sorted(set.intersection(*[set(t[0]) for t in T.values()]))
        grp = np.unique([f"{s}|{data.split(c)[0]}|{data.family(b)}" for s, c, b in keys], return_inverse=True)[1]
        hard = np.array([b in AGENTIC for *_, b in keys])
        ref = np.array([T[against][0][k] for k in keys])
        for n, (e, c) in T.items():
            e, c = np.array([e[k] for k in keys]), np.array([c[k] for k in keys])
            num, den = np.bincount(grp, e - ref), np.bincount(grp)
            ix = rng.integers(0, len(den), (4000, len(den)))
            lo, hi = np.quantile(num[ix].sum(1) / den[ix].sum(1), [.05, .95])
            r = res.setdefault(n, {})[what + "s"] = dict(n=len(keys), mean_abs_error=float(e.mean()), coverage_80=float(c.mean()), change_90=[float(lo), float(hi)])
            if what == "score":
                r |= dict(hard_error=float(e[hard].mean()), hard_n=int(hard.sum()), hard_coverage=float(c[hard].mean()))
            else:
                r |= dict(typical_factor=float(np.exp(np.median(e))), p90_factor=float(np.exp(np.quantile(e, .9))))
    for n, r in res.items():
        s, c = r["scores"], r["costs"]
        rh = f"{max(max(x['diagnostics']['rhat_99']) for x in R[n])}, unsettled {[len(x['diagnostics']['unsettled']) for x in R[n]]}"
        print(f"{n:22s} scores n={s['n']} err {s['mean_abs_error']:.4f} (change 90% {s['change_90'][0]:+.4f}..{s['change_90'][1]:+.4f}) cover {s['coverage_80']:.2f} | "
              f"agentic n={s['hard_n']} err {s['hard_error']:.4f} cover {s['hard_coverage']:.2f} | costs n={c['n']} x{c['typical_factor']:.2f} p90 x{c['p90_factor']:.2f} "
              f"mean log err {c['mean_abs_error']:.3f} ({c['change_90'][0]:+.3f}..{c['change_90'][1]:+.3f}) cover {c['coverage_80']:.2f} | rhat 99% {rh}")
    if against != "before":
        return
    # what the page shows: every hidden result of the newest round, both splits together
    last = max((n for n in R if re.fullmatch(r"newdata_round\d+", n)), key=lambda n: int(n[13:]), default=None)
    if last:
        err = {w: np.array([e for r in R[last] for e in r["raw"][w + "_err"]]) for w in ("score", "cost")}
        hit = {w: float(np.mean([x for r in R[last] for x in r["raw"][w + "_in"]])) for w in ("score", "cost")}
        res["final"] = dict(round=last, scores=dict(n=len(err["score"]), mean_abs_error=float(err["score"].mean()), coverage_80=hit["score"]),
                            costs=dict(n=len(err["cost"]), typical_factor=float(np.exp(np.median(err["cost"]))),
                                       p90_factor=float(np.exp(np.quantile(err["cost"], .9))), coverage_80=hit["cost"]))
        res["price_only"] = [r["price_only"] for r in R[last]]
    (OUT / "validation.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report(against=(sys.argv[2:] or ["before"])[0])
    else:
        main()
