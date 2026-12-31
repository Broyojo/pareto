"""Which model is the best right now, ignoring cost?  usage: best [variant ...]

Each model is represented by its strongest effort level (highest average estimate), then we count how
often it comes out on top across posterior draws. Picking the winner per draw first would favour models
with many poorly measured settings.
"""
import json, subprocess, sys, numpy as np
from . import data, extra, fetch, model

OUT = fetch.DATA.parent / "out"
VARIANTS = {"everything": {}, "no_matharena": dict(use=tuple(u for u in extra.USE if u != "matharena")), "count_cut_short": dict(max_cut_short=.5)}


def run(name):
    root = fetch.latest()
    scores, costs, meta, basket = data.load(root)
    scores, costs, meta, *_ = extra.merge(scores, costs, meta, basket, epoch_root=root, **VARIANTS[name])
    P = model.prepare(scores, costs, weights=extra.WEIGHTS)
    S, diag = model.fit(P, 1000, 1000, chains=3)
    if diag["capability"]["rhat_max"] > 1.1:
        raise SystemExit(f"{name}: did not converge {diag}")
    cutoff = f"{int(root.name[6:10]) - 1}{root.name[10:]}"
    first = np.array([np.flatnonzero(P["base"] == b)[0] for b in range(len(P["bases"]))])
    g = S["cap"][:, first]; m, sd = g.mean(1, keepdims=True), g.std(1, keepdims=True)
    seen = {}
    for i, j in zip(P["si"], P["sj"]):
        seen.setdefault(P["base"][i], set()).add(j)
    nscore = np.bincount(P["si"], minlength=len(P["configs"]))
    recent = np.array([meta.get(c, {}).get("date", "") >= cutoff for c in P["configs"]])
    out = {"diagnostics": diag}
    for v in ["overall", *data.TABS]:
        d = None if v == "overall" else model.DOMS.index(v)
        cap = S["cap"] if d is None else S["cap"] + S["dev"][:, P["base"], d]
        cap = 100 + 10 * (cap - m) / sd
        n = {b: sum(d is None or P["bdom"][j] == d for j in js) for b, js in seen.items()}
        reps = []
        for b in np.unique(P["base"]):
            ix = np.flatnonzero((P["base"] == b) & recent & (nscore >= 3))
            if len(ix) and n.get(b, 0) >= (4 if d is None else 1):
                reps.append(ix[np.argmax(cap[:, ix].mean(0))])
        C = cap[:, reps]
        order = np.argsort(-C, 1)
        rank = np.argsort(order, 1)
        rows = [dict(id=P["configs"][i], p_best=float((rank[:, k] == 0).mean()), p_top3=float((rank[:, k] < 3).mean()),
                     cap=np.quantile(C[:, k], [.1, .5, .9]).round(1).tolist(), n_benchmarks=int(n[P["base"][i]]),
                     n_coding=int(sum(P["bdom"][j] == model.DOMS.index("coding") for j in seen[P["base"][i]])))
                for k, i in enumerate(reps)]
        out[v] = sorted(rows, key=lambda r: -r["cap"][1])[:12]
    (OUT / f"best_{name}.json").write_text(json.dumps(out))


def main():
    names = sys.argv[1:] or list(VARIANTS)
    if len(names) == 1:
        return run(names[0])
    ps = [subprocess.Popen([sys.executable, "-m", "pareto.best", n]) for n in names]
    if any([p.wait() for p in ps]):
        raise SystemExit("a variant failed")
    for n in names:
        r = json.loads((OUT / f"best_{n}.json").read_text())
        print(f"\n#### {n}  rhat {r['diagnostics']['capability']['rhat_max']}")
        for v in ["overall", *data.TABS]:
            print(f"== {v}")
            for x in r[v][:7]:
                print(f"  {x['id']:38s} best {x['p_best']:.0%} top3 {x['p_top3']:.0%}  {x['cap'][1]} [{x['cap'][0]}, {x['cap'][2]}]  benchmarks {x['n_benchmarks']} (coding {x['n_coding']})")


if __name__ == "__main__":
    main()
