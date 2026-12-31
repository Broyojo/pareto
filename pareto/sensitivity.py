"""Refit with some cost sources left out: does the frontier survive?  usage: sensitivity arc_agi,arc_agi_2"""
import json, sys, numpy as np
from . import data, extra, fetch, model
from .frontier import on_frontier


def main():
    drop = set(sys.argv[1].split(","))
    ref = json.loads((fetch.DATA.parent / "out/frontier.json").read_text())
    scores, costs, meta, basket = data.load(fetch.latest())
    scores, costs, *_ = extra.merge(scores, costs, meta, basket, epoch_root=fetch.latest())
    costs = {k: v for k, v in costs.items() if k[1] not in drop}
    P = model.prepare(scores, costs, weights=extra.WEIGHTS); S, diag = model.fit(P, 1000, 600)
    have = {P["configs"][i] for i in P["ci"]}
    ids = [c["id"] for c in ref["configs"]]; k = [j for j, i in enumerate(ids) if i in have]
    ix = np.array([P["configs"].index(ids[j]) for j in k])
    p = on_frontier(S["cap"][:, ix], S["spend"][:, ix]).mean(0)
    old_p = np.array([x or 0 for x in ref["views"]["overall"]["all_any"]["p"]])
    a = S["spend"][:, ix].mean(0); b = np.log([ref["configs"][j]["cost"][1] for j in k]); d = a - b; d -= np.median(d)
    print(f"drop {sorted(drop)}: {len(k)}/{len(ids)} candidates keep a cost; rhat {diag['cost']['rhat_max']}; "
          f"relative cost corr {np.corrcoef(a, b)[0,1]:.3f}, median shift x{np.exp(np.median(abs(d))):.2f}, p90 x{np.exp(np.quantile(abs(d), .9)):.2f}")
    top = [j for j in range(len(ids)) if old_p[j] >= .5]
    print("  was p>=.5 ->", ", ".join(f"{ids[j]} {old_p[j]:.2f}->{p[k.index(j)]:.2f}" if j in k else f"{ids[j]} (no cost left)" for j in top))
    print("  newly p>=.5:", ", ".join(ids[j] for n, j in enumerate(k) if p[n] >= .5 and old_p[j] < .5) or "none")


if __name__ == "__main__":
    main()
