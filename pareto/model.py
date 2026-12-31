"""Bayesian model of capability and cost. The two halves share nothing (unless linked=True), so scores alone set
capability and costs alone set spend; running them together is the same as two separate fits.

score(c, b)    = sigmoid(slope_b * (cap_c + dev_{model,domain(b)} - difficulty_b)) + noise
log cost(c, s) = spend_c + expense_s + noise

Both cap_c and spend_c = model effect + effort effect + a config-specific bit, so
effort levels of one model inform each other and thin data is shrunk, not trusted.
"""
import collections, re
import jax, jax.numpy as jnp, numpy as np, numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from . import data

numpyro.set_host_device_count(4)
LEVELS = data.EFFORTS + ["default", "budget", "thinking", "unknown", "prounknown", "proxhigh"]
DOMS = ["other", *data.FIELDS]
MAKERS = [("openai", r"gpt|^o\d|codex"), ("anthropic", r"claude"), ("google", r"gemini|gemma"), ("xai", r"grok"), ("deepseek", r"deepseek"), ("alibaba", r"qwen|qwq"),
          ("meta", r"muse|llama"), ("moonshot", r"kimi"), ("zhipu", r"glm"), ("minimax", r"minimax"), ("xiaomi", r"mimo"), ("mistral", r"mistral|magistral")]


def prepare(scores, costs, min_scores=3, weights={}, rich=True, share=True, linked=False, makers=False, known={}):
    """share: benchmarks of one family split a single vote per model setting.
    linked: let costliness go along with capability, so each one nudges the other.
    known: {model: capability from an earlier fit, standardised}. Lets capability inform cost without cost ever changing capability.
    makers: "high" may mean something else at each company, so each gets its own shift around the common effort effect."""
    n = collections.Counter(c for c, _ in scores)
    # keep a config if it, or its model as a whole, has enough scores to place it
    by_base = collections.Counter(data.split(c)[0] for c, _ in scores)
    keep = {c for c, _ in list(scores) + list(costs) if by_base[data.split(c)[0]] >= min_scores}
    sk, ck = [k for k in scores if k[0] in keep], [k for k in costs if k[0] in keep]
    P = dict(configs=sorted(keep), benches=sorted({b for _, b in sk}), sources=sorted({s for _, s in ck}))
    P["bases"] = sorted({data.split(c)[0] for c in keep})
    ix = {n: {v: i for i, v in enumerate(P[n])} for n in ("configs", "benches", "sources", "bases")}
    fam = collections.Counter((c, data.family(b)) for c, b in sk)
    P |= dict(
        base=np.array([ix["bases"][data.split(c)[0]] for c in P["configs"]]),
        lvl=np.array([LEVELS.index(data.split(c)[1]) for c in P["configs"]]),
        bdom=np.array([DOMS.index(data.domain(b)) for b in P["benches"]]),
        si=np.array([ix["configs"][c] for c, _ in sk]), sj=np.array([ix["benches"][b] for _, b in sk]),
        y=np.array([scores[k] for k in sk]),
        w=np.array([weights.get(b if b in weights else b.split(":")[0].split(" ")[0], 1) / (fam[c, data.family(b)] if share else 1) for c, b in sk]),
        ci=np.array([ix["configs"][c] for c, _ in ck]), cj=np.array([ix["sources"][s] for _, s in ck]),
        z=np.array([costs[k] for k in ck]), n_scores=n)
    P["price"] = np.array([s.startswith("Price") for s in P["sources"]])[P["cj"]]   # a list price is the same at every effort level
    P["lvlof"] = np.arange(len(LEVELS))   # effort cell -> level
    if makers:
        who = [next((i for i, (_, p) in enumerate(MAKERS) if re.search(p, data.split(c)[0].split("/")[-1].lower())), len(MAKERS)) for c in P["configs"]]
        cells, P["lvl"] = np.unique(np.array(who) * 100 + P["lvl"], return_inverse=True)
        P["lvlof"] = cells % 100
    P["makers"] = makers
    # One cell per model x benchmark family: all effort levels, and near-copies such as MathArena's monthly
    # sets, share a model's quirks there, so they don't count as independent evidence.
    P["linked"] = linked
    P["known"] = np.array([known.get(b, 0.) for b in P["bases"]]) if known else None
    P["rich"], cell = rich, lambda names: np.unique([data.family(n) if rich else n for n in names], return_inverse=True)[1]
    P["scell"], P["ccell"] = (np.unique(P["base"][i] * 10000 + cell(P[n])[j], return_inverse=True)[1]
                              for i, j, n in ((P["si"], P["sj"], "benches"), (P["ci"], P["cj"], "sources")))
    return P


def model(P, quirks=True):
    nb, nl, nc, nq, ns = len(P["bases"]), len(LEVELS), len(P["configs"]), len(P["benches"]), len(P["sources"])
    N, HN = dist.Normal, dist.HalfNormal
    def raw(name, *shape):
        return numpyro.sample(name, N(0, 1).expand(shape).to_event(len(shape)))
    s = {k: numpyro.sample("s_" + k, HN(v)) for k, v in
         dict(eff=.3, cfg=.2, dev=.3, spend=2., ceff=1., ccfg=.5, scell=.3, ccell=.7).items()}
    # the scale of capability is fixed by giving models unit spread
    eff, ceff = s["eff"] * raw("e", nl), s["ceff"] * raw("ce", nl)
    eff, ceff = eff[P["lvlof"]], ceff[P["lvlof"]]
    if P["makers"]:
        nm = len(P["lvlof"])
        eff = eff + numpyro.sample("s_meff", HN(.2)) * raw("me", nm)
        ceff = ceff + numpyro.sample("s_mceff", HN(.5)) * raw("mce", nm)
    cap = raw("g", nb)[P["base"]] + eff[P["lvl"]] + s["cfg"] * raw("u", nc)
    dev = s["dev"] * raw("dev", nb, len(DOMS))
    # deviations are relative to the model's overall level
    dev = dev - dev.mean(1, keepdims=True)
    rho = numpyro.sample("rho", N(0, 1)) if P["linked"] else 0.
    if P["known"] is not None:
        rho = 0.
        lift = numpyro.sample("lift", N(0, 1)) * P["known"][P["base"]]
    else:
        lift = 0.
    spend = lift + rho * cap + s["spend"] * raw("k", nb)[P["base"]] + ceff[P["lvl"]] + s["ccfg"] * raw("cu", nc)
    slope = jnp.exp(numpyro.sample("lslope", N(.5, .7).expand([nq]).to_event(1)))
    # Difficulty and expense are measured from the average model that took the benchmark. Otherwise every model and
    # benchmark can drift up or down together, which the sampler explores very slowly.
    tested = lambda x, i, j, n: jax.ops.segment_sum(x[i], j, n) / jax.ops.segment_sum(jnp.ones(len(i)), j, n)
    diff = tested(cap, P["si"], P["sj"], nq) - numpyro.sample("level", N(0, 2).expand([nq]).to_event(1)) / slope
    lsd = numpyro.sample("lsd", N(-2.7, .5).expand([nq]).to_event(1))
    zbar = np.bincount(P["cj"], P["z"], ns) / np.bincount(P["cj"], minlength=ns)
    exp_ = zbar - tested(spend, P["ci"], P["cj"], ns) + numpyro.sample("expense", N(0, 1).expand([ns]).to_event(1))
    # kept away from zero: with one result per model, noise and model quirks can't be told apart
    csd = numpyro.sample("csd", dist.LogNormal(-1.4, .5).expand([ns]).to_event(1))
    # thinking longer helps, and costs, more on some benchmarks than on others (1 = typical)
    sens, csens = (jnp.exp(.5 * raw(k, n)) if P["rich"] else jnp.ones(n) for k, n in (("se", nq), ("cse", ns)))
    for k, v in dict(eff=eff, ceff=ceff, sens=sens, csens=csens, cap=cap, spend=spend, dev_=dev, diff_=diff, slope=slope, exp_=exp_).items():
        numpyro.deterministic("o_" + k, v)
    quirk = quirks * s["scell"] * raw("qs", int(P["scell"].max()) + 1)[P["scell"]] + (sens[P["sj"]] - 1) * eff[P["lvl"]][P["si"]]
    cquirk = quirks * s["ccell"] * raw("qc", int(P["ccell"].max()) + 1)[P["ccell"]] + jnp.where(P["price"], -1, csens[P["cj"]] - 1) * ceff[P["lvl"]][P["ci"]]
    mu, sd = predict(P, cap, dev, diff, slope, quirk=quirk), jnp.sqrt(jnp.exp(2 * lsd) + FLOOR ** 2)[P["sj"]] / jnp.sqrt(P["w"])
    numpyro.sample("y", dist.StudentT(5, mu, sd), obs=P["y"])
    numpyro.sample("z", dist.StudentT(5, spend[P["ci"]] + exp_[P["cj"]] + cquirk, csd[P["cj"]]), obs=P["z"])


def predict(P, cap, dev, diff, slope, si=None, sj=None, quirk=0.):
    si, sj = P["si"] if si is None else si, P["sj"] if sj is None else sj
    return jax.nn.sigmoid(slope[sj] * (cap[si] + dev[P["base"][si], P["bdom"][sj]] - diff[sj] + quirk))


FLOOR = .02   # no benchmark is more repeatable than 2 points; without this, near-copies jam the sampler
SPREADS = dict(s_eff=.3, s_cfg=.12, s_dev=.12, s_spend=1.3, s_ceff=.5, s_ccfg=.3, s_scell=.15, s_ccell=.4, s_meff=.08, s_mceff=.25)   # from earlier fits


def start(P, quirks, chains, key, steps=6000):
    """Starting points from a quick approximate fit. From random starts, a chain sometimes gets stuck far from the answer."""
    # a quick fit tends to shrink the spreads to zero, which would trap the chains, so hold them at typical values
    spreads = {k: v for k, v in SPREADS.items() if P["makers"] or k not in ("s_meff", "s_mceff")}
    held = numpyro.handlers.condition(model, {k: jnp.array(v) for k, v in spreads.items()})
    guide = AutoNormal(held, init_scale=.05)
    svi = SVI(held, guide, numpyro.optim.ClippedAdam(.01), Trace_ELBO())
    r = svi.run(key, steps, P, quirks, progress_bar=False)
    out = {k: jnp.log(v) + .1 * jax.random.normal(jax.random.fold_in(key, 1000 + i), (chains,)) for i, (k, v) in enumerate(spreads.items())}
    for i, (k, v) in enumerate(r.params.items()):
        if k.endswith("_auto_loc"):
            sd = r.params[k[:-3] + "scale"]
            out[k[:-9]] = v + sd * jax.random.normal(jax.random.fold_in(key, i), (chains, *v.shape))   # unconstrained space
    return out


def fit(P, warmup=1000, samples=1000, chains=4, seed=0, quirks=True):
    m = MCMC(NUTS(model, target_accept_prob=.85, max_tree_depth=9), num_warmup=warmup, num_samples=samples,
             num_chains=chains, chain_method="vectorized" if jax.default_backend() == "gpu" else "parallel", progress_bar=False)
    m.run(jax.random.PRNGKey(seed), P, quirks, extra_fields=("diverging",), init_params=start(P, quirks, chains, jax.random.PRNGKey(seed + 100)))
    chained = m.get_samples(group_by_chain=True)
    # check the quantities we report, which don't depend on the arbitrary zero points
    c = {k: np.asarray(chained[k]) for k in ("o_cap", "o_spend", "o_exp_", "o_dev_")}
    cap = c["o_cap"]
    chk = {"capability": (cap - cap.mean(2, keepdims=True)) / cap.std(2, keepdims=True),
           "cost": c["o_spend"] + c["o_exp_"].mean(2, keepdims=True), "domain": c["o_dev_"]}
    diag = {"divergences": int(m.get_extra_fields()["diverging"].sum())}
    bad = np.zeros(cap.shape[2], bool)
    for k, v in chk.items():
        r = np.asarray(numpyro.diagnostics.split_gelman_rubin(v))
        if k != "domain":
            bad |= ~(r < 1.1)
            diag.setdefault("rhat_99", []).append(round(float(np.nanquantile(r, .99)), 3))
        n = np.asarray(numpyro.diagnostics.effective_sample_size(v))
        diag[k] = {"rhat_max": round(float(np.nanmax(r)), 3), "ess_min": int(np.nanmin(n)), "ess_median": int(np.nanmedian(n))}
    # A model whose sources contradict each other can have two plausible answers. A few of those are fine, as long as
    # they are left off the charts; more means the fit as a whole can't be trusted.
    diag["unsettled"] = [P["configs"][i] for i in np.flatnonzero(bad)]
    diag["ok"] = bool(bad.mean() <= .005 and max(diag["rhat_99"]) < 1.05)
    return {k[2:].rstrip("_"): np.asarray(v) for k, v in m.get_samples().items() if k.startswith("o_")} | \
           {k: np.asarray(v) for k, v in m.get_samples().items() if k in ("lsd", "csd", "rho", "lift") or k.startswith("s_")}, diag


def place(P, S, scores, weights, draws=200, prior=(-1., 1.)):
    """Capability of models left out of the fit (community fine-tunes), given the fitted benchmarks.

    They can't influence anything else. Returns {model: draws of capability, on the fit's raw scale}."""
    ix = {b: j for j, b in enumerate(P["benches"])}
    by = collections.defaultdict(list)
    for (c, b), y in scores.items():
        if b in ix:
            by[c].append((ix[b], y, weights.get(b.split(":")[0], 1)))
    by = {c: v for c, v in by.items() if len(v) >= 3}
    if not by:
        return {}, [0]
    grid = np.linspace(-6, 5, 221)
    pick = np.linspace(0, len(S["diff"]) - 1, draws).astype(int)
    rng, out = np.random.default_rng(0), {}
    order = sorted(by, key=lambda c: len(by[c]))   # models with similar numbers of scores together, so one with many doesn't slow the rest
    for at in range(0, len(order), 200):
        part = [by[c] for c in order[at:at + 200]]
        J, Y, W = (np.zeros((len(part), max(map(len, part))), t) for t in (int, float, float))
        for r, v in enumerate(part):
            J[r, :len(v)], Y[r, :len(v)], W[r, :len(v)] = zip(*v)
        got = np.empty((len(part), draws))
        for k, d in enumerate(pick):
            sd = np.sqrt(np.exp(2 * S["lsd"][d][J]) + FLOOR ** 2 + (S["s_scell"][d] * S["slope"][d][J] * .25) ** 2)
            mu = 1 / (1 + np.exp(-S["slope"][d][J][..., None] * (grid - S["diff"][d][J][..., None])))
            ll = (W[..., None] * -3 * np.log1p(((Y[..., None] - mu) / sd[..., None]) ** 2 / 5)).sum(1) - .5 * ((grid - prior[0]) / prior[1]) ** 2
            p = np.exp(ll - ll.max(1, keepdims=True)).cumsum(1)
            got[:, k] = grid[(p < rng.random((len(part), 1)) * p[:, -1:]).sum(1)]
        out |= dict(zip(order[at:at + 200], got))
    return out, pick
