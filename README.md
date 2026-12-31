# Pareto Capability Index

How capable is each AI model, and what does it cost to use? This index puts every model on one capability scale and one cost-per-task scale, using published benchmark results.

**[See the index](https://broyojo.com/pareto)** · [Explore the data](https://broyojo.com/pareto/explore.html)

## The results

| File in `results/` | What it holds |
|---|---|
| `models.csv` | Every model at its best thinking level: capability overall and by field, and dollars per task |
| `frontier.csv` | Every model and thinking level with a cost, and the chance that it is on the Pareto frontier |
| `benchmarks.csv` | Every benchmark: its field, difficulty and number of models |

In `frontier.csv`, a model counts as near the frontier if it costs at most 1.5 times the cheapest way to get the same capability; the page draws a large dot when that chance is at least half. Models with fewer than three independent kinds of benchmark can't be on the frontier. In `models.csv`, those with fewer than 20 benchmarks come last.

Columns ending in `_low` and `_high` are 80% ranges. 100 is the average well-tested model. Costs are in US dollars.

## The data

What was collected is in `data/collected/`. Each row names its source.

| File | What it holds |
|---|---|
| `results.csv` | One row per model, thinking level and benchmark: score, dollars per task, and where in the source it is |
| `humans.csv` | Scores of people on the same benchmarks, with who they were |
| `human_time.csv` | How long people took and what they were paid |
| `tokens.csv`, `national.csv` | Token counts per task, and results from national leaderboards |
| `fields.csv` | The field each benchmark belongs to |
| `links.csv` | The page of each benchmark that came from a large collection |
| `sources.csv` | Every source with its link and licence |

The large public collections (Epoch AI, Every Eval Ever, MathArena, Arena and others) are not copied here. The scripts below download them from where they are published.

## How it works

Every score is modelled as a curve that depends on the model's capability and the benchmark's difficulty. A separate fit does the same for cost. All models and benchmarks are fitted together, with no hand-picked weights, and the uncertainty is carried through to the page. The method builds on [Ho et al. (2025)](https://arxiv.org/abs/2512.00193), the paper behind Epoch AI's ECI. The [method section](https://broyojo.com/pareto#method) has the details.

## Run it yourself

    uv run python -m pareto.fetch        # Epoch AI export
    uv run python -m pareto.fetch_more   # MathArena, Terminal-Bench, Arena, release dates
    uv run python -m pareto.collect DIR  # DIR: a checkout of evaleval/EEE_datastore
    uv run python -m pareto.collected    # check that every number has a source
    uv run python -m pareto.validate     # how well hidden scores are predicted
    uv run python -m pareto.frontier     # the full fit
    uv run python -m pareto.page         # build the page

The full fit needs a GPU with about 24 GB of memory.

## Corrections

If a score is wrong or missing, please open an issue with a link to the source.

## Licence

The code is under the [MIT licence](LICENSE). The data set and the index are under [CC BY 4.0](LICENSE-DATA), which asks you to credit the Pareto Capability Index. That covers this project's own work: the selection, matching, labels, notes and fitted values. The published results in it, the files in `data/extra-*` and the math font in `site/` (GUST Font License) keep their owners' terms.

## Credit

Results belong to the people who measured them; please cite them as well when you use their numbers. This is a free research project; each source's own terms, listed in `sources.csv`, still apply to its numbers, and some do not allow commercial use. Benchmark data from Epoch AI is used under CC BY 4.0. Claude helped collect the data and write the code.
