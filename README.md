# The Scientist

[![tests](https://github.com/bappy-3/the-scientist/actions/workflows/tests.yml/badge.svg)](https://github.com/bappy-3/the-scientist/actions/workflows/tests.yml)

An autonomous scientist for ordinary computers. Give it something it can
measure, and it works out the law behind it: it forms rival theories, chooses
experiments, commits its predictions before looking, tries to refute its own
best idea, and says "unknown" when that is the truth.

[Documentation](DOCUMENTATION.md) | [Architecture](docs/ARCHITECTURE.md) | [Next steps](NEXT_STEPS.md) | [Contribute](CONTRIBUTING.md) | [License: noncommercial](COMMERCIAL.md)

The core needs **no language model, no GPU and no internet**. It runs on a CPU.

```console
$ scientist discover examples/pendulum.py
[ 16/80] leading: period = sqrt(39.491*length/gravity)
Committed 12 predictions for: period = sqrt(39.491*length/gravity)
   SURVIVED
LAW FOUND.   period = sqrt(39.491*length/gravity)
No role in the law: mass
```

That file only simulates Newton's second law; the period formula is not in it.
The textbook constant is 4&pi;&sup2; = 39.478, for tiny swings. This pendulum swings 0.05
radians, for which theory gives 39.4907. It found that in 32 measurements and
23 seconds on a 4-core Intel Mac.

## Why it is built this way

Most "AI scientist" systems put a language model in charge: it proposes, judges
and writes up. That needs a large model, and nothing stops a fluent wrong
answer. Here the roles are reversed:

| | Usual design | The Scientist |
|---|---|---|
| Who judges a theory | a language model | statistics on fresh measurements |
| Hardware | GPU or paid API | any CPU |
| Predictions | often written after the result | committed to a hash-chained record first |
| When nothing is found | tends to write something | says "no effect" or "unknown" |
| Language model | required | optional; it may suggest formulas, never judge them |

## How it works

1. **Explore.** Takes a few spread-out measurements, some repeated to learn the noise.
2. **Theorise.** Scores tens of thousands of candidate terms, combines them into
   formulas, refines constants, and charges every extra symbol a price.
3. **Choose.** Measures next where the surviving theories disagree most.
4. **Commit.** Freezes the leading law and records its predictions, and its
   rivals' predictions, for 12 new points.
5. **Attack.** Measures those points. The law must predict them, beat its rivals
   and "no effect", not lose to a formula-free model, and leave no more scatter
   than repeated measurements show. Otherwise it is refuted and the loop goes on.
6. **Conclude.** `law`, `underdetermined`, `no effect` or `unknown`.

## Measured results

24 held-out problems, written before the kernel first saw them and not used for
tuning, three seeds each, 2% noise, at most 80 measurements, on a 4-core Intel Mac:

| | Result |
|---|---|
| Known laws found (within 5% error) | 45 of 48 |
| Of those, also within 10% beyond the range it saw | 45 of 45 |
| Stayed silent when there was no law (noise, chaos, thresholds) | 24 of 24 |
| False claims | 0 of 72 runs |
| Typical cost of a law | 32 measurements |
| Typical time | 14 seconds (worst 72) with four running at once |

What these numbers do not show:

- We wrote the benchmark ourselves. 0 of 72 still allows a true false-claim rate
  of up to about 4%, or 12% if you count only the 24 runs with nothing to find.
- Accurate is not the same as textbook. For van der Waals, the Lorentz factor and
  one Hill run (7 of the 45) it found a close approximation, not the known formula.
- It never found the charging capacitor, `V*(1 - exp(-t/(R*C)))`, and said "unknown".
- Choosing experiments by disagreement was **not** clearly better than choosing at
  random: 15 against 14 of 16 laws in one seed, with the same median cost.
- After the first run, a formula-printing bug was fixed and an unused import was
  removed. The search and the statistics did not change.

Raw results are in [benchmarks/](benchmarks/). Rerun with `scientist benchmark --seeds 3`.

## Install

Python 3.9 or newer.

```bash
git clone https://github.com/bappy-3/the-scientist.git
cd the-scientist
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e .
source .venv/bin/activate
```

## Discover a law

```python
# reaction.py
VARIABLES = {"temperature": (250, 500), "concentration": (0.1, 2)}   # ranges to explore
OUTPUT = "rate"

def experiment(temperature, concentration):
    ...            # any Python: a simulation, an instrument driver, a solver
    return rate
```

Run these inside a folder for your research; the folder becomes the project.

```bash
scientist discover reaction.py                          # it runs the experiments
scientist discover examples/bench_spring.py --bench     # it tells YOU what to measure next
scientist discover data.csv --output yield              # existing data
scientist discover reaction.py --formula "A*concentration*exp(-E/temperature)"   # enter your own theory
scientist discover                                      # continue after a stop or shutdown
scientist verify E1                                     # is the record intact?
scientist reproduce E1                                  # repeat it all with fresh measurements
```

Each discovery leaves a folder with `report.md`, `law.py` (the law as a Python
function) and `ledger.jsonl` (every measurement, theory and prediction in order).

## Research a topic on its own

```bash
scientist research "epidemic spreading"                 # asks before running code
scientist research "epidemic spreading" --autonomous    # makes every decision itself, sandboxed
```

You give a topic, not a question. It then:

1. **Reads** about 600 abstracts and maps the field: concepts, abbreviations, what is studied with what.
2. **Finds gaps**: open problems researchers state in their own words, and concepts nobody has joined.
3. **Decides** which to pursue. Each gap gets a score for promise, openness, whether this computer
   can answer it, stated need and meaning. The paper shows the whole table, the reason, and how
   often the choice survives when the weights are changed at random.
4. **Experiments**: picks one of eleven built-in simulators and decides what to vary and measure, or
   leaves the problem if none fits. The experiment must pass every gate below before the discovery
   kernel gets it.
5. **Reacts**: repeats any formula it finds with fresh measurements and drops it if the repeat
   disagrees. With or without a formula, it then commits to which inputs raise or lower the output
   and which settings are best, and tests that on new measurements. If nothing holds, it takes the
   next question.
6. **Writes** `research/<topic>/paper.md` with the gap, decisions, method, code, result, solution
   (the best settings, measured, not only predicted), limits and references. The text is filled
   from records, so citations and numbers cannot be invented.

Steps 1, 2, 3 and 6 work without a language model, but judging meaning and planning the experiment
need one. Without a model the outcome is a proposal. A 7B model on a CPU is enough to run it, slowly.

The simulators cover epidemics on networks and between towns, random walks, invasion fronts,
synchronisation, percolation, behaviour that reacts to an outbreak, spreading through groups, predators and prey, queues, and learning from data. Before each use,
the chosen one must reproduce known theory on your computer (final epidemic size, Fisher wave speed,
the Kuramoto transition and so on). The model writes no physics, and the question in the paper is
worded from what was really varied. A relevance check breaks the open problem into parts and refuses
an experiment that leaves any of them out. Most published open problems need real data, patients or
a theory the simulators lack, so expect many to be passed over.

On 14 held-out cases, labelled by hand before the model saw them, with a 7B model the check refused 7 of
8 plans that miss the problem and accepted 3 of 6 that fit. An earlier version that asked for a single
yes or no refused 3 of 8 and accepted 6 of 6. The set is small, and most of its fitting cases were
written for the test. Rerun it with `python benchmarks/fit.py PROJECT_FOLDER`.

With `scientist config set write_simulations true`, a strong model may write its own simulation when
none fits. It is off by default because no draft by a 7B model has been usable. Gates for those:

- it simulates step by step instead of returning a formula, and imports only safe modules
- its inputs clearly outweigh chance
- it reproduces at least two results already known from theory (controls)
- a second, sceptical reading finds no fatal flaw

These exist because an early version, without them, chose a real open problem, ran and replicated a
buggy simulation, and wrote a paper claiming that epidemic size does not depend on infection rate.
That simulation is now a [regression test](tests/data/broken_epidemic.py.txt).

**How good are its gaps?** Shown only papers up to 2016 in six held-out fields, it ranked concept
pairs nobody had joined. Of its top 50 per field, 4.0% were taken up by 2020, against 1.0% of random
pairs and 2.7% for picking the most popular concepts. That is better than chance, and modest. Open
problems stated by researchers were added afterwards and have not been measured this way.

**What a live run gives today.** Two full runs on "epidemic spreading", with a 7B model on a 4-core CPU:

- Before the relevance check, it took 15 minutes and confirmed that faster infection raises the peak and
  faster recovery lowers it. That is correct, but textbook knowledge, and not what the open problem asked.
- With the check, it took 67 minutes, examined nine problems, ran no experiment and claimed nothing.

Planning experiments that settle real open problems is the main unsolved part.

A result describes the simulation, not nature, and is recorded as `preliminary` until a person has
checked the mechanism.

## Choose a model

Discovery needs none. Research mode, open-ended objectives and `--consult` do.

Settings are per project; add `--user` to set them for all projects.

```bash
# Ollama (default provider)
ollama pull qwen2.5:7b
scientist config set --user model qwen2.5:7b

# llama.cpp server, LM Studio, vLLM, or another OpenAI-compatible server
scientist config set --user provider openai
scientist config set --user base_url http://localhost:8080/v1

# Claude API (optional; reads ANTHROPIC_API_KEY)
scientist config set --user provider anthropic
scientist config set --user model claude-opus-5-6
```

For a hosted OpenAI-compatible API, also set `--user api_key_env NAME_OF_VARIABLE`.

Very small models (around 1-2B) often fail to follow the action format or plan
poorly. Prefer 7B or larger.

## Manage a whole project (needs a model)

```bash
mkdir PINN-Research && cd PINN-Research
scientist                      # creates the project and opens a session
```

```text
> Investigate whether a modified training strategy can improve the data efficiency of PINNs.
> ?What limitations did the papers report?
> /status
> /report
```

| Command | Purpose |
|---|---|
| `scientist init` / `status` | Create a project / show progress |
| `scientist run "objective"` | Plan and work (`--plan-only` to review first) |
| `scientist pause` / `resume` | Stop after the current step / continue |
| `scientist search "query"` | Literature search, no model needed |
| `scientist add file.pdf` | Read a document in the project (PDF, DOCX, HTML, text) |
| `scientist benchmark` | Rerun the measurements above on your machine |
| `scientist report` | Write `manuscript/report.md` and `references.bib` |
| `scientist reproduce E1` | Rerun an experiment and compare output |
| `scientist retry T3` | Queue a failed task again |
| `scientist find "query" --in ~/Research` | Search other projects without merging them |

## What the program enforces

These rules are code, not instructions to the model:

- A source must come from a search or a file before it can be cited.
- A quote is rejected unless it appears in that source's text.
- A claim citing experiment numbers that are not in the output is downgraded.
- Only `scientist reproduce` can mark a claim `reproduced`.
- Reports are built from records. Citations of unknown sources in model summaries are flagged.

- A discovered law is tested only on points it predicted beforehand; the record is
  rejected if any test point was not.

A verified quote shows the words are in the source. It does not show they
support the claim; that judgement is yours. Task summaries are model text and
are labelled as unchecked.

## Safety and privacy

- `ledger.jsonl` detects later edits only if its final hash was published or
  committed at the time; someone could otherwise rebuild the whole chain.
- Experiment code and file overwrites need your approval. `--yes-run-code` skips this.
- On macOS (`sandbox-exec`) and Linux (`bwrap`), experiments have no network,
  write only to their own folder, and cannot read your home folder outside the
  project and the Python installation. Elsewhere there is **no sandbox**, and the
  approval prompt says so.
- Experiment code does not receive your environment variables.
- The memory limit applies on Linux only.
- `--autonomous` lets it run code nobody has read, so it refuses to start without a sandbox.
- OpenAlex allows about 100 requests a day without a key; a research run uses about 12, and all are cached.
  Set `OPENALEX_API_KEY` for more.
- Search queries go to the literature services, and PDFs are downloaded from
  publishers. `scientist config set offline true` stops both.
- With a remote model, your project notes and paper text are sent to it.
- A project's config file cannot make your API key go to a different server.

## Project folder

```text
.scientist/
  identity.md     what the project is (edit freely)
  memory.md       notes and recorded failures (edit freely)
  decisions.md    decisions with reasons
  scientist.db    tasks, sources, text, claims, experiments, event log
  state.json, task_queue.json    readable copies of current state
literature/  datasets/  experiments/  results/  manuscript/
```

## Limits

- It finds relations between numbers: 1 to 8 variables, one output. It does not
  invent new variables. Research mode chooses its own questions, but only ones a small simulation can answer.
- A `law` predicts well **inside the tested range**. It is not proof of a mechanism.
- Its formulas cover sums of products, powers, waves, exponentials, logs and
  ratios. A law outside that family ends as `unknown`, or as a close approximation.
- Rejection levels are for each test, and assume roughly Gaussian noise of
  constant or proportional size.
- Data from a table is observational; the relation found may not be causal.

## Related work

The ingredients have precedents: choosing data where candidate equations disagree
([Medina & White, 2023](https://arxiv.org/abs/2305.10379)), automated falsification
with e-values ([POPPER, 2025](https://arxiv.org/abs/2502.09858)), and agent-based
systems ([survey](https://arxiv.org/abs/2510.23045)). What we have not found
elsewhere is the combination: model-free, CPU-only, predictions committed before
measurement, willing to abstain, and able to direct a person at a bench.

## Not built yet

Scheduled or background execution (a run lives as long as its terminal),
parallel tasks, multiple agents, per-experiment dependency environments, OCR,
data-leakage checks, LaTeX output, distributed execution.

## Contribute

See [CONTRIBUTING.md](CONTRIBUTING.md), [the architecture](docs/ARCHITECTURE.md) and
[the next steps](NEXT_STEPS.md).

```bash
pip install -e ".[dev]"
python -m unittest discover -s tests
```

## License

**Free for noncommercial use** under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). Commercial use
needs permission from the owner: see [COMMERCIAL.md](COMMERCIAL.md). The source is public, but because
commercial use is restricted this is "source-available", not "open source" in the OSI sense.
