# The Scientist: documentation

How to use The Scientist, how it works inside, and how to extend it. For the short introduction and all
measured results, see the [README](README.md). For planned work, see [NEXT_STEPS.md](NEXT_STEPS.md).

- [What it does](#what-it-does)
- [Install](#install)
- [Set up a local model](#set-up-a-local-model)
- [Find a law: `discover`](#find-a-law-discover)
- [Research a topic: `research`](#research-a-topic-research)
- [Work on an objective: `run`](#work-on-an-objective-run)
- [All commands](#all-commands)
- [Settings](#settings)
- [Files it creates](#files-it-creates)
- [How it works inside](#how-it-works-inside)
- [Extend it](#extend-it)
- [Problems and fixes](#problems-and-fixes)
- [What it cannot do](#what-it-cannot-do)

## What it does

| Mode | You give | You get | Needs a language model |
|---|---|---|---|
| `discover` | an experiment or a table of data | the law behind it, or "unknown" | No |
| `research` | a topic | a paper on a question it chose | Yes, for more than a proposal |
| `run` | an objective | tasks, sources, experiments, a report | Yes |

One rule holds in `discover` and `research`: **the language model may suggest, but it never judges a result.**
Verdicts come from fresh measurements that were predicted before they were made.

## Install

You need Python 3.9 or newer. There are two dependencies, `numpy` and `pypdf`.

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e .
source .venv/bin/activate
scientist --version
```

It has been tested on an Intel Mac with 4 cores and 16 GB of RAM. Linux is supported in the code but has not
been tested. On Windows there is no sandbox, so `--autonomous` will not start.

## Set up a local model

Skip this if you only use `discover`. Use a model of about 7B or larger. A 7B model compressed to 4 bits is a
4 to 5 GB download and used about 8 GB of RAM in our tests.

**With Ollama:**

```bash
ollama pull qwen2.5:7b
scientist config set --user model qwen2.5:7b
```

**With llama.cpp**, the setup used for the results in this project. Install it in a separate environment;
the installation may need a C++ compiler:

```bash
python3 -m venv ~/llm && ~/llm/bin/pip install "llama-cpp-python[server]"
curl -L -o ~/llm/model.gguf https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf
~/llm/bin/python -m llama_cpp.server --model ~/llm/model.gguf --host 127.0.0.1 --port 8765 --n_ctx 8192
```

Leave it running and, in another terminal:

```bash
scientist config set --user provider openai
scientist config set --user base_url http://127.0.0.1:8765/v1
scientist config set --user model local
scientist config set --user max_tokens 1500
scientist config set --user model_timeout 1500
```

`openai` here names the message format, not the company. With this address, nothing goes to OpenAI. Stop the
server with Ctrl-C to free the memory.

A Claude API adapter exists too (`provider anthropic`), but it has not been tested against the live service.

## Find a law: `discover`

Work inside a folder for your research; it becomes the project.

**A simulation or instrument driver.** Describe the inputs, their ranges and the output:

```python
# reaction.py
VARIABLES = {"temperature": (250, 500), "concentration": (0.1, 2)}
OUTPUT = "rate"

def experiment(temperature, concentration):
    ...
    return rate
```

```bash
scientist discover reaction.py
```

**A real bench.** Leave out `experiment`. It tells you what to set, and you type what you measured, or `fail`:

```bash
scientist discover bench.py --bench
```

**Existing data.** At least 30 complete rows of numbers:

```bash
scientist discover data.csv --output yield
```

| Verdict | Meaning |
|---|---|
| `law` | It predicted 12 fresh measurements and beat its rivals |
| `underdetermined` | It passed, but other formulas fit as well |
| `no_effect` | Within the noise, the output does not depend on these inputs |
| `unknown` | No formula survived, so none is claimed |

A law holds inside the tested range. It does not prove the mechanism. Use `scientist reproduce E1` to repeat
a discovery with fresh measurements, and `scientist verify E1` to check its record.

## Research a topic: `research`

```bash
scientist research "epidemic spreading"                 # asks before running each experiment
scientist research "epidemic spreading" --autonomous    # decides everything itself, sandboxed
```

Use the phrase researchers use. At least 60 papers with abstracts must match.

| Step | Who does it | Uses the internet |
|---|---|---|
| 1. Read about 600 abstracts | program | yes, OpenAlex |
| 2. Map concepts, find open problems and missing links | program | no |
| 3. Judge how meaningful each gap is | language model | no |
| 4. Choose one by score | program | paper counts only |
| 5. Plan an experiment with a tested simulator | language model | no |
| 6. Check that the plan covers the whole problem | language model, then a fixed rule | no |
| 7. Check the simulator against theory, then measure | program | no |
| 8. Search for a formula and repeat it if found | program | no |
| 9. Commit to directions and best settings, then test them | program | no |
| 10. Write the paper from the records | program | no |

"No internet" assumes a local model.

**Time.** On a 4-core CPU with a 7B model, full runs took 15 and 67 minutes. Nearly all of it is the model
thinking. A stopped run continues when you give the same command; finished stages are not repeated.

**Reading the paper.** Results are in `research/<topic>/paper.md`. Check these first:

1. Does the **title** question match the quoted **gap**? The title is worded from what was really varied.
2. Under **Decisions**, what happened to each problem?

| Outcome | Meaning |
|---|---|
| answered | It answered a narrower question of its own. This does not close the gap. |
| out of reach | No simulator covers the problem. It does not use up a try. |
| rejected | No plan passed the checks |
| unreliable | It ran an experiment, but nothing held on fresh measurements |
| no means | No model is configured, so this is a proposal only |

3. Is the result new? The system does not check that. Ask a specialist or search the literature.

It stops at the first answer, after `--max-gaps` real tries (3 unless changed), or after 10 problems.

## Work on an objective: `run`

```bash
scientist run "Compare two ways of training a small network" --plan-only   # see the plan first
scientist resume                                                           # do the work
```

The model plans tasks and works through them with literature search, documents and experiments. Run
`scientist` alone for an interactive session, and type `/help` there. `scientist report` writes
`manuscript/report.md`.

## All commands

| Command | Purpose |
|---|---|
| `scientist` | Open a session |
| `init`, `status` | Create a project, show progress |
| `doctor` | Check the sandbox, model and network settings. `--model` also sends the model a test message |
| `simulators` | List the tested simulators, their inputs and outputs |
| `discover FILE` | Find a law. Options: `--bench`, `--output`, `--budget`, `--seed`, `--formula`, `--consult`, `--resume E3` |
| `verify E1`, `verify TOPIC` | Check that a discovery or research record is intact |
| `research TOPIC` | Research a topic. Options: `--autonomous`, `--budget`, `--max-gaps` |
| `run OBJECTIVE` | Plan and work. Option: `--plan-only` |
| `pause`, `resume` | Stop after the current step, continue |
| `search QUERY` | Search the literature. Option: `--all-providers` |
| `add FILE` | Read a PDF, DOCX, HTML or text file in the project |
| `report` | Write the report and references |
| `reproduce E1` | Repeat an experiment and compare |
| `retry T3` | Queue a failed task again |
| `find QUERY` | Search text already read. Option: `--in FOLDER` for other projects |
| `benchmark` | Test the discovery kernel. Options: `--suite`, `--seeds`, `--compare-random` |
| `config` | Show settings, or `config set KEY VALUE` |

`--yes-run-code` approves experiment code and file overwrites without asking.

## Settings

`scientist config set KEY VALUE` changes this project. Add `--user` for all projects. Project settings win.

| Key | Default | Meaning |
|---|---|---|
| `provider` | `ollama` | `ollama`, `openai` (any compatible server) or `anthropic` |
| `model` | empty | Model name |
| `base_url` | empty | Server address |
| `api_key_env` | empty | Name of the environment variable that holds the key; `--user` only |
| `context_chars` | 24000 | Most text sent per model call, for `run` |
| `max_tokens` | 4096 | Longest model reply |
| `model_timeout` | 600 | Seconds to wait for a reply |
| `max_steps` | 30 | Model calls per task |
| `max_attempts` | 2 | Attempts per task |
| `code_timeout` | 600 | Seconds per experiment |
| `code_memory_mb` | 4096 | Memory per experiment, enforced on Linux only |
| `write_simulations` | false | Let the model write a simulation when no tested one fits |
| `offline` | false | No literature search or downloads |

## Files it creates

```text
.scientist/                 settings, notes and the database
experiments/E001-.../       one folder per experiment
  experiment.py             the code that ran
  ledger.jsonl              every measurement, theory and prediction, in order
  report.md                 the verdict in words
  law.py                    the law as a Python function, if one was found
research/<topic>/
  paper.md, references.bib  the write-up
  ledger.jsonl              every stage and decision
manuscript/                 written by `scientist report`
```

Each ledger entry contains the hash of the one before it, so later edits show up. This proves something only
if you published or committed the final hash at the time.

## How it works inside

```text
scientist/
  cli.py          commands
  config.py       settings
  project.py      project folder, lock
  store.py        SQLite: tasks, sources, text, claims, experiments
  models.py       model adapters, one method: complete(system, messages)
  engine.py       planner and task loop for `run`
  tools.py        actions the model may ask for, and the evidence rules
  literature.py   literature search
  documents.py    reading PDF, DOCX, HTML
  sandbox.py      running experiments without network or access to your files
  report.py       report and references
  discovery/
    kernel.py     the loop: explore, commit, test, conclude
    search.py     proposes and scores formulas
    expr.py       formulas
    surrogate.py  Gaussian process: the rival with no formula
    worlds.py     where measurements come from: simulation, bench, table
    ledger.py     hash-chained record
    run.py        files, approval, reports, replication
    benchmark.py  known laws and noise for testing
  research/
    autopilot.py  the whole research loop
    reading.py    bulk reading, concepts, stated open problems
    gaps.py       missing links, ranking
    decide.py     scores and next steps
    blocks.py     the ten simulators and their known results
    experimenter.py  planning, relevance check, trial runs
    effects.py    answers that need no formula
    paper.py      the write-up
    backtest.py   tests gap finding on past papers
```

**How a formula is tested.** The kernel takes spread-out measurements, repeats some to learn the noise, and
builds formulas, charging a price for each extra symbol. It measures where the best ones disagree. It then
records the leader's predictions for 12 new points and measures them. The law fails if it misses, does not
beat "no effect", does worse than the formula-free model, or leaves more scatter than repeats show.

**How a gap is chosen.** Each gets five scores from 0 to 1: promise, openness, answerable here, stated need
and meaning. They are multiplied, and the highest wins. The paper reports how often the winner stays first
when the weights are changed at random.

**How an answer without a formula is tested.** It commits to "raises" or "lowers" for each input, then compares
low with high in 12 fresh settings. A direction holds if at least 8 comparisons show a change and at most one goes
the other way. It also predicts 24 new settings and measures the settings it believes are best.

## Extend it

### Add a simulator

In `scientist/research/blocks.py`:

1. Write a function with number inputs that all have defaults. It must return a dictionary of plain numbers,
   use only `math` and `numpy`, and need nothing else from the file, because its source is copied into each
   experiment. Its docstring says what is simulated and is shown to the model and in the paper.
2. Add it to `BLOCKS`, and describe it in `CATALOGUE`: what it covers, input ranges, outputs, and `known`
   results as (settings, output, expected value, tolerance, source of the expectation).
3. Add plain words for every new input and output to `WORDS`. A name has one meaning across all simulators.
4. If an input only makes sense in whole steps, add it to `WHOLE`.

Give it at least two known results that a broken version would miss. Keep each call under 4 seconds, or it will
be rejected. If chance is involved, average several runs. Then run:

```bash
python -m unittest tests.test_research.Simulators
```

### Add a model provider

Subclass `Model` in `scientist/models.py`, write `complete(system, messages)`, and add it to `PROVIDERS`.

### Run the tests

```bash
python -m unittest discover -s tests          # about 4 minutes on a 4-core CPU
python benchmarks/fit.py PROJECT_FOLDER       # relevance check, with that project's model
scientist benchmark --seeds 3                 # discovery kernel
```

## Problems and fixes

| What you see | What to do |
|---|---|
| `No model configured` | Set up a model, above. `discover` works without one. |
| `Cannot use the model at ...` | The server is not running, or `base_url` is wrong. |
| The model times out | Raise `model_timeout`. A CPU can take minutes per reply. |
| `Only N papers ... match` | Use a broader or more usual phrase. |
| `Autonomous mode needs a sandbox` | Run without `--autonomous` and approve each experiment. On Linux, install `bwrap`. |
| The literature service refuses requests | OpenAlex allows about 100 a day without a key. Wait, or set `OPENALEX_API_KEY`. |
| The paper says every problem was out of reach | This is common. Most open problems need data or theories it does not have. |
| `NOT INTACT` from `verify` | The record was changed after it was written. Do not rely on it. |

## What it cannot do

- **It has not made a discovery.** Its best full run confirmed textbook knowledge.
- With a 7B model it rarely plans an experiment that fits a real open problem.
- Its simulators cover ten processes. Results describe the simulation, not nature.
- It does not check whether a result is already known.
- It reads titles and abstracts in `research`, not full papers.
- Its gap ranking is modest: 4% of its top picks were later taken up, against 1% at random.

More limits, with the numbers behind them, are in the [README](README.md#limits).
