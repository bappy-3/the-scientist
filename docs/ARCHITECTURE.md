# Architecture

## Layers

```mermaid
flowchart TD
    CLI[cli.py: commands and session]
    CLI --> RES[research/: topic to paper]
    CLI --> RUN[engine.py: model-planned tasks]
    CLI --> DIS[discovery/: find a law]
    RES --> DIS
    RES --> MOD
    RUN --> TOOLS[tools.py: actions and evidence rules]
    RUN --> MOD[models.py: one method, complete]
    TOOLS --> DIS
    TOOLS --> LIT[literature.py, documents.py]
    RES --> LIT
    DIS --> BOX[sandbox.py]
    TOOLS --> BOX
    CLI --> PRJ[project.py, store.py, config.py]
    RUN --> PRJ
    RES --> PRJ
    DIS --> PRJ
```

| Layer | Folder or file | Job | Uses a model |
|---|---|---|---|
| Interface | `cli.py` | Commands, approvals | no |
| Research | `research/` | Read a field, choose a gap, experiment, write | to judge gaps and plan |
| Tasks | `engine.py`, `tools.py` | Work through an objective | yes |
| Discovery | `discovery/` | Test theories against measurements | no (`--consult` only suggests) |
| Services | `literature.py`, `documents.py`, `models.py`, `sandbox.py` | Outside world | - |
| State | `project.py`, `store.py`, `config.py`, `report.py` | Memory, records, settings | no |

## Trust boundaries

| Input | Treated as | Guard |
|---|---|---|
| Model reply | A suggestion | Parsed and validated; refused with a reason; never decides a verdict |
| Experiment code | Untrusted | Approval, sandbox, time limit |
| Papers and web text | Data | Citations must come from a search or file; quotes must match the text |
| Project config file | Possibly from someone else | It cannot redirect your API key |

## Data flow in research mode

1. `reading.py` fetches abstracts; `gaps.py` finds candidate gaps.
2. `decide.py` scores them; the model adds two opinions per gap.
3. `experimenter.py` asks the model to choose a simulator from `blocks.py`, checks the plan and its relevance.
4. `discovery/kernel.py` measures, commits predictions, tests them.
5. `effects.py` commits to directions and best settings, then tests them.
6. `paper.py` writes from the ledger. No model text becomes a result.

Every stage is recorded in a hash-chained ledger, so a stopped run resumes without repeating finished stages.

## Extension points

| To add | Change | Guide |
|---|---|---|
| A simulator | `research/blocks.py` | [Add a simulator](../DOCUMENTATION.md#add-a-simulator) |
| A model provider | `models.py` | [Add a model provider](../DOCUMENTATION.md#add-a-model-provider) |
| A source of measurements | a `World` in `discovery/worlds.py` | - |
| A literature service | `literature.py` | - |

## Known rough edges

- `tools.py` and `discovery/run.py` import each other inside functions.
- `research/` reuses `extract_json` from `engine.py` and private helpers from `literature.py`.
- Only `discovery/kernel.py`, `search.py`, `expr.py`, `surrogate.py` and `ledger.py` are free of project
  state; keep them that way.

The module-by-module list is in [DOCUMENTATION.md](../DOCUMENTATION.md#how-it-works-inside).
