# Contributing

Contributions are welcome: bug reports, simulators, tests, documentation and ideas.

**Read first:** the project is free for noncommercial use only, and contributing means accepting the
[Contributor License Agreement](CONTRIBUTOR_LICENSE.md). It lets the owner use your contribution commercially,
without payment. If you do not agree, please do not send code.

## Set up

Python 3.9 or newer.

```bash
git clone https://github.com/bappy-3/the-scientist.git
cd the-scientist
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"
source .venv/bin/activate
python -m unittest discover -s tests     # a few minutes; needs no model and no internet
python -m pyflakes scientist tests benchmarks
```

The full tests need a sandbox: macOS has one built in, Linux needs `bwrap`. Linux is not yet verified, so
reports and fixes for it are useful.

## What to work on

- [NEXT_STEPS.md](NEXT_STEPS.md) lists the open problems in order, each with the file to change and how to
  tell it is done.
- [Add a simulator](DOCUMENTATION.md#add-a-simulator) is the easiest self-contained contribution.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the parts fit.

For a large change, open an issue first.

## Rules the code keeps

A change that breaks one of these will not be merged.

1. The language model may suggest; it never judges a result.
2. Predictions are recorded before the measurements that test them.
3. "Unknown" is a valid answer. Never make the system claim more than it showed.
4. Discovery works with no model, no GPU and no internet.
5. Python 3.9 compatible. The only dependencies are `numpy` and `pypdf`; discuss any new one first.
6. Model-written code runs only in the sandbox, or after a person approves it.

## Pull requests

- One subject per pull request.
- Add a test that fails without your change.
- Measured claims need the command that reproduces them. Do not tune on a held-out set; write new cases.
- Do not commit models, project folders (`.scientist/`), keys or personal data.
- Using AI tools is fine. You are responsible for what you submit.
