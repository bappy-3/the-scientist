# Next steps

Status on 22 December 2026. Nothing here has been started.

## Where things stand

The Scientist goes from a topic to a finished paper on its own, on a CPU, with a 7B model. It has not yet
made a discovery.

| Full run on "epidemic spreading" | Time | Outcome |
|---|---|---|
| Before the relevance check | 15 min | True result, but textbook knowledge. It did not address the open problem it chose. |
| With the relevance check | 67 min | Looked at 9 problems, ran no experiment, claimed nothing. Most refusals were right. |

**The main unsolved problem:** it now knows when not to answer, but it cannot reliably plan an experiment
that answers a real open problem.

## Do these first, in this order

### 1. Fix the paper when nothing could be answered

- The title and summary describe only the last problem tried. They should say how many were examined and
  why none could be answered.
- Remove the advice "someone needs to vary X, measure Y". It is a fixed template and produced nonsense:
  "vary infected node, measure immunization strategy".

Where: `write()` in `scientist/research/paper.py`.
Done when: a test with every problem out of reach gives a paper about the whole search, without that advice.

### 2. Stop losing plans to small slips

In the last run, the model lost drafts to these:

| Slip | Fix |
|---|---|
| `[2]` instead of `2` for a fixed value | Accept it |
| A range partly outside the limits, such as 0.1 to 0.9 where 0.5 is the most | Trim it to the limits and record that it was trimmed |
| `contacts_per_person` instead of `contacts` | Accept a clear match with the input's description |
| Copying the word "input" from the instructions, three times | Offer real choices for the chosen simulator, not a template |

Ask in two short steps: first which simulator, then which of *its* inputs and outputs.

Where: `CHOOSE`, `menu()` and `configure()` in `scientist/research/experimenter.py`.
Done when: each slip has a test, and a rerun loses no draft to them.

### 3. Screen all problems before planning

One short question per batch of problems: does it need real data, patients, a laboratory, a named theory, or
a process no simulator has? Drop those first. This should shorten runs a lot, because most time goes into
planning experiments for problems that are then refused.

Where: next to `judged()` in `scientist/research/decide.py`, used in `run()` in `autopilot.py`.
Done when: the screening is scored on labelled problems, and a full run is timed against 67 minutes.

### 4. Add three simulators

| Simulator | Open problems it would bring closer |
|---|---|
| Behaviour that reacts to an outbreak | Feedback between human behaviour and disease |
| Group interactions, not only pairs | Higher-order spreading |
| Conditions that change over time | Time-varying outbreaks |

Each needs entries in `CATALOGUE` and `WORDS`, and at least two results known from theory that it must
reproduce. See "Add a simulator" in [DOCUMENTATION.md](DOCUMENTATION.md).

## After that

5. **Make the relevance check less strict.** It accepted only 3 of 6 good plans, in at least two cases because
   it called the measured output "missing". Write **new** test cases first: the current ones have been seen,
   so they can no longer give a fair score.
6. **Add theories to compare with.** Many open problems ask whether a theory predicts a behaviour. That needs
   the theory and the simulation side by side.
7. **Check whether the answer is already known** before writing the paper, by searching for the finding itself.
8. **Measure the stated open problems.** Only the concept pairs have been tested on past papers.
9. **Use real published datasets**, not only simulations.
10. **One-command model setup** for new users.
11. **Compare with a cloud model.** Postponed on purpose: the focus is on-device for now.

## Before starting again

- The test model was kept in a temporary folder that the system may clear. If it is gone, follow "Set up a
  local model" in [DOCUMENTATION.md](DOCUMENTATION.md).
- Run the tests before changing anything: `python -m unittest discover -s tests`. All passed when last run.
- The project is not in git yet. Running `git init` and making a first commit would protect the work.
