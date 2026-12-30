"""Score the relevance check: python benchmarks/fit.py PROJECT_FOLDER [dev|heldout]
Uses the model configured in that project."""
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fit_cases import CASES  # noqa: E402
from scientist.models import create  # noqa: E402
from scientist.project import Project  # noqa: E402
from scientist.research import experimenter  # noqa: E402

model, split = create(Project(Path(sys.argv[1])).config()), (sys.argv[2:] or ["heldout"])[0]
right, total, began = {True: 0, False: 0}, {True: 0, False: 0}, time.time()
for part, real, gap, simulator, vary, output, fits in CASES:
    if part != split:
        continue
    objection = experimenter.relevant(model, gap, {"simulator": simulator, "vary": dict.fromkeys(vary), "output": output})
    total[fits] += 1
    right[fits] += (not objection) == fits
    print("ok " if (not objection) == fits else "BAD", "fits    " if fits else "does not", vary, objection, flush=True)
print("{}: accepts {}/{} plans that fit, refuses {}/{} that do not, {:.0f} s".format(
    split, right[True], total[True], right[False], total[False], time.time() - began))
