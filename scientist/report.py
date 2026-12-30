"""Reports are assembled from the records, not written from a model's memory."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

from .project import Project, today
from .tools import LEVELS

MEANING = {
    "reproduced": "a rerun of the experiment on this machine gave identical output",
    "supported": "has a quote found in the source, or comes from a successful experiment; "
                 "whether the evidence really implies the claim still needs your judgement",
    "preliminary": "observed but not yet backed by checked evidence",
    "hypothesis": "proposed, not tested",
    "assumption": "taken as given",
    "disputed": "contradicted by other evidence",
}


def reference(src: Dict[str, Any]) -> str:
    authors = ", ".join(src["authors"][:6]) + (" et al." if len(src["authors"]) > 6 else "")
    parts = [authors, "({})".format(src["year"] or "n.d."), src["title"], src["venue"],
             "https://doi.org/" + src["doi"] if src["doi"] else src["url"]]
    return ". ".join(str(p).rstrip(".") for p in parts if p)


def bibtex(src: Dict[str, Any]) -> str:
    fields = {"title": src["title"], "author": " and ".join(src["authors"]), "year": src["year"],
              "journal": src["venue"], "doi": src["doi"], "url": src["url"]}
    body = ",\n".join("  {} = {{{}}}".format(k, str(v).replace("{", "").replace("}", ""))
                      for k, v in fields.items() if v)
    return "@misc{{S{},\n{}\n}}".format(src["id"], body)


def build(project: Project) -> Path:
    store = project.store
    claims = store.rows("SELECT * FROM claims ORDER BY id")
    tasks = store.tasks()
    sources = {s["id"]: s for s in store.sources()}
    out = ["# Research report: " + project.root.name, "", "Generated {} from project records.".format(today()),
           "", "## Objective", "", store.get_meta("objective") or "(not set)", "", "## Claims", ""]
    cited = set()
    for level in LEVELS:
        group = [c for c in claims if c["status"] == level]
        if not group:
            continue
        out += ["### " + level.capitalize(), "", "_{}_".format(MEANING[level]), ""]
        for c in group:
            refs = []
            if c["source_id"]:
                cited.add(c["source_id"])
                refs.append("[S{}{}]".format(c["source_id"], ", p.{}".format(c["page"]) if c["page"] else ""))
            if c["experiment_id"]:
                refs.append("[E{}]".format(c["experiment_id"]))
            if c["disputes"]:
                refs.append("disputes C{}".format(c["disputes"]))
            challengers = ["C{}".format(x["id"]) for x in claims if x["disputes"] == c["id"]]
            if challengers:
                refs.append("**challenged by {}**".format(", ".join(challengers)))
            out.append("- **C{}** {} {}".format(c["id"], c["text"], " ".join(refs)))
            if c["quote"]:
                out.append("  > " + " ".join(c["quote"].split()))
            if c["note"]:
                out.append("  - Note: " + c["note"])
        out.append("")
    if not claims:
        out += ["No claims have been recorded.", ""]

    out += ["## Work log", ""]
    unknown = set()
    for t in tasks:
        out.append("### T{} {} ({})".format(t["id"], t["title"], t["status"]))
        if t["result"]:
            out += ["", "Model's summary (not checked):", "", t["result"]]
            for found in re.findall(r"\bS(\d+)\b", t["result"]):
                if int(found) in sources:
                    cited.add(int(found))
                else:
                    unknown.add("S" + found)
        out.append("")
    if unknown:
        out += ["**Warning:** the summaries cite sources that do not exist: {}".format(
            ", ".join(sorted(unknown))), ""]

    experiments = store.rows("SELECT * FROM experiments ORDER BY id")
    if experiments:
        out += ["## Experiments", "", "| ID | Name | Exit | Seconds | Seed | Reproduced | Folder |",
                "|---|---|---|---|---|---|---|"]
        out += ["| E{id} | {name} | {exit_code} | {duration} | {seed} | {r} | {dir} |".format(
            r="yes" if e["reproduced"] else "no", **e) for e in experiments]
        out.append("")

    out += ["## References", ""]
    out += ["- [S{}] {}".format(i, reference(sources[i])) for i in sorted(cited) if i in sources] or ["None cited."]
    path = project.root / "manuscript" / "report.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    (path.parent / "references.bib").write_text(
        "\n\n".join(bibtex(sources[i]) for i in sorted(cited) if i in sources) + "\n", encoding="utf-8")
    return path
