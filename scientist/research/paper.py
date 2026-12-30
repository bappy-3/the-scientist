"""The write-up. Every sentence is filled from the records, so nothing in it can
be invented; what is not known is stated as such."""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, Dict, List

from ..discovery.ledger import Ledger
from ..report import bibtex, reference
from . import effects
from .blocks import WORDS
from .reading import Field

STATUS = {
    "answered": "It answered a narrower question of its own, stated in the title. That does not close the gap: nothing "
                "here checked whether the answer settles what the authors asked, or whether it was already known.",
    "no_means": "It chose the question but had no means to run an experiment, so this is a proposal, not a result.",
    "out_of_reach": "None of the open problems it examined can be answered with its simulators, so it ran no experiment and "
                    "claims nothing.",
    "rejected": "It could not build an experiment that passed its checks, so the question stays open.",
    "unreliable": "Its experiments gave no reliable answer, so the question stays open.",
}


def _names(items: List[str]) -> str:
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else "".join(items)


def write(pilot: Any, field: Field, options: List[Dict[str, Any]], tried: List[Dict[str, Any]]) -> Path:
    store, final = pilot.project.store, tried[-1]
    result = final["result"]
    cited: Dict[int, int] = {}

    def cite(number: int) -> str:
        if number not in cited:
            p = field.papers[number]
            cited[number] = store.add_source(**{k: v for k, v in dict(p, provider="openalex").items()})
        return "[S{}]".format(cited[number])

    corpus, designs = pilot.ledger.of("read")[0], {d["key"]: d for d in pilot.ledger.of("design")}
    design = designs.get(str(len(tried)), {})
    title = design.get("question") or "{} and {} in {}".format(final["a"].capitalize(), final["b"], field.topic)
    nothing = len(tried) > 1 and all(o["result"]["status"] in ("out_of_reach", "rejected") for o in tried)
    if nothing:
        title = "{}: none of {} questions could be answered".format(field.topic.capitalize(), len(tried))
    verdict, report, tested = None, "", None
    answered = result["status"] == "answered"
    if result.get("experiment"):
        folder = pilot.project.root / store.row("SELECT dir FROM experiments WHERE id=?", (result["experiment"],))["dir"]
        verdict = Ledger(folder / "ledger.jsonl").of("verdict")[0]
        report = (folder / "report.md").read_text(encoding="utf-8").replace("# ", "", 1)
        tested = next((e for e in pilot.ledger.of("effects") if e["key"] == str(len(tried))), None)
        opened = Ledger(folder / "ledger.jsonl").of("open")[0]

    def words(name: str) -> str:
        return "{} ({})".format(name, WORDS[name].split(",")[0]) if design.get("simulator") and name in WORDS else name


    out = ["# " + title, "", "Written by The Scientist, {}. Not peer reviewed. {}".format(
        datetime.date.today().isoformat(), "It worked without asking for approval of its steps."
        if pilot.autonomous else "A person approved the code it ran."), "", "## Summary", ""]
    if nothing:
        unreached = sum(o["result"]["status"] == "out_of_reach" for o in tried)
        out.append("From {} papers on {} ({} to {}), the system listed {} candidate gaps and examined {}. "
                   "{} were out of reach of its simulators and {} got no plan that passed its checks. It ran no "
                   "experiment and claims nothing. In each case the question stays open.".format(
                       corpus["papers"], field.topic, corpus["years"][0], corpus["years"][1], len(options),
                       len(tried), unreached, len(tried) - unreached))
    else:
        out.append("From {} papers on {} ({} to {}), the system listed {} candidate gaps and chose "
                   "to study **{}**. {}".format(corpus["papers"], field.topic, corpus["years"][0], corpus["years"][1],
                                                len(options), final["label"], STATUS[result["status"]]))
    if verdict and answered:
        if result["replicated"]:
            out.append("In its simulation it found `{} = {}`, and an independent repeat agreed.".format(
                opened["output"], verdict["formula"]))
        good = [e for e in tested["effects"] if e["held"]] if tested else []
        if good:
            out.append("In its simulation, on measurements made after it had committed to these statements, {}.".format(
                _names(["more {} {} {}".format(words(e["input"]), e["said"], words(opened["output"])) for e in good])))
    themes = field.concepts[:10]
    out += ["", "## The field", "", "The most established concepts are {}.".format(_names(themes)), "",
            "## The last question examined" if nothing else "## The gap", ""]
    if final["kind"] == "stated":
        paper = field.papers[final["quotes"][0]["paper"]]
        out += ["Researchers stated this open problem themselves in {}:".format(paper["year"]), ""]
    else:
        out += ["**{}** appears in {} of the papers read and **{}** in {}, but no paper read has both.".format(
                final["a"], field.frequency[final["a"]], final["b"], field.frequency[final["b"]]),
            "A search of all of OpenAlex found {} paper(s) whose title or abstract contains both phrases.".format(final["count"]),
            "Both have been studied together with {}, which is why a connection is plausible.".format(
                _names(final["bridges"]))]
        if final["count"] > 20:
            out.append("**So this is not a blank spot**: it is under-explored within this field at most.")
    if final["quotes"]:
        if final["kind"] != "stated":
            out += ["", "Authors on what is not settled about these concepts:", ""]
        out += ["> {} {}".format(q["text"], cite(q["paper"])) for q in final["quotes"]]
    if final["kind"] == "stated":
        out += ["", "Work published since then may have addressed it; only abstracts in this sample were checked."]
    out += ["", "Main papers on each concept: {}.".format("; ".join("{} {}".format(c, " ".join(
        cite(n) for n in sorted(field.where[c], key=lambda n: -(field.papers[n]["cited_by"] or 0))[:3]))
        for c in (final["a"], final["b"]) + tuple(final["bridges"][:1]))), "", "## Decisions", ""]
    results = {str(i + 1): o["result"] for i, o in enumerate(tried)}
    for made in pilot.ledger.of("decide"):
        if made["key"] not in results:
            continue
        out += ["**Decision {}: {}.** It {}. The choice holds in {:.0%} of {} weightings{}.".format(
            made["key"], made["label"], made["reason"], made["robust"], "2000 random",
            ", so it was a close call" if made["robust"] < 0.5 else ""), ""]
        if made["key"] == "1" or results[made["key"]]["status"] != "out_of_reach":
            out += ["| Option | Score | Promise | Openness | Answerable here | Stated need | Meaningful | Papers on both |",
                    "|---|---|---|---|---|---|---|---|"]
            out += ["| {label} | {utility:.3f} | {promise:.2f} | {openness:.2f} | {answerable:.2f} | {evidence:.2f} | "
                "{meaning:.2f} | {papers} |".format(papers="-" if row["count"] is None else row["count"], **row) for row in made["table"][:6]]
            out.append("")
        r = results[made["key"]]
        out += ["Outcome: {} ({}).".format(r["status"].replace("_", " "), r["reason"]), ""]
    out += ["## Method", ""]
    if design.get("code"):
        out += ["Question: {}".format(design["question"]), "", "Mechanism simulated: {}".format(design["mechanism"]), "",
                "{} {} earlier draft(s) were rejected{}. The discovery kernel then "
                "chose the measurements, committed its predictions before testing them, and gave the verdict.".format(
                    "The simulator `{}` is part of The Scientist and was written by its developers. A language model "
                    "chose it, the inputs to vary and the output; its reason, which is an opinion: \"{}\"".format(
                        design["simulator"], design["why"] or "none given") if design.get("simulator") else
                    "A language model wrote this simulation.", len(design["rejected"]), ": " + "; ".join(design["rejected"]) if design["rejected"] else ""),
                "", "Controls, checked before the experiment was allowed to count:", ""] + [
                "- At {setting}, theory expects {low:.4g} to {high:.4g}{of}; it gave {got:.4g}{basis}.".format(
                    of=" for " + c["output"] if "output" in c else "",
                    basis=" ({})".format(c["basis"]) if "basis" in c else "", **{
                        k: c[k] for k in ("setting", "low", "high", "got")}) for c in design["controls"]] + [
                "", "These known results come with the simulator, not from the language model." if design.get("simulator") else
                "The model also chose these controls, so they guard against coding errors, not against a wrong theory.",
                "", "```python", design["code"].rstrip(), "```"]
    else:
        out += ["No experiment was run, so there is no result. To test a question yourself, describe its variables "
                "in a file and run `scientist discover FILE --bench`; it will choose each measurement."]
    if design.get("code"):
        out += ["", "The experiment covers only what it varies: {}. Any other part of the gap quoted above was not tested.".format(
            _names([words(n) for n in opened["variables"]]))]
    if tested:
        out += ["", "## Result", ""] + ["- " + s for s in effects.sentences(tested, words(opened["output"]), words)]
        out += ["", "Predictions for {} settings it had never measured, made from {} earlier measurements without assuming a "
                "formula, explained {:.1%} of the variation (typical error {:.3g}; the output ranged from {:.3g} to {:.3g}).".format(
                    tested["fresh"], tested["learned_from"], max(tested["explained"], 0), tested["typical_error"], *tested["range"])]
    if verdict:
        out += ["", "### Is there a formula?", ""]
        if result["replicated"]:
            out += ["Yes, within the tested range. An independent repeat agreed.", "", report.rstrip()]
        elif verdict["verdict"] == "law":
            out.append("None that can be trusted. One formula passed its tests, but an independent repeat did not find the "
                       "same one, so it is not claimed.")
        elif verdict["verdict"] == "underdetermined":
            out.append("Not settled. Several formulas fit equally well, so none is claimed.")
        elif verdict["verdict"] == "no_effect":
            out.append("The formula search saw no dependence on the inputs. The direct tests above carry more weight, "
                       "because they change one input at a time.")
        else:
            out.append("None was found. {} candidate(s) were tested on fresh measurements and refuted.".format(len(verdict["refuted"])))
        out.append("")
        out.append("All measurements: `{}`.".format((folder / "ledger.jsonl").relative_to(pilot.project.root)))
    best = effects.solution(tested) if answered else {}
    if best:
        out += ["", "## Solution", "", "Within the tested range of the simulation, chosen before measuring and then measured. "
                "None of {} random settings did better by more than 2% of the range:".format(tested["fresh"]), ""]
        out += ["- {} {} ({:.4g}) at {}".format(word, words(opened["output"]), found["value"], ", ".join(
            "{} = {:.4g}".format(k, v) for k, v in found["settings"].items())) for word, found in best.items()]
    out += ["", "## Limits", ""]
    if report:
        out += ["- The result describes the simulation above. Whether the simulation describes the real world was not "
                "tested; a specialist should check the mechanism first.",
                "- The language model may have simplified the question. Compare the question under Method with the gap."]
    if report and design.get("simulator"):
        out.append("- This is a standard kind of model, so the relation may already be known to specialists. The search "
                   "for gaps covers what abstracts say is open; it does not prove that this result is new.")
    if pilot.model is not None:
        out.append("- A language model judged how meaningful each gap is. That judgement is an opinion, not evidence.")
    out += ["- The field was read through titles and abstracts, not full texts.",
            "- The gap finder is modest: in a test on past papers, 4% of its top 50 picks in a field were later taken up "
            "by researchers, against 1% of random pairs.",
            "", "## References", ""]
    out += ["- [S{}] {}".format(i, reference(store.source(i))) for i in sorted(set(cited.values()))]
    out += ["", "Record: ledger.jsonl, {} entries, hash before writing {}".format(
        len(pilot.ledger.entries), pilot.ledger.head[:16])]
    path = pilot.dir / "paper.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    (pilot.dir / "references.bib").write_text(
        "\n\n".join(bibtex(store.source(i)) for i in sorted(set(cited.values()))) + "\n", encoding="utf-8")
    return path
