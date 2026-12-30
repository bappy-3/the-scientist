"""Read a field in bulk and extract its concepts. No language model."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..literature import _get, parse_openalex

STOP = set("""a an the and or but nor of in on at to for from by with without within into onto over under between among
is are was were be been being has have had do does did can could may might must shall should will would this that these
those it its their they them we our us i you he she his her as if then than so such not no yes also both either neither
each every all any some most more less many much few several various different other another same own only just very too
about above below after before during while when where which who whom whose what why how there here however therefore thus
hence moreover furthermore although though because since until unless whether via per vs et al etc e.g i.e using used use
uses based show shows showed shown propose proposes proposed present presents presented provide provides provided study
studies studied paper article work works result results find finds found new novel approach approaches method methods
technique techniques recent recently significant significantly high higher highest low lower lowest large larger small
smaller good better best important well known due compared including included include includes respectively according
one two three four five six first second third further important respect up out through across against toward towards
increase increased increasing decrease decreased decreasing improve improved improving improvement reduce reduced
demonstrate demonstrated demonstrates investigate investigated investigation develop developed development developing
obtained obtain achieve achieved suggest suggests suggested indicate indicates indicated report reported review
reviewed discuss discussed discussion analysis analyses analyzed analyze evaluate evaluated effect effects role
potential possible able highly widely main major key non like make makes made making given following associated related
number total type types level levels rate rates value values case cases time times year years day days data set sets
group groups order part parts form forms addition additionally finally conclusion conclusions conclusions background
objective objectives purpose aim aims methods introduction abstract copyright elsevier rights reserved published
ltd inc license authors author under applied apply application applications performance efficient effective effectively
strong strongly specific particular general generally overall current currently previous previously existing existing
available common commonly similar similarly allow allows allowed enable enables enabled lead leads led cause causes
caused understanding understand understood considered consider considering remains remain need needs needed require
requires required still even yet now many future past long short term terms wide range ranges especially mainly often
usually typically together along around state art real world state-of-the-art et-al well-known so-called km mm cm nm kg mg
ml mv ev hz khz mhz ghz mpa gpa ph wt vol mol min hr hrs sec ma cm2 cm-2 mah g-1 m-2 °c c""".split())
GENERIC = set("""system systems model models process processes problem problems factor factors property properties
condition conditions parameter parameters structure structures function functions change changes sample samples
experiment experiments test tests mechanism mechanisms area areas field fields challenge challenges strategy strategies
framework issue issues research researchers literature article characteristics response responses activity
measurement measurements material materials algorithm algorithms technology technologies information region regions""".split())
# Whole phrases that belong to the way papers are written, not to a subject.
BOILERPLATE = re.compile(
    r"^(confidence interval|standard deviation|statistical significance|numerical results?|experimental results?|"
    r"case study|wide variety|creative commons|open access|systematic review|meta-analysis|web of science|"
    r"open (question|problem|challenge|issue)|key question|important question|united states|south korea|sao paulo|odds ratio|p-value|regression analysis|supplementary materials?)$")
GAP_CUES = [(re.compile(p, re.I), w) for p, w in (
    (r"\b(remains?|is|are) (still |largely |poorly |not |yet )*(unclear|unknown|unexplored|understood|unresolved|elusive|"
     r"controversial|debated|underexplored|understudied)\b", 1.0),
    (r"\b(little|less|not much) (is|was|has been) (known|understood|done|reported)\b", 1.0),
    (r"\b(has|have) not (yet )?been (fully |well |systematically |thoroughly |widely )?"
     r"(studied|explored|investigated|examined|established|addressed|clarified|understood|reported|tested)\b", 1.0),
    (r"\b(lack|scarcity|paucity) of (\w+ ){0,3}(studies|research|knowledge|understanding|data|evidence|consensus)\b", 0.8),
    (r"\b(open|unsolved|unanswered) (question|problem|challenge|issue)s?\b", 1.0),
    (r"\b(future (work|research|studies)|further (research|studies|investigation|work))\b", 0.7),
    (r"\b(remains?|is still) (a |an )?(major |key |big |significant |great )?(challenge|bottleneck|obstacle|limitation)", 0.8),
    (r"\b(fails?|failed|struggles?|unable) to\b", 0.4))]
# "This has not been studied. Here we study it": the paper closes its own gap.
CLOSES = re.compile(r"\b(here|herein|in this (paper|work|study|article|letter|contribution|thesis)|this (paper|work|study|"
                    r"article|letter)|we (propose|study|investigate|present|introduce|develop|address|show|examine|explore|"
                    r"analy[sz]e|consider|find|derive|demonstrate|use|aim|report|provide|apply|test)|to (address|fill|"
                    r"overcome|tackle|solve|bridge) (this|these|the))\b", re.I)


OPEN_WORDS = ('("remains unclear" OR "remain unclear" OR "poorly understood" OR "little is known" OR "not been studied" OR '
              '"not been explored" OR "open question" OR "remains unknown" OR "not well understood")')


class ReadingError(Exception):
    pass


def bulk(query: str, start: Optional[str], end: Optional[str], pages: int, cache: Path) -> List[Dict[str, Any]]:
    """Papers on a topic with abstracts, 200 per request, cached on disk."""
    papers, seen = [], set()
    for page in range(1, pages + 1):
        filters = ["title_and_abstract.search:" + re.sub(r"[,|:!]", " ", query), "has_abstract:true", "language:en"]
        if start:
            filters.append("from_publication_date:" + start)
        if end:
            filters.append("to_publication_date:" + end)
        params = {"filter": ",".join(filters), "per-page": 200, "page": page,
                  "select": "id,display_name,publication_year,cited_by_count,abstract_inverted_index,doi,"
                            "authorships,primary_location,best_oa_location"}
        data = _cached(params, cache)
        found = parse_openalex(data)
        for paper in found:
            key = re.sub(r"\W+", "", paper["title"].lower())
            if key and paper["abstract"] and key not in seen:
                seen.add(key)
                papers.append(paper)
        if len(data.get("results", [])) < 200:
            break
    return papers


def count(query: str, cache: Path, end: Optional[str] = None) -> int:
    """How many papers match, for example '"a b" AND "c d"'."""
    filters = ["title_and_abstract.search:" + re.sub(r"[,|:!]", " ", query)]
    if end:
        filters.append("to_publication_date:" + end)
    return int(_cached({"filter": ",".join(filters), "per-page": 1, "select": "id"}, cache)["meta"]["count"])


def _cached(params: Dict[str, Any], cache: Path) -> Dict[str, Any]:
    text = urllib.parse.urlencode(sorted(params.items()))
    path = cache / (hashlib.sha256(text.encode()).hexdigest()[:24] + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if os.environ.get("OPENALEX_API_KEY"):
        text += "&" + urllib.parse.urlencode({"api_key": os.environ["OPENALEX_API_KEY"]})
    try:
        raw = _get("https://api.openalex.org/works?" + text, timeout=60)
        data = json.loads(raw.decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise ReadingError("OpenAlex's free daily limit is used up. It resets at midnight UTC; a free key "
                               "(openalex.org/settings/api, then set OPENALEX_API_KEY) raises it.")
        raise ReadingError("OpenAlex returned HTTP {}".format(exc.code))
    except (OSError, ValueError) as exc:
        raise ReadingError("Cannot reach OpenAlex: {}".format(exc))
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(str(tmp), str(path))
    return data


def sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if len(s.strip()) > 12]


def _singular(word: str) -> str:
    if word in ("species", "series", "diabetes", "rabies"):
        return word
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and re.search(r"(ss|x|ch|sh)es$", word):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not re.search(r"(ss|us|is|ics)$", word):
        return word[:-1]
    return word


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*|[^\sa-z0-9]|\d+", text.lower())


def acronyms(texts: List[str]) -> Dict[str, str]:
    """'convolutional neural networks (CNNs)' -> {'cnn': 'convolutional neural network'}"""
    votes: Dict[str, collections.Counter] = {}
    for text in texts:
        for match in re.finditer(r"\(([A-Z][A-Za-z]{0,6}[A-Z])s?\)", text):
            short = match.group(1)
            words = re.findall(r"[A-Za-z]+", text[max(0, match.start() - 120):match.start()])
            letters = [c.lower() for c in short if c.isupper()]
            for size in range(len(letters), min(len(letters) + 2, len(words)) + 1):
                tail = words[-size:]
                heads = [w[0].lower() for w in tail]
                rest = iter(heads)
                if heads and heads[0] == letters[0] and all(c in rest for c in letters):
                    full = " ".join(_singular(w.lower()) for w in tail)
                    votes.setdefault(short.lower(), collections.Counter())[full] += 1
                    break
    return {k: v.most_common(1)[0][0] for k, v in votes.items() if v.most_common(1)[0][1] >= 2 and len(k) > 1}


class Field:
    """Papers on a topic, the concepts in them, and who appears with whom."""

    def __init__(self, topic: str, papers: List[Dict[str, Any]], most: int = 260):
        self.topic, self.papers = topic, papers
        texts = [p["title"] + ". " + p["abstract"] for p in papers]
        self.short = acronyms(texts)
        documents = [self._phrases(t) for t in texts]
        frequency = collections.Counter(p for doc in documents for p in set(doc))
        least = max(3, len(papers) // 130)
        topic_words = {_singular(w) for w in _tokens(topic) if w.isalpha() or "-" in w}

        inner = {_singular(w) for w in _tokens(topic)[:-1]}

        def keep(phrase: str) -> bool:
            words = phrase.split(" ")
            if len(words) > 1 and words[-1] in inner:      # cut off mid-topic: 'deep reinforcement'
                return False
            parts = set(words) | {x for w in words for x in w.split("-")}
            return not (parts <= topic_words | GENERIC or BOILERPLATE.match(phrase)
                        or topic_words <= parts or frequency[phrase] > 0.4 * len(papers))

        candidates = {p: n for p, n in frequency.items() if n >= least and keep(p)}
        # A phrase that lives almost only inside a longer one is a fragment.
        inside = collections.defaultdict(int)
        for phrase, n in candidates.items():
            words = phrase.split(" ")
            for size in range(1, len(words)):
                for i in range(len(words) - size + 1):
                    part = " ".join(words[i:i + size])
                    inside[part] = max(inside[part], n)
        ranked = sorted((p for p, n in candidates.items() if inside[p] < 0.7 * n),
                        key=lambda p: -candidates[p] * (1 + 0.3 * p.count(" ")))
        self.concepts = ranked[:most]
        known = set(self.concepts)
        self.members = [sorted(set(doc) & known) for doc in documents]
        self.frequency = {c: frequency[c] for c in self.concepts}
        self.where: Dict[str, List[int]] = {c: [] for c in self.concepts}
        self.together: Dict[Tuple[str, str], int] = collections.Counter()
        for number, found in enumerate(self.members):
            for i, a in enumerate(found):
                self.where[a].append(number)
                for b in found[i + 1:]:
                    self.together[(a, b)] += 1

    def _phrases(self, text: str) -> List[str]:
        out, run = [], []

        def flush():
            for size in range(1, 5):
                for i in range(len(run) - size + 1):
                    words = run[i:i + size]
                    if words[0] in GENERIC or (size == 1 and "-" not in words[0]):
                        if not (size == 1 and words[0] in self.short):
                            continue
                    out.append(" ".join(words))
            del run[:]

        for token in _tokens(text):
            if token in STOP or not re.match(r"[a-z]", token) or len(token) < 2:
                flush()
                continue
            word = _singular(token)
            run.extend(self.short[word].split(" ") if word in self.short else [word])
        flush()
        return out

    def phrases_in(self, text: str) -> set:
        return set(self._phrases(text)) & set(self.concepts)

    def pair(self, a: str, b: str) -> int:
        return self.together.get((a, b) if a < b else (b, a), 0)

    def stated_gaps(self) -> List[Dict[str, Any]]:
        """Sentences in which authors themselves say something is not known."""
        out = []
        for number, paper in enumerate(self.papers):
            text = sentences(paper["abstract"])
            for place, sentence in enumerate(text):
                weight = max((w for cue, w in GAP_CUES if cue.search(sentence)), default=0)
                if weight:
                    found = self.phrases_in(sentence)
                    if found:
                        out.append({"paper": number, "text": sentence, "concepts": sorted(found), "weight": weight,
                                    "closed": any(CLOSES.search(s) for s in text[place:place + 3]),
                                    "year": paper["year"] or 0})
        return out
