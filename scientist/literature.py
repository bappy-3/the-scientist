"""Literature search. Only the search query leaves the machine."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Tuple

from . import __version__

Paper = Dict[str, Any]
AGENT = "the-scientist/{} (noncommercial research tool)".format(__version__)
_last_arxiv = [0.0]


def _get(url: str, headers: Dict[str, str] = None, timeout: int = 40) -> bytes:
    request = urllib.request.Request(url, headers=dict({"user-agent": AGENT}, **(headers or {})))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _json(url: str, params: Dict[str, Any], headers: Dict[str, str] = None) -> Dict[str, Any]:
    return json.loads(_get(url + "?" + urllib.parse.urlencode(params), headers).decode())


def _text(value: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", value or "").split())


def parse_openalex(data: Dict[str, Any]) -> List[Paper]:
    papers = []
    for work in data.get("results", []):
        positions: List[Tuple[int, str]] = []
        for word, places in (work.get("abstract_inverted_index") or {}).items():
            positions.extend((p, word) for p in places)
        location = work.get("primary_location") or {}
        oa = work.get("best_oa_location") or {}
        papers.append({
            "title": _text(work.get("display_name")),
            "authors": [a["author"]["display_name"] for a in work.get("authorships", [])[:12]
                        if a.get("author", {}).get("display_name")],
            "year": work.get("publication_year"),
            "venue": ((location.get("source") or {}).get("display_name")),
            "abstract": _text(" ".join(w for _, w in sorted(positions))),
            "doi": (work.get("doi") or "").replace("https://doi.org/", ""),
            "url": work.get("doi") or work.get("id"),
            "pdf_url": oa.get("pdf_url"),
            "cited_by": work.get("cited_by_count"),
        })
    return papers


def parse_arxiv(xml: bytes) -> List[Paper]:
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    papers = []
    for entry in ET.fromstring(xml).findall("a:entry", ns):
        ident = entry.findtext("a:id", "", ns).split("/abs/")[-1]
        published = entry.findtext("a:published", "", ns)
        papers.append({
            "title": _text(entry.findtext("a:title", "", ns)),
            "authors": [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)][:12],
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "venue": "arXiv",
            "abstract": _text(entry.findtext("a:summary", "", ns)),
            "doi": entry.findtext("x:doi", "", ns),
            "arxiv_id": re.sub(r"v\d+$", "", ident),
            "url": "https://arxiv.org/abs/" + ident,
            "pdf_url": "https://arxiv.org/pdf/" + ident,
        })
    return papers


def parse_crossref(data: Dict[str, Any]) -> List[Paper]:
    papers = []
    for item in data.get("message", {}).get("items", []):
        date = (item.get("issued") or {}).get("date-parts") or [[None]]
        papers.append({
            "title": _text(" ".join(item.get("title") or [])),
            "authors": [" ".join(filter(None, (a.get("given"), a.get("family"))))
                        for a in item.get("author", [])[:12]],
            "year": date[0][0],
            "venue": " ".join(item.get("container-title") or []),
            "abstract": _text(item.get("abstract")),
            "doi": item.get("DOI"),
            "url": item.get("URL"),
            "cited_by": item.get("is-referenced-by-count"),
        })
    return papers


def parse_europepmc(data: Dict[str, Any]) -> List[Paper]:
    papers = []
    for item in data.get("resultList", {}).get("result", []):
        links = (item.get("fullTextUrlList") or {}).get("fullTextUrl", [])
        pdf = next((u["url"] for u in links if u.get("documentStyle") == "pdf"
                    and u.get("availabilityCode") in ("OA", "F")), None)
        year = str(item.get("pubYear", ""))
        papers.append({
            "title": _text(item.get("title")),
            "authors": [a for a in (item.get("authorString") or "").rstrip(".").split(", ") if a][:12],
            "year": int(year) if year.isdigit() else None,
            "venue": ((item.get("journalInfo") or {}).get("journal") or {}).get("title"),
            "abstract": _text(item.get("abstractText")),
            "doi": item.get("doi"),
            "url": "https://europepmc.org/article/{}/{}".format(item.get("source"), item.get("id")),
            "pdf_url": pdf,
            "cited_by": item.get("citedByCount"),
        })
    return papers


def parse_semanticscholar(data: Dict[str, Any]) -> List[Paper]:
    papers = []
    for item in data.get("data") or []:
        ids = item.get("externalIds") or {}
        papers.append({
            "title": _text(item.get("title")),
            "authors": [a.get("name", "") for a in item.get("authors", [])[:12]],
            "year": item.get("year"),
            "venue": item.get("venue"),
            "abstract": _text(item.get("abstract")),
            "doi": ids.get("DOI"),
            "arxiv_id": ids.get("ArXiv"),
            "url": item.get("url"),
            "pdf_url": (item.get("openAccessPdf") or {}).get("url"),
            "cited_by": item.get("citationCount"),
        })
    return papers


def openalex(query, limit):
    params = {"search": query, "per-page": limit}
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    return parse_openalex(_json("https://api.openalex.org/works", params))


def arxiv(query, limit):
    wait = 3.0 - (time.time() - _last_arxiv[0])  # arXiv asks for 3 s between calls
    if wait > 0:
        time.sleep(wait)
    _last_arxiv[0] = time.time()
    terms = " AND ".join("all:" + w for w in re.findall(r"[\w-]+", query)[:8])
    params = {"search_query": terms, "max_results": limit, "sortBy": "relevance"}
    return parse_arxiv(_get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)))


def crossref(query, limit):
    return parse_crossref(_json("https://api.crossref.org/works", {"query": query, "rows": limit}))


def europepmc(query, limit):
    return parse_europepmc(_json("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                                 {"query": query, "format": "json", "pageSize": limit,
                                  "resultType": "core"}))


def semanticscholar(query, limit):
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    fields = "title,authors,year,venue,abstract,externalIds,url,openAccessPdf,citationCount"
    return parse_semanticscholar(_json("https://api.semanticscholar.org/graph/v1/paper/search",
                                       {"query": query, "limit": limit, "fields": fields},
                                       {"x-api-key": key} if key else None))


PROVIDERS: Dict[str, Callable] = {
    "openalex": openalex, "arxiv": arxiv, "crossref": crossref,
    "europepmc": europepmc, "semanticscholar": semanticscholar,
}
DEFAULT_PROVIDERS = ("openalex", "arxiv")


def search(query: str, providers=None, limit: int = 8) -> Tuple[List[Paper], List[str]]:
    """Returns (papers, errors). One failing provider does not stop the rest."""
    papers, errors = [], []
    for name in providers or DEFAULT_PROVIDERS:
        fetch = PROVIDERS.get(name)
        if not fetch:
            errors.append("unknown provider " + name)
            continue
        try:
            for paper in fetch(query, limit):
                if paper.get("title"):
                    paper["provider"] = name
                    papers.append(paper)
        except (urllib.error.URLError, OSError, ValueError, KeyError, ET.ParseError) as exc:
            errors.append("{}: {}".format(name, exc))
    return papers, errors
