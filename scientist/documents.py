"""Turn documents into page texts, and download open-access PDFs."""
from __future__ import annotations

import html.parser
import ipaddress
import re
import socket
import urllib.parse
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List

from .literature import AGENT

MAX_BYTES = 50 * 1024 * 1024
PAGE_CHARS = 4000
TEXT_TYPES = (".txt", ".md", ".tex", ".csv", ".json", ".py", ".rst", ".bib")


class DocumentError(Exception):
    pass


class _Strip(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        if tag in ("p", "div", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def split(text: str, size: int = PAGE_CHARS) -> List[str]:
    pages, current = [], ""
    for line in text.splitlines(True):
        while len(line) > size:
            line, rest = line[:size], line[size:]
            pages.append(current + line)
            current, line = "", rest
        if len(current) + len(line) > size and current:
            pages.append(current)
            current = ""
        current += line
    if current.strip():
        pages.append(current)
    return pages


def extract(path: Path) -> List[str]:
    """Page texts. PDF pages are real pages; other formats are fixed-size parts."""
    if path.stat().st_size > MAX_BYTES:
        raise DocumentError("File is larger than 50 MB")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise DocumentError("PDF support needs pypdf: pip install pypdf")
        try:
            pages = [page.extract_text() or "" for page in PdfReader(str(path)).pages]
        except Exception as exc:  # pypdf raises many types on damaged files
            raise DocumentError("Could not read PDF: {}".format(exc))
        if not any(p.strip() for p in pages):
            raise DocumentError("No text in this PDF (probably scanned; OCR is not supported)")
        return pages
    if suffix == ".docx":
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(str(path)) as archive:
            if archive.getinfo("word/document.xml").file_size > MAX_BYTES:
                raise DocumentError("Document is too large")
            root = ET.fromstring(archive.read("word/document.xml"))
        return split("\n".join("".join(t.text or "" for t in p.iter(ns + "t"))
                               for p in root.iter(ns + "p")))
    if suffix in (".html", ".htm"):
        parser = _Strip()
        parser.feed(path.read_text(encoding="utf-8", errors="replace"))
        return split("".join(parser.parts))
    if suffix in TEXT_TYPES:
        return split(path.read_text(encoding="utf-8", errors="replace"))
    raise DocumentError("Unsupported format: " + (suffix or path.name))


def normalise(text: str) -> str:
    """For matching quotes against extracted text."""
    text = text.replace("\u00ad", "")
    for a, b in (("\ufb01", "fi"), ("\ufb02", "fl"), ("\u2019", "'"), ("\u2018", "'"),
                 ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")):
        text = text.replace(a, b)
    text = re.sub(r"-\s*\n\s*", "", text)   # words hyphenated across lines
    text = text.replace("-", "")
    return " ".join(text.lower().split())


def _public(url: str) -> None:
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise DocumentError("Only http(s) downloads are allowed")
    try:
        infos = socket.getaddrinfo(parts.hostname, None)
    except socket.gaierror as exc:
        raise DocumentError("Cannot resolve {}: {}".format(parts.hostname, exc))
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise DocumentError("Refusing to download from a private network address")


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _public(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_pdf(url: str, target: Path) -> None:
    _public(url)
    opener = urllib.request.build_opener(_CheckedRedirect())
    try:
        with opener.open(urllib.request.Request(url, headers={"user-agent": AGENT}), timeout=60) as response:
            data = response.read(MAX_BYTES + 1)
    except OSError as exc:
        raise DocumentError("Download failed: {}".format(exc))
    if len(data) > MAX_BYTES:
        raise DocumentError("PDF is larger than 50 MB")
    if not data.startswith(b"%PDF"):
        raise DocumentError("The link did not return a PDF (often a paywall or landing page)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
