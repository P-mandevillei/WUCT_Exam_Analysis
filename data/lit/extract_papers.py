#!/usr/bin/env python3
"""Extract paper metadata from saved ACS search-result HTML pages.

The script uses only Python's standard library. By default it reads numbered
``*.html`` files in the directory containing this script and writes
``papers.jsonl`` there. Records are deduplicated by DOI (or normalized title
when no DOI is present), while retaining every source-page occurrence.

The saved ACS result pages often contain an "Abstract" button whose content is
loaded dynamically and therefore is not present in the HTML. Such records have
``abstract: null``. Search-result snippets are retained in a separate field and
are never represented as abstracts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin


BASE_URL = "https://pubs.acs.org"


def clean_text(value: str) -> str:
    """Collapse HTML-rendered whitespace into a single space."""
    return re.sub(r"\s+", " ", value).strip()


def class_tokens(attributes: list[tuple[str, str | None]]) -> set[str]:
    value = dict(attributes).get("class") or ""
    return set(value.split())


def attr_value(attributes: list[tuple[str, str | None]], key: str) -> str | None:
    return dict(attributes).get(key)


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    value = clean_text(value)
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value, flags=re.I)
    value = value.rstrip(". ,;)")
    return value.lower() or None


def parse_date(value: str | None) -> tuple[str | None, int | None]:
    """Return an ISO date and year when ACS's displayed date is parseable."""
    if not value:
        return None, None
    cleaned = re.sub(r"^Publication Date:\s*", "", clean_text(value), flags=re.I)
    for pattern in ("%d %B %Y", "%d %b %Y", "%B %d, %Y", "%Y"):
        try:
            parsed = datetime.strptime(cleaned, pattern)
            if pattern == "%Y":
                return cleaned, parsed.year
            return parsed.date().isoformat(), parsed.year
        except ValueError:
            pass
    year_match = re.search(r"\b(18|19|20)\d{2}\b", cleaned)
    return cleaned or None, int(year_match.group(0)) if year_match else None


@dataclass
class ResultRecord:
    title_parts: list[str] = field(default_factory=list)
    date_parts: list[str] = field(default_factory=list)
    snippet_parts: list[str] = field(default_factory=list)
    abstract_parts: list[str] = field(default_factory=list)
    title_url: str | None = None
    doi: str | None = None


class ACSResultsParser(HTMLParser):
    """Small stateful parser for ACS/Silverchair search-result markup."""

    ABSTRACT_CLASSES = {
        "abstractInFull",
        "abstract-text",
        "abstract-content",
        "article-abstract",
        "wi-abstract",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[ResultRecord] = []
        self.record: ResultRecord | None = None
        self.record_depth = 0
        self.div_depth = 0
        self.capture_stack: list[tuple[str, int]] = []
        self.in_title_container_depth: int | None = None
        self.in_doi_container_depth: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = class_tokens(attrs)

        if tag == "div":
            self.div_depth += 1
            if self.record is None and {"sr-list", "al-article-box"}.issubset(classes):
                self.record = ResultRecord()
                self.record_depth = self.div_depth

            if self.record is not None:
                if "sri-title" in classes:
                    self.in_title_container_depth = self.div_depth
                if "sri-date" in classes:
                    self.capture_stack.append(("date", self.div_depth))
                if "snippet" in classes:
                    self.capture_stack.append(("snippet", self.div_depth))
                if "citation-label" in classes:
                    self.in_doi_container_depth = self.div_depth
                if classes.intersection(self.ABSTRACT_CLASSES):
                    self.capture_stack.append(("abstract", self.div_depth))

        if self.record is None:
            return

        if tag == "a":
            href = attr_value(attrs, "href")
            if self.in_title_container_depth is not None and not self.record.title_url:
                self.record.title_url = urljoin(BASE_URL, href) if href else None
                self.capture_stack.append(("title", self.div_depth))
            if self.in_doi_container_depth is not None and href:
                doi = normalize_doi(href)
                if doi and doi.startswith("10."):
                    self.record.doi = doi

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.capture_stack and self.capture_stack[-1][0] == "title":
            self.capture_stack.pop()

        if tag != "div":
            return

        if self.record is not None:
            self.capture_stack = [
                item for item in self.capture_stack if item[1] != self.div_depth
            ]
            if self.in_title_container_depth == self.div_depth:
                self.in_title_container_depth = None
            if self.in_doi_container_depth == self.div_depth:
                self.in_doi_container_depth = None

            if self.record_depth == self.div_depth:
                self.results.append(self.record)
                self.record = None
                self.record_depth = 0
                self.capture_stack.clear()
                self.in_title_container_depth = None
                self.in_doi_container_depth = None

        self.div_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.record is None or not self.capture_stack or not data.strip():
            return
        destination = self.capture_stack[-1][0]
        getattr(self.record, f"{destination}_parts").append(data)


def numeric_html_files(input_dir: Path) -> list[Path]:
    files = [path for path in input_dir.glob("*.html") if path.stem.isdigit()]
    return sorted(files, key=lambda path: int(path.stem))


def parse_file(path: Path) -> list[dict[str, object]]:
    parser = ACSResultsParser()
    text = path.read_text(encoding="utf-8", errors="replace")
    parser.feed(text)
    records: list[dict[str, object]] = []

    for rank, parsed in enumerate(parser.results, start=1):
        title = clean_text(" ".join(parsed.title_parts)) or None
        raw_date = clean_text(" ".join(parsed.date_parts)) or None
        publication_date, publication_year = parse_date(raw_date)
        snippet = clean_text(" ".join(parsed.snippet_parts)) or None
        abstract = clean_text(" ".join(parsed.abstract_parts)) or None
        records.append(
            {
                "title": title,
                "publication_date": publication_date,
                "publication_date_raw": (
                    re.sub(r"^Publication Date:\s*", "", raw_date, flags=re.I)
                    if raw_date
                    else None
                ),
                "publication_year": publication_year,
                "abstract": abstract,
                "abstract_available": abstract is not None,
                "search_snippet": snippet,
                "doi": parsed.doi,
                "url": parsed.title_url,
                "source_pages": [int(path.stem)],
                "source_occurrences": [
                    {"page": int(path.stem), "rank_on_page": rank}
                ],
            }
        )
    return records


def normalized_title(value: object) -> str:
    text = str(value or "").casefold()
    return re.sub(r"[^a-z0-9]+", "", text)


def deduplicate(records: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    merged: dict[str, dict[str, object]] = {}
    order: list[str] = []

    for record in records:
        doi = record.get("doi")
        key = f"doi:{doi}" if doi else f"title:{normalized_title(record.get('title'))}"
        if key not in merged:
            merged[key] = record
            order.append(key)
            continue

        existing = merged[key]
        for field in (
            "title",
            "publication_date",
            "publication_date_raw",
            "publication_year",
            "abstract",
            "search_snippet",
            "doi",
            "url",
        ):
            if not existing.get(field) and record.get(field):
                existing[field] = record[field]
        existing["abstract_available"] = bool(existing.get("abstract"))
        existing["source_pages"] = sorted(
            set(existing["source_pages"]) | set(record["source_pages"])
        )
        existing["source_occurrences"].extend(record["source_occurrences"])

    output = [merged[key] for key in order]
    for index, record in enumerate(output, start=1):
        record["record_id"] = f"JCE-{index:04d}"
        # Put the stable identifier first for easier inspection of JSONL files.
        ordered = {"record_id": record.pop("record_id"), **record}
        record.clear()
        record.update(ordered)
    return output


def write_jsonl(path: Path, records: Iterable[dict[str, object]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_argument_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=script_dir,
        help="Directory containing numbered HTML files (default: script directory)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "papers.jsonl",
        help="Output JSONL path (default: papers.jsonl beside this script)",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    html_files = numeric_html_files(args.input_dir)
    if not html_files:
        print(f"No numbered HTML files found in {args.input_dir}", file=sys.stderr)
        return 2

    raw_records: list[dict[str, object]] = []
    empty_files: list[str] = []
    no_result_files: list[str] = []
    for path in html_files:
        if path.stat().st_size == 0:
            empty_files.append(path.name)
            continue
        parsed = parse_file(path)
        if not parsed:
            no_result_files.append(path.name)
        raw_records.extend(parsed)

    records = deduplicate(raw_records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = write_jsonl(args.output, records)
    abstract_count = sum(bool(record["abstract_available"]) for record in records)

    print(f"HTML files discovered: {len(html_files)}")
    print(f"Result occurrences parsed: {len(raw_records)}")
    print(f"Unique records written: {count}")
    print(f"Records with saved abstract text: {abstract_count}")
    print(f"Output: {args.output}")
    if empty_files:
        print(f"Warning: empty HTML files skipped: {', '.join(empty_files)}", file=sys.stderr)
    if no_result_files:
        print(
            f"Warning: nonempty HTML files with no recognized results: "
            f"{', '.join(no_result_files)}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
