"""Download a public Stack Exchange data dump and turn its questions into rows.

The 2020 version used Kaggle's "Facebook Recruiting III" StackOverflow file,
which needs a Kaggle login and can't be redistributed. The Stack Exchange dumps
on archive.org are CC BY-SA 4.0, so anyone can rerun this.
"""
from __future__ import annotations

import gzip
import json
import re
import shutil
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

DUMP_URL = "https://archive.org/download/stackexchange/{site}.7z"
DEFAULT_SITE = "datascience.stackexchange.com"


def download(site: str = DEFAULT_SITE, raw_dir: Path = Path("data/raw")) -> Path:
    """Fetch the site's .7z dump once; later runs reuse the file."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"{site}.7z"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(DUMP_URL.format(site=site)) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.rename(dest)
    return dest


def extract_posts(archive: Path) -> Path:
    """Pull Posts.xml out of the .7z with bsdtar (libarchive reads 7z)."""
    out_dir = archive.parent / archive.stem
    posts = out_dir / "Posts.xml"
    if posts.exists():
        return posts
    out_dir.mkdir(parents=True, exist_ok=True)
    if not shutil.which("bsdtar"):
        raise SystemExit("bsdtar not found. On Ubuntu: sudo apt install libarchive-tools")
    subprocess.run(["bsdtar", "-xf", str(archive), "-C", str(out_dir), "Posts.xml"], check=True)
    return posts


def split_tags(raw: str) -> list[str]:
    """Dumps store tags as '|a|b|' (2024+) or '<a><b>' (older)."""
    return [t for t in re.split(r"[|<>]+", raw or "") if t]


def parse_posts(posts_xml: Path) -> Iterator[dict]:
    """Yield every question (PostTypeId 1) with its title, HTML body and tags."""
    for _, el in ET.iterparse(posts_xml, events=("end",)):
        if el.tag != "row":
            continue
        a = el.attrib
        if a.get("PostTypeId") == "1" and a.get("Tags"):
            yield {
                "id": int(a["Id"]),
                "created": a.get("CreationDate", ""),
                "title": a.get("Title", ""),
                "body": a.get("Body", ""),
                "tags": split_tags(a["Tags"]),
            }
        el.clear()  # keep memory flat on big dumps


def write_jsonl(rows, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
