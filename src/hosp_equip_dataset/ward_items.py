from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class EquipmentClass:
    class_id: str
    name: str
    category: str


_HEADING_RE = re.compile(r"^\s*##\s+(.+?)\s*$")
_ITEM_RE = re.compile(r"^\s*-\s+\*\*(.+?)\*\*:")


def _slugify(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unknown"


def load_classes_from_markdown(path: str | Path) -> list[EquipmentClass]:
    """
    Parses the formatted `hospitalWardItems.md` file:
    - headings: `## Category`
    - items: `- **Name**: description`
    """
    p = Path(path)
    category = "uncategorized"
    classes: list[EquipmentClass] = []

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            hm = _HEADING_RE.match(line)
            if hm:
                category = hm.group(1).strip()
                continue

            im = _ITEM_RE.match(line)
            if im:
                name = im.group(1).strip()
                class_id = _slugify(name)
                classes.append(EquipmentClass(class_id=class_id, name=name, category=category))

    # De-dup by class_id while preserving order
    seen: set[str] = set()
    out: list[EquipmentClass] = []
    for c in classes:
        if c.class_id in seen:
            continue
        seen.add(c.class_id)
        out.append(c)
    return out


def iter_queries_for_class(
    *,
    name: str,
    templates: Iterable[str],
    context_terms: Iterable[str],
    negative_terms: Iterable[str],
) -> list[str]:
    negatives = " ".join(negative_terms)
    queries: list[str] = []
    for context in context_terms:
        for tmpl in templates:
            queries.append(tmpl.format(name=name, context=context, negatives=negatives).strip())
    # De-dup while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        if q in seen:
            continue
        seen.add(q)
        out.append(q)
    return out


