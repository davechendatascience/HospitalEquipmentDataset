from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlparse

import httpx


@dataclass(frozen=True)
class CommonsLicenseInfo:
    license_id: str  # e.g. CC-BY-4.0, CC0-1.0, PUBLIC_DOMAIN, UNKNOWN
    license_url: str | None
    author: str | None
    attribution_text: str | None
    reason: str


def _mw_value(x: Any) -> str | None:
    """
    MediaWiki `extmetadata` fields look like:
      {"value": "...", "source": "...", "hidden": ""}
    """
    if isinstance(x, dict):
        v = x.get("value")
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _normalize_license_id(short_name: str | None, license_code: str | None) -> str:
    """
    Convert Commons metadata into our canonical license IDs.
    Be conservative: if we can't confidently map it, return UNKNOWN.
    """
    txt = (short_name or license_code or "").strip()
    t = txt.lower()

    # Reject non-redistributable / problematic CC immediately
    if "nc" in t or "noncommercial" in t or "nd" in t or "noderivatives" in t:
        return "UNKNOWN"

    # CC0
    if "cc0" in t:
        return "CC0-1.0"

    # Public domain
    if "public domain" in t or t.startswith("pd") or "cc-pd" in t:
        return "PUBLIC_DOMAIN"

    # CC BY-SA
    if "cc by-sa" in t or "attribution-sharealike" in t:
        if "4.0" in t:
            return "CC-BY-SA-4.0"
        if "3.0" in t:
            return "CC-BY-SA-3.0"
        return "UNKNOWN"

    # CC BY
    if "cc by" in t or "attribution" in t:
        if "4.0" in t:
            return "CC-BY-4.0"
        if "3.0" in t:
            return "CC-BY-3.0"
        if "2.0" in t:
            return "CC-BY-2.0"
        return "UNKNOWN"

    return "UNKNOWN"


def _commons_title_from_url(source_page_url: str) -> str | None:
    """
    Extract a MediaWiki title from a Commons file page URL.
    Expected forms:
      https://commons.wikimedia.org/wiki/File:Something.jpg
      https://commons.wikimedia.org/wiki/File:Something.jpg?...
    """
    u = urlparse(source_page_url)
    if u.netloc.lower() not in {"commons.wikimedia.org"}:
        return None
    path = unquote(u.path or "")
    if not path.startswith("/wiki/"):
        return None
    title = path[len("/wiki/") :]
    if not title.startswith("File:"):
        return None
    return title


def fetch_commons_license_info(*, source_page_url: str, client: httpx.Client) -> CommonsLicenseInfo:
    """
    Uses the MediaWiki API to fetch license + attribution metadata for a Commons file page.
    """
    title = _commons_title_from_url(source_page_url)
    if not title:
        return CommonsLicenseInfo(
            license_id="UNKNOWN",
            license_url=None,
            author=None,
            attribution_text=None,
            reason="Not a Wikimedia Commons file page URL.",
        )

    api = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
    }
    r = client.get(api, params=params)
    r.raise_for_status()
    data = r.json()

    pages = (data.get("query") or {}).get("pages") or []
    if not pages or not isinstance(pages, list):
        return CommonsLicenseInfo(
            license_id="UNKNOWN",
            license_url=None,
            author=None,
            attribution_text=None,
            reason="MediaWiki API returned no pages.",
        )

    page0 = pages[0] if isinstance(pages[0], dict) else {}
    imageinfo = (page0.get("imageinfo") or [])
    if not imageinfo or not isinstance(imageinfo, list) or not isinstance(imageinfo[0], dict):
        return CommonsLicenseInfo(
            license_id="UNKNOWN",
            license_url=None,
            author=None,
            attribution_text=None,
            reason="MediaWiki API returned no imageinfo for file.",
        )

    ii = imageinfo[0]
    ext = ii.get("extmetadata") or {}
    if not isinstance(ext, dict):
        ext = {}

    short = _mw_value(ext.get("LicenseShortName"))
    code = _mw_value(ext.get("License"))
    license_id = _normalize_license_id(short, code)

    license_url = _mw_value(ext.get("LicenseUrl"))
    author = _mw_value(ext.get("Artist"))
    credit = _mw_value(ext.get("Credit"))
    obj_name = _mw_value(ext.get("ObjectName"))

    # Attribution text: keep it simple and human-readable.
    # Note: Commons fields may contain HTML; downstream can sanitize if needed.
    bits: list[str] = []
    if obj_name:
        bits.append(obj_name)
    if author:
        bits.append(f"Author: {author}")
    if credit:
        bits.append(f"Credit: {credit}")
    bits.append(f"Source: {source_page_url}")
    if license_url:
        bits.append(f"License: {license_url}")
    elif short:
        bits.append(f"License: {short}")

    attribution_text = " | ".join(bits) if bits else None

    if license_id == "UNKNOWN":
        return CommonsLicenseInfo(
            license_id="UNKNOWN",
            license_url=license_url,
            author=author,
            attribution_text=attribution_text,
            reason=f"Could not confidently map Commons license (LicenseShortName={short!r}, License={code!r}).",
        )

    return CommonsLicenseInfo(
        license_id=license_id,
        license_url=license_url,
        author=author,
        attribution_text=attribution_text,
        reason="License extracted from Wikimedia Commons via MediaWiki API.",
    )


