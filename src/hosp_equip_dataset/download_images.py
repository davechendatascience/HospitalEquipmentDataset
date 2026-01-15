from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import httpx


@dataclass(frozen=True)
class DownloadedImage:
    image_id: str
    class_id: str
    query: str
    image_url: str
    source_page_url: str | None
    retrieved_at: str | None

    local_path: str
    sha256: str
    bytes: int
    content_type: str | None

    downloaded_at: str


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _safe_ext(content_type: str | None, url: str) -> str:
    if content_type:
        ext = mimetypes.guess_extension(content_type.split(";")[0].strip())
        if ext:
            return ext
    # fallback to URL path ext
    path = urlparse(url).path
    if "." in path:
        ext2 = "." + path.rsplit(".", 1)[-1].lower()
        if 1 < len(ext2) <= 6:
            return ext2
    return ".img"


def download_one(
    *,
    client: httpx.Client,
    url: str,
    out_dir: Path,
    class_id: str,
    min_interval_s: float,
    state: dict[str, Any],
) -> tuple[Path, str, int, str | None]:
    """
    Downloads a single URL, returns (path, sha256, bytes, content_type).

    - Throttles per-process with min_interval_s
    - Streams to disk
    """
    now = time.monotonic()
    last_t = float(state.get("last_t", 0.0))
    if min_interval_s > 0 and now - last_t < min_interval_s:
        time.sleep(min_interval_s - (now - last_t))
    state["last_t"] = time.monotonic()

    r = client.get(url, follow_redirects=True)
    r.raise_for_status()

    content_type = r.headers.get("content-type")
    if content_type:
        # Reject common failure mode: HTML error/landing pages saved as ".html" and treated as images later.
        if not content_type.lower().startswith("image/"):
            raise ValueError(f"Non-image content-type: {content_type}")
    ext = _safe_ext(content_type, url)

    out_dir.mkdir(parents=True, exist_ok=True)

    h = hashlib.sha256()
    tmp_path = out_dir / f"tmp_{os.getpid()}_{int(time.time() * 1000)}{ext}"
    size = 0
    with tmp_path.open("wb") as f:
        for chunk in r.iter_bytes():
            if not chunk:
                continue
            h.update(chunk)
            f.write(chunk)
            size += len(chunk)
    sha = h.hexdigest()
    final_path = out_dir / class_id / f"{sha}{ext}"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.replace(final_path)
    return final_path, sha, size, content_type


def download_candidates(
    *,
    candidates_jsonl: str | Path,
    out_images_dir: str | Path,
    out_manifest_jsonl: str | Path,
    resume: bool = True,
    max_images: int | None = None,
    min_interval_s: float = 0.5,
    timeout_s: float = 30.0,
) -> None:
    """
    Stage 02: download images for internal research.

    - Reads candidates JSONL produced by `01_collect_candidates.py`
    - Downloads images to `out_images_dir/{class_id}/{sha256}.{ext}`
    - Writes a downloads manifest JSONL with provenance + hashes

    This does NOT enforce licensing (internal research mode), but keeps provenance.
    """
    out_images_dir = Path(out_images_dir)
    out_manifest_jsonl = Path(out_manifest_jsonl)
    out_manifest_jsonl.parent.mkdir(parents=True, exist_ok=True)

    seen_urls: set[str] = set()
    if resume and out_manifest_jsonl.exists():
        for row in iter_jsonl(out_manifest_jsonl):
            u = row.get("image_url")
            if isinstance(u, str):
                seen_urls.add(u)

    headers = {
        "User-Agent": "HospitalEquipmentDataset/0.1 (internal research; contact: local)",
        "Accept": "image/*,*/*;q=0.8",
    }
    client = httpx.Client(timeout=timeout_s, headers=headers)
    state: dict[str, Any] = {}

    written = 0
    with out_manifest_jsonl.open("a" if resume else "w", encoding="utf-8") as mf:
        for row in iter_jsonl(candidates_jsonl):
            if max_images is not None and written >= max_images:
                break

            image_url = row.get("image_url")
            class_id = row.get("class_id")
            query = row.get("query") or ""
            source_page_url = row.get("source_page_url")
            retrieved_at = row.get("retrieved_at")

            if not (isinstance(image_url, str) and isinstance(class_id, str)):
                continue
            if not (image_url.startswith("http://") or image_url.startswith("https://")):
                continue
            if resume and image_url in seen_urls:
                continue

            try:
                local_path, sha, size, content_type = download_one(
                    client=client,
                    url=image_url,
                    out_dir=out_images_dir,
                    class_id=class_id,
                    min_interval_s=min_interval_s,
                    state=state,
                )
                rec = {
                    "image_id": sha,
                    "class_id": class_id,
                    "query": query,
                    "image_url": image_url,
                    "source_page_url": source_page_url if isinstance(source_page_url, str) else None,
                    "retrieved_at": retrieved_at if isinstance(retrieved_at, str) else None,
                    "local_path": str(local_path),
                    "sha256": sha,
                    "bytes": size,
                    "content_type": content_type,
                    "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
                seen_urls.add(image_url)
            except Exception as e:
                err = {
                    "image_url": image_url,
                    "class_id": class_id,
                    "error": repr(e),
                    "failed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                mf.write(json.dumps(err, ensure_ascii=False) + "\n")
                seen_urls.add(image_url)

    client.close()


