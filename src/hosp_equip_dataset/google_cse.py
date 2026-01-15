from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode

import httpx

from .schemas import CandidateImage


class GoogleCSEClient:
    """
    Thin client for Google Custom Search JSON API.

    Notes:
    - This is intended for Google Programmable Search Engine (PSE) + Custom Search JSON API.
    - We treat any Google-side "rights" filter only as a hint; licensing is verified separately.
    """

    def __init__(
        self,
        api_key: str | None = None,
        cse_id: str | None = None,
        timeout_s: float = 30.0,
        min_interval_s: float = 0.7,
        max_retries: int = 5,
    ) -> None:
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        self.cse_id = cse_id or os.environ.get("GOOGLE_CSE_ID")
        if not self.api_key or not self.cse_id:
            raise ValueError("Missing GOOGLE_API_KEY and/or GOOGLE_CSE_ID.")
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.max_retries = max(0, int(max_retries))
        self._last_request_t = 0.0
        self._client = httpx.Client(timeout=timeout_s)

    def _throttle(self) -> None:
        """
        Simple client-side rate limiting.

        Why: Custom Search has a per-minute per-user cap; when we fan out many queries we can
        easily burst above the limit.
        """
        if self.min_interval_s <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_t
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)
        self._last_request_t = time.monotonic()

    def search_images(
        self,
        *,
        query: str,
        class_id: str,
        start: int = 1,
        num: int = 10,
        rights: str | None = None,
        safe: str = "active",
    ) -> list[CandidateImage]:
        """
        Returns candidate image results.

        Parameters:
        - start: 1-based start index (API uses 1, 11, 21, ...)
        - num: number of results (typically max 10 per call)
        - rights: e.g., 'cc_publicdomain' (API-specific); treat as best-effort hint only
        """
        params: dict[str, Any] = {
            "key": self.api_key,
            "cx": self.cse_id,
            "q": query,
            "searchType": "image",
            "start": start,
            "num": num,
            "safe": safe,
        }
        if rights:
            params["rights"] = rights

        url = "https://www.googleapis.com/customsearch/v1"
        safe_params = dict(params)
        safe_params["key"] = "***REDACTED***"
        safe_url = f"{url}?{urlencode(safe_params)}"

        last_error: RuntimeError | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            r = self._client.get(url, params=params)
            if r.status_code < 400:
                payload = r.json()
                break

            # Retry on rate limiting and transient server errors.
            if r.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                retry_after = r.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    sleep_s = float(retry_after)
                else:
                    # Exponential backoff with a cap
                    sleep_s = min(60.0, 2.0**attempt)
                time.sleep(sleep_s)
                continue

            # Final failure: surface structured JSON (if present)
            try:
                details2: Any = r.json()
            except Exception:
                details2 = {"raw": r.text[:2000]}

            hint = ""
            if r.status_code == 403:
                hint = (
                    "Most common causes:\n"
                    "- Custom Search API is not enabled for the Google Cloud project that owns this API key\n"
                    "- API key restrictions block this request (HTTP referrer restriction, wrong IP restriction, or API restrictions)\n"
                    "- Billing/quota issues on the project\n"
                )
            elif r.status_code == 429:
                hint = (
                    "You hit a rate limit. Fix by:\n"
                    "- increasing --min-interval-s in the script (slower requests)\n"
                    "- reducing queries per run (fewer classes/queries)\n"
                    "- requesting higher quota in Google Cloud Console\n"
                )

            last_error = RuntimeError(
                "Google Custom Search API request failed.\n"
                f"- status: {r.status_code}\n"
                f"- request: {safe_url}\n"
                f"- response: {details2}\n"
                f"{hint}"
            )
            break

        if last_error is not None:
            raise last_error
        items = payload.get("items") or []

        retrieved_at = datetime.now(timezone.utc).isoformat()
        out: list[CandidateImage] = []
        for idx, item in enumerate(items, start=1):
            link = item.get("link")  # direct image URL
            image = item.get("image") or {}
            context_link = image.get("contextLink")  # hosting page
            if not link or not context_link:
                continue
            # Google occasionally returns non-http schemes (e.g. x-raw-image:///) which are not
            # fetchable and will fail HttpUrl validation. Skip them early.
            if not (isinstance(link, str) and (link.startswith("http://") or link.startswith("https://"))):
                continue
            if not (
                isinstance(context_link, str)
                and (context_link.startswith("http://") or context_link.startswith("https://"))
            ):
                continue
            out.append(
                CandidateImage(
                    class_id=class_id,
                    query=query,
                    rank=(start - 1) + idx,
                    page_start=start,
                    image_url=link,
                    source_page_url=context_link,
                    retrieved_at=retrieved_at,
                )
            )
        return out

    def close(self) -> None:
        self._client.close()


