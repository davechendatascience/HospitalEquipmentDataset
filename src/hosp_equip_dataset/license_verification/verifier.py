from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from .commons import fetch_commons_license_info
from ..schemas import LicenseDecision


@dataclass(frozen=True)
class LicensePolicy:
    allow_license_ids: set[str]


class LicenseVerifier:
    """
    Pluggable license verifier.

    Design:
    - This class does not "trust" Google labels.
    - It fetches the source page and uses domain-specific strategies.
    - For now, this is a stub that enforces a conservative default: reject unknown.
    """

    def __init__(self, *, policy: LicensePolicy, timeout_s: float = 30.0) -> None:
        self.policy = policy
        self._client = httpx.Client(timeout=timeout_s, follow_redirects=True)

    def verify(self, *, source_page_url: str) -> LicenseDecision:
        domain = urlparse(source_page_url).netloc.lower()

        # Wikimedia Commons (best ROI: clear licensing metadata)
        if domain == "commons.wikimedia.org":
            info = fetch_commons_license_info(source_page_url=source_page_url, client=self._client)
            if info.license_id in self.policy.allow_license_ids:
                return LicenseDecision(
                    status="allow",
                    license_id=info.license_id,
                    reason=info.reason,
                    attribution_text=info.attribution_text,
                    author=info.author,
                    license_url=info.license_url,
                )
            return LicenseDecision(
                status="reject",
                license_id=info.license_id,
                reason=f"{info.reason} (not in allowlist)",
                attribution_text=info.attribution_text,
                author=info.author,
                license_url=info.license_url,
            )

        # Conservative default: reject unless proven allowlisted.
        return LicenseDecision(status="reject", license_id="UNKNOWN", reason=f"Unsupported domain={domain}.")

    def close(self) -> None:
        self._client.close()


