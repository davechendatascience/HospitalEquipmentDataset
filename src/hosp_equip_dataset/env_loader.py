from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


_KEY_VALUE_RE = re.compile(r"^\s*([A-Z0-9_]+)\s*=\s*(.+?)\s*$")
_CSE_CX_RE = re.compile(r"[?&]cx=([a-zA-Z0-9:_-]+)")


@dataclass(frozen=True)
class GoogleSecrets:
    api_key: str | None
    cse_id: str | None


def _iter_lines(path: Path) -> Iterable[str]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line.rstrip("\n")


def load_google_secrets(
    *,
    env_file: str | Path | None = None,
    allow_os_env: bool = True,
) -> GoogleSecrets:
    """
    Loads GOOGLE_API_KEY and GOOGLE_CSE_ID from:
    - OS environment (optional)
    - an env-like file with KEY=VALUE lines (optional)
    - a google PSE embed snippet containing `cx=...` (optional)

    This is intentionally permissive because users often paste the PSE HTML snippet
    (which includes cx=...) into a local file (as in `google_info`).
    """
    api_key = os.environ.get("GOOGLE_API_KEY") if allow_os_env else None
    cse_id = os.environ.get("GOOGLE_CSE_ID") if allow_os_env else None

    if env_file is None:
        return GoogleSecrets(api_key=api_key, cse_id=cse_id)

    p = Path(env_file)
    if not p.exists():
        raise FileNotFoundError(str(p))

    for line in _iter_lines(p):
        # Parse KEY=VALUE lines (optionally quoted)
        m = _KEY_VALUE_RE.match(line)
        if m:
            k, v = m.group(1), m.group(2).strip().strip('"').strip("'")
            if k == "GOOGLE_API_KEY" and not api_key:
                api_key = v
            elif k in {"GOOGLE_CSE_ID", "GOOGLE_CX", "CSE_ID"} and not cse_id:
                cse_id = v
            continue

        # Parse `cx=...` from HTML/script snippet
        if not cse_id:
            cxm = _CSE_CX_RE.search(line)
            if cxm:
                cse_id = cxm.group(1)

    return GoogleSecrets(api_key=api_key, cse_id=cse_id)


