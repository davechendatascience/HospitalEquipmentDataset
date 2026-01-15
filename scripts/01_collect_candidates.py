from __future__ import annotations

import argparse
import json
from pathlib import Path

from hosp_equip_dataset.config import load_yaml
from hosp_equip_dataset.env_loader import load_google_secrets
from hosp_equip_dataset.google_cse import GoogleCSEClient
from hosp_equip_dataset.ward_items import iter_queries_for_class, load_classes_from_markdown


def _infer_page_start(obj: dict) -> int | None:
    ps = obj.get("page_start")
    if isinstance(ps, int) and ps >= 1:
        return ps
    # Backward compatibility with older manifests that didn't include page_start.
    r = obj.get("rank")
    if isinstance(r, int) and r >= 1:
        return ((r - 1) // 10) * 10 + 1
    return None


def _load_seen_pages(path: Path) -> set[tuple[str, str, int]]:
    """
    Reads an existing candidates JSONL and returns the set of (class_id, query, page_start)
    already written. This lets us resume safely after rate limits or crashes.
    """
    if not path.exists():
        return set()
    seen: set[tuple[str, str, int]] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = obj.get("class_id")
                q = obj.get("query")
                ps = _infer_page_start(obj)
                if isinstance(cid, str) and isinstance(q, str) and isinstance(ps, int):
                    seen.add((cid, q, ps))
            except Exception:
                continue
    return seen


def _load_sites_from_sources_config(path: str) -> list[str]:
    """
    Loads all allowed_domains from configs/sources.yaml.

    We keep this centralized so the domain allowlist is editable without code changes.
    """
    cfg = load_yaml(path)
    sources = cfg.get("sources") or []
    sites: list[str] = []
    for s in sources:
        if not isinstance(s, dict):
            continue
        if s.get("enabled") is False:
            continue
        domains = s.get("allowed_domains") or []
        if isinstance(domains, list):
            for d in domains:
                if isinstance(d, str) and d.strip():
                    sites.append(d.strip())
    # de-dup while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for d in sites:
        if d in seen:
            continue
        seen.add(d)
        out.append(d)
    return out


def main() -> int:
    """
    What this script does:
    - Reads equipment classes from `hospitalWardItems.md`
    - Generates multiple Google queries per class from `configs/query_templates.yaml`
    - Calls Google Custom Search JSON API (image search) to collect *candidates*
    - Writes candidates to a JSONL manifest (no downloading yet)
    """
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--env-file",
        type=str,
        default="google_info",
        help="File containing GOOGLE_API_KEY / GOOGLE_CSE_ID or a PSE embed snippet with cx=...",
    )
    ap.add_argument(
        "--items-md",
        type=str,
        default="hospitalWardItems.md",
        help="Markdown file listing equipment items (formatted as headings + bullet items).",
    )
    ap.add_argument(
        "--query-templates",
        type=str,
        default="configs/query_templates.yaml",
        help="YAML config containing query templates, context terms, and negative terms.",
    )
    ap.add_argument(
        "--sources-config",
        type=str,
        default="configs/sources.yaml",
        help="YAML config containing allowed domains (used when --use-sources-config is set).",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="data/manifests/candidates.jsonl",
        help="Output JSONL path.",
    )
    ap.add_argument("--per-query", type=int, default=10, help="Number of results per query (<=10).")
    ap.add_argument(
        "--max-results-per-query",
        type=int,
        default=10,
        help="Max results to fetch per query (1..100). Implemented as multiple API pages of 10.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Append to --out and skip (class_id, query) pairs already present (recommended).",
    )
    ap.add_argument(
        "--min-interval-s",
        type=float,
        default=0.75,
        help="Minimum delay between API requests to avoid 429 rate limits.",
    )
    ap.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retries on 429/5xx with exponential backoff.",
    )
    ap.add_argument(
        "--rights",
        type=str,
        default=None,
        help="Optional Google 'rights' filter (best-effort hint only), e.g. cc_publicdomain.",
    )
    ap.add_argument(
        "--site",
        type=str,
        default="commons.wikimedia.org",
        help="Optional site restriction (adds `site:...` to queries).",
    )
    ap.add_argument(
        "--sites",
        type=str,
        default=None,
        help="Comma-separated list of sites. If set, overrides --site. Example: commons.wikimedia.org,en.wikipedia.org",
    )
    ap.add_argument(
        "--use-sources-config",
        action="store_true",
        help="Use domains from --sources-config (overrides --site/--sites).",
    )
    ap.add_argument(
        "--no-site-restriction",
        action="store_true",
        help="Do not add any `site:` constraints (broadest web search). Overrides --site/--sites/--use-sources-config.",
    )
    ap.add_argument(
        "--exclude-sites",
        type=str,
        default=None,
        help="Comma-separated list of sites to exclude (applied after any site selection).",
    )
    args = ap.parse_args()

    secrets = load_google_secrets(env_file=args.env_file)
    if not secrets.api_key:
        raise SystemExit(
            "Missing GOOGLE_API_KEY. Put it in your OS env or add a line like "
            "`GOOGLE_API_KEY=...` to your env file."
        )
    if not secrets.cse_id:
        raise SystemExit(
            "Missing GOOGLE_CSE_ID (cx). Put it in your OS env or in your env file, "
            "or ensure your env file contains the PSE embed snippet with `cx=...`."
        )

    qt = load_yaml(args.query_templates)
    templates = qt.get("templates") or []
    context_terms = qt.get("context_terms") or []
    negative_terms = qt.get("negative_terms") or []

    if not templates or not context_terms:
        raise SystemExit("query_templates.yaml must include non-empty `templates` and `context_terms`.")

    classes = load_classes_from_markdown(args.items_md)
    if not classes:
        raise SystemExit(f"No classes parsed from {args.items_md}.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    client = GoogleCSEClient(
        api_key=secrets.api_key,
        cse_id=secrets.cse_id,
        min_interval_s=args.min_interval_s,
        max_retries=args.max_retries,
    )
    written = 0

    seen_pages: set[tuple[str, str, int]] = set()
    mode = "w"
    if args.resume:
        seen_pages = _load_seen_pages(out_path)
        mode = "a"

    max_results = min(max(int(args.max_results_per_query), 1), 100)
    page_starts = list(range(1, max_results + 1, 10))
    sites: list[str] = []
    if not args.no_site_restriction:
        if args.use_sources_config:
            sites = _load_sites_from_sources_config(args.sources_config)
        else:
            if args.sites:
                sites = [s.strip() for s in args.sites.split(",") if s.strip()]
            elif args.site:
                sites = [args.site]
    if args.exclude_sites:
        excluded = {s.strip() for s in args.exclude_sites.split(",") if s.strip()}
        sites = [s for s in sites if s not in excluded]

    with out_path.open(mode, encoding="utf-8") as f:
        for c in classes:
            queries = iter_queries_for_class(
                name=c.name,
                templates=templates,
                context_terms=context_terms,
                negative_terms=negative_terms,
            )
            if sites:
                expanded: list[str] = []
                for q in queries:
                    for s in sites:
                        expanded.append(f"{q} site:{s}")
                queries = expanded

            for q in queries:
                for start in page_starts:
                    if args.resume and (c.class_id, q, start) in seen_pages:
                        continue
                    candidates = client.search_images(
                        query=q,
                        class_id=c.class_id,
                        start=start,
                        num=min(max(args.per_query, 1), 10),
                        rights=args.rights,
                    )
                    for cand in candidates:
                        f.write(json.dumps(cand.model_dump(mode="json"), ensure_ascii=False) + "\n")
                        written += 1
                    if args.resume:
                        seen_pages.add((c.class_id, q, start))

    client.close()
    print(f"Wrote {written} candidates to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


