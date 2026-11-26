"""Polite document fetcher.

Honours robots.txt, sends at most one request per host at a time with a pause between them,
and identifies itself with a fixed generic name. A refusal is recorded and not retried under
another identity.
"""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
import urllib.robotparser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from specsearch.ingest.corpus import doc_id_for
from specsearch.schemas import FetchRecord

USER_AGENT = "specsearch-research/0.1"
RAW_DIR = Path("data/raw")
MAX_BYTES = 25_000_000
REFUSALS_BEFORE_STOP = 3
_REFUSED = {401, 403, 429, 503}


def _ascii_url(url: str) -> str:
    p = urlsplit(url.strip())
    return urlunsplit((p.scheme, p.netloc, quote(p.path, safe="/%:@()+,;=~*'!$&"), p.query, ""))


def _get(url: str, timeout: float) -> tuple[int, str, bytes]:
    req = urllib.request.Request(_ascii_url(url), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read(MAX_BYTES + 1)


def _robots(scheme: str, host: str, timeout: float) -> urllib.robotparser.RobotFileParser | None:
    """Parsed robots.txt; allow-all when the host has none; None when access is refused."""
    rp = urllib.robotparser.RobotFileParser()
    try:
        _, _, body = _get(f"{scheme}://{host}/robots.txt", timeout)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return None
        rp.parse([])
        return rp
    except Exception:
        rp.parse([])
        return rp
    rp.parse(body.decode("utf-8", "replace").splitlines())
    return rp


def _fetch_host(host: str, urls: list[str], delay: float, timeout: float) -> list[FetchRecord]:
    out: list[FetchRecord] = []
    refusals = 0
    rp = _robots(urlsplit(urls[0]).scheme, host, timeout)
    for url in urls:
        doc_id = doc_id_for(url)
        base = {"doc_id": doc_id, "url": url}
        target = RAW_DIR / doc_id / "doc"
        if target.exists():
            body = target.read_bytes()
            out.append(
                FetchRecord(
                    **base,
                    outcome="ok",
                    status=200,
                    detail="cached",
                    n_bytes=len(body),
                    content_type="application/pdf" if body[:5] == b"%PDF-" else "text/html",
                    sha256=hashlib.sha256(body).hexdigest(),
                )  # fmt: skip
            )
            continue
        if refusals >= REFUSALS_BEFORE_STOP:
            out.append(FetchRecord(**base, outcome="host_refused"))
            continue
        if rp is None or not rp.can_fetch(USER_AGENT, _ascii_url(url)):
            out.append(FetchRecord(**base, outcome="robots_disallowed"))
            continue
        time.sleep(delay)
        try:
            status, ctype, body = _get(url, timeout)
        except urllib.error.HTTPError as e:
            refusals = refusals + 1 if e.code in _REFUSED else 0
            out.append(FetchRecord(**base, outcome="http_error", status=e.code))
            continue
        except Exception as e:
            refusals += 1  # timeouts and resets usually mean the host is dropping us
            out.append(
                FetchRecord(**base, outcome="error", detail=f"{type(e).__name__}: {e}"[:160])
            )
            continue
        refusals = 0
        if len(body) > MAX_BYTES:
            out.append(FetchRecord(**base, outcome="too_large", status=status))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        # trust the bytes over the header: error pages are often served as 200
        kind = "application/pdf" if body[:5] == b"%PDF-" else ctype.split(";")[0].strip()
        out.append(
            FetchRecord(
                **base,
                outcome="ok",
                status=status,
                content_type=kind,
                n_bytes=len(body),
                sha256=hashlib.sha256(body).hexdigest(),
            )  # fmt: skip
        )
    return out


def fetch_all(urls: list[str], delay: float = 1.0, timeout: float = 30.0) -> list[FetchRecord]:
    by_host: dict[str, list[str]] = defaultdict(list)
    for url in dict.fromkeys(urls):
        by_host[urlsplit(url).netloc].append(url)
    with ThreadPoolExecutor(max_workers=max(1, len(by_host))) as pool:
        jobs = [pool.submit(_fetch_host, h, us, delay, timeout) for h, us in by_host.items()]
        return [rec for job in jobs for rec in job.result()]
