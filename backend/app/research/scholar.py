"""Optional keyless metadata requests. Keep the local library useful during outages."""

import logging
import re
import threading
import time
from concurrent.futures import Future
from urllib.parse import quote

import httpx
from fastapi import HTTPException

from ..translate.client import _retry_after

GRAPH = "https://api.semanticscholar.org/graph/v1/paper/"
RECOMMEND = "https://api.semanticscholar.org/recommendations/v1/papers/forpaper/"
PAPER_ID = re.compile(r"[a-fA-F0-9]{40}")
COLLECTIONS = ("related", "citations", "candidates")


class _HideSearchTerms(logging.Filter):
    """HTTPX logs request URLs at INFO, including the confirmed title."""

    def filter(self, record):
        if isinstance(record.args, tuple) and any(
            isinstance(v, httpx.URL) and v.host == "api.semanticscholar.org"
            for v in record.args
        ):
            record.args = tuple(
                "Semantic Scholar" if isinstance(v, httpx.URL) else v
                for v in record.args
            )
        return True


logging.getLogger("httpx").addFilter(_HideSearchTerms())


def papers(items):
    if not isinstance(items, list):
        raise ValueError("Malformed paper collection")
    unique = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        pid = item.get("paperId")
        year = item.get("year")
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(pid, str)
            or not PAPER_ID.fullmatch(pid)
        ):
            continue
        unique.setdefault(
            pid,
            dict(
                title=title.strip()[:500],
                paperId=pid,
                year=year if type(year) is int else None,
            ),
        )
    if items and not unique:
        raise ValueError("No usable paper records")
    return list(unique.values())


def identifier(meta):
    if meta["doi"]:
        return "DOI:" + meta["doi"]
    if meta["arxiv"]:
        return re.sub(r"v\d+$", "", "ARXIV:" + meta["arxiv"])
    return None


def _matches(record, key):
    """If the service supplies an identifier, reject a contradictory response."""
    external = record.get("externalIds") or {}
    field, _, value = key.partition(":")
    actual = external.get({"DOI": "DOI", "ARXIV": "ArXiv"}.get(field))
    if not actual:
        return True
    if field == "ARXIV":
        actual = re.sub(r"v\d+$", "", actual)
    return actual.casefold() == value.casefold()


class Scholar:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending = {}
        self.retry_at = 0

    def run(self, key, load):
        """Share only concurrent requests for the same authorized document and version."""
        with self.lock:
            flight = self.pending.get(key)
            if not flight:
                flight = self.pending[key] = Future()
                owner = True
            else:
                owner = False
        if not owner:
            return flight.result()
        try:
            result = load()
            flight.set_result(result)
            return result
        except BaseException as exc:
            flight.set_exception(exc)
            raise
        finally:
            with self.lock:
                self.pending.pop(key, None)

    def fetch(self, meta, cached, check, *, candidate=None, offset=None):
        """Update individual collections only after a complete, usable response."""
        now = time.time()
        query = candidate or identifier(meta)
        if offset is not None:
            query = cached.get("query_key")
            if (
                not query
                or offset != cached.get("next_cursor")
                or not cached.get("paper")
            ):
                raise HTTPException(409, "다음 인용 목록을 다시 확인하세요")
        query_key = query or meta["title"]
        chosen = (
            next(
                (
                    p
                    for p in cached.get("candidates", [])
                    if p.get("paperId") == candidate
                ),
                None,
            )
            if candidate
            else None
        )
        if cached.get("query_key") != query_key:
            cached = {}
        result = {
            **cached,
            "provider": "Semantic Scholar",
            "query_key": query_key,
            "attempted": now,
        }
        timestamps = dict(cached.get("collection_times", {}))
        if cached.get("fetched"):
            for name in COLLECTIONS:
                if name in cached:
                    timestamps.setdefault(name, cached["fetched"])
        result["collection_times"] = timestamps
        stale = set(cached.get("stale", []))
        failed = {}
        updated = set()
        retry = max(self.retry_at, cached.get("retry_at", 0))
        if retry > now:
            return dict(
                result,
                status="limited",
                retry_at=retry,
                expires=retry,
                stale=[field for field in COLLECTIONS if field in result],
            )

        def get(url, **params):
            if self.retry_at > time.time():
                return None
            check()
            response = httpx.get(
                url, params=params, timeout=8, follow_redirects=False, trust_env=False
            )
            if response.status_code == 429:
                pause = _retry_after(dict(response.headers))
                with self.lock:
                    self.retry_at = max(
                        self.retry_at,
                        time.time() + max(1, pause if pause is not None else 60),
                    )
            response.raise_for_status()
            return response.json()

        def failure(field, exc):
            status = (
                exc.response.status_code
                if isinstance(exc, httpx.HTTPStatusError)
                else None
            )
            failed[field] = (
                "limited"
                if status == 429
                else "not_found"
                if status == 404
                else "failed"
            )
            if field in COLLECTIONS and field in cached:
                stale.add(field)

        def update(field, items):
            result[field] = papers(items)
            timestamps[field] = now
            updated.add(field)
            stale.discard(field)

        problems = (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError)
        if query is None:
            try:
                update(
                    "candidates",
                    get(
                        GRAPH + "search",
                        query=meta["title"],
                        fields="title,year",
                        limit=5,
                    )["data"],
                )
            except problems as exc:
                failure("candidates", exc)
        else:
            try:
                if candidate:
                    if not chosen:
                        raise HTTPException(422, "목록에 있는 논문을 선택하세요")
                    record = chosen
                elif offset is not None:
                    record = cached["paper"]
                else:
                    record = get(
                        GRAPH + quote(query, safe=":"), fields="title,year,externalIds"
                    )
                    if not _matches(record, query):
                        raise ValueError("Paper identifier mismatch")
                    record = papers([record])[0]
                    if (
                        cached.get("paper")
                        and record["paperId"] != cached["paper"]["paperId"]
                    ):
                        raise ValueError("Resolved paper changed unexpectedly")
                pid = record["paperId"]
                if not PAPER_ID.fullmatch(pid):
                    raise ValueError("Malformed paper ID")
                result["paper"] = record
            except problems as exc:
                failure("paper", exc)
                stale.update(k for k in COLLECTIONS if k in cached)
            else:
                if offset is None:
                    try:
                        data = get(RECOMMEND + pid, fields="title,year", limit=10)
                        update("related", data["recommendedPapers"])
                    except problems as exc:
                        failure("related", exc)
                if self.retry_at <= time.time():
                    try:
                        resp = get(
                            GRAPH + pid + "/citations",
                            fields="title,year",
                            limit=20,
                            offset=offset or 0,
                        )
                        rows = papers([r["citingPaper"] for r in resp["data"]])
                        previous = (
                            cached.get("citations", []) if offset is not None else []
                        )
                        update("citations", previous + rows)
                        following = resp.get("next")
                        result["next_cursor"] = (
                            following
                            if type(following) is int and following > (offset or 0)
                            else None
                        )
                    except problems as exc:
                        failure("citations", exc)
                elif "citations" in cached:
                    stale.add("citations")
        if self.retry_at > now:
            result.update(
                status="limited", retry_at=self.retry_at, expires=self.retry_at
            )
        elif failed or stale:
            result.update(
                status="partial" if updated else failed.get("paper", "failed"),
                expires=now + 60,
            )
            result.pop("retry_at", None)
        else:
            result.update(status="success", expires=now + 86400)
            result.pop("retry_at", None)
        if updated:
            result["fetched"] = now
        result["stale"] = sorted(stale)
        result["failures"] = failed
        return result
