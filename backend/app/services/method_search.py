"""Web lookup for untaught answer methods (TinyFish Search primary, Firecrawl Search fallback).

When the AI answer check finds that a student solved a question with a valid method the course did not
teach, the teacher is shown a few web sources describing that method, so they can confirm it is a
recognised technique before deciding on bonus marks.

Privacy: only the question text and the method's name are sent. The student's answer, name and any
other personal data never leave the backend. Results are review evidence for the teacher, not proof
that the student's answer is correct (the AI's step-by-step check covers that).

Providers:
  1. TinyFish Search: GET https://api.search.tinyfish.ai?query=... (X-API-Key)
  2. Firecrawl Search fallback: POST https://api.firecrawl.dev/v2/search (Authorization: Bearer ...)
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from app.core.config import settings
from app.schemas.grading import MethodSource

logger = logging.getLogger(__name__)

MAX_SOURCES = 3
_QUESTION_CHARS = 160  # enough context to disambiguate the method; keeps the query short


class MethodSearchUnavailable(Exception):
    """The search provider could not be reached or rejected the request."""


def _normalize_sources(items: list[Any], *, default_site_from_url: bool = False) -> list[MethodSource]:
    """Normalize heterogeneous web-search items into up to MAX_SOURCES safe, deduplicated MethodSource records."""
    sources: list[MethodSource] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not url.startswith(("https://", "http://")) or not title or url in seen:
            continue
        seen.add(url)
        snippet = str(item.get("snippet") or item.get("description") or item.get("markdown") or "").strip()
        site_name = item.get("site_name")
        if not site_name and default_site_from_url:
            site_name = urlparse(url).hostname
        sources.append(
            MethodSource(
                title=title[:300],
                url=url[:1000],
                snippet=snippet[:500],
                site_name=(str(site_name)[:120] if site_name else None),
            )
        )
        if len(sources) >= MAX_SOURCES:
            break
    return sources


class MethodSearchClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        firecrawl_api_key: Optional[str] = None,
        firecrawl_url: Optional[str] = None,
        firecrawl_timeout: Optional[float] = None,
    ) -> None:
        if api_key is None and settings.TINYFISH_API_KEY is not None:
            api_key = settings.TINYFISH_API_KEY.get_secret_value()
        # Only pull FIRECRAWL_API_KEY from settings when constructed with default config (api_key is None).
        if firecrawl_api_key is None and api_key != "" and settings.FIRECRAWL_API_KEY is not None:
            firecrawl_api_key = settings.FIRECRAWL_API_KEY.get_secret_value()
        self.api_key = (api_key or "").strip() or None
        self.base_url = base_url or settings.TINYFISH_SEARCH_URL
        self.timeout = timeout or settings.TINYFISH_TIMEOUT_SECONDS
        self.firecrawl_api_key = (firecrawl_api_key or "").strip() or None
        self.firecrawl_url = firecrawl_url or settings.FIRECRAWL_SEARCH_URL
        self.firecrawl_timeout = firecrawl_timeout or settings.FIRECRAWL_TIMEOUT_SECONDS
        self._transport = transport

    @property
    def configured(self) -> bool:
        return self.api_key is not None or self.firecrawl_api_key is not None

    async def find_sources(self, method_name: str, question_text: str) -> list[MethodSource]:
        """Web pages describing ``method_name`` in the context of the question (may be empty).

        Tries TinyFish Search first and falls back to Firecrawl Search when TinyFish is unconfigured
        or fails. Raises MethodSearchUnavailable only if no configured provider succeeds.
        """
        if not self.configured:
            raise MethodSearchUnavailable("Web search API key is not configured (TinyFish / Firecrawl)")

        question = " ".join(question_text.split())[:_QUESTION_CHARS]
        query = f"{method_name.strip()} {question}".strip()

        last_error: Optional[MethodSearchUnavailable] = None
        if self.api_key is not None:
            try:
                return await self._search_tinyfish(query, method_name.strip())
            except MethodSearchUnavailable as exc:
                last_error = exc
                if self.firecrawl_api_key is None:
                    raise
                logger.info("TinyFish unavailable (%s); falling back to Firecrawl Search", exc)

        if self.firecrawl_api_key is not None:
            return await self._search_firecrawl(query)

        assert last_error is not None
        raise last_error

    async def _search_tinyfish(self, query: str, method_name: str) -> list[MethodSource]:
        params = {
            "query": query,
            "purpose": (
                f"Check whether '{method_name}' is a recognised, valid method for answering this "
                "academic question, using explanations from textbooks, universities or reference sites."
            ),
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
                response = await client.get(self.base_url, params=params, headers={"X-API-Key": self.api_key})
        except httpx.HTTPError as exc:
            logger.warning("TinyFish search failed: %s", type(exc).__name__)
            raise MethodSearchUnavailable("TinyFish search could not be reached") from exc
        if response.status_code != 200:
            logger.warning("TinyFish search returned HTTP %s", response.status_code)
            raise MethodSearchUnavailable(f"TinyFish search returned HTTP {response.status_code}")
        try:
            results = response.json().get("results") or []
        except (ValueError, AttributeError) as exc:
            raise MethodSearchUnavailable("TinyFish search returned an unexpected payload") from exc
        return _normalize_sources(results)

    async def _search_firecrawl(self, query: str) -> list[MethodSource]:
        payload = {"query": query, "limit": MAX_SOURCES}
        headers = {
            "Authorization": f"Bearer {self.firecrawl_api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.firecrawl_timeout, transport=self._transport) as client:
                response = await client.post(self.firecrawl_url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            logger.warning("Firecrawl search failed: %s", type(exc).__name__)
            raise MethodSearchUnavailable("Firecrawl search could not be reached") from exc
        if response.status_code != 200:
            logger.warning("Firecrawl search returned HTTP %s", response.status_code)
            raise MethodSearchUnavailable(f"Firecrawl search returned HTTP {response.status_code}")
        try:
            body = response.json()
            data = body.get("data")
            if isinstance(data, dict):
                items = data.get("web") or []
            elif isinstance(data, list):
                items = data
            else:
                items = body.get("results") or []
        except (ValueError, AttributeError) as exc:
            raise MethodSearchUnavailable("Firecrawl search returned an unexpected payload") from exc
        return _normalize_sources(items, default_site_from_url=True)
