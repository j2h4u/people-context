"""Bounded NeuralDeep embeddings for explicitly enabled fictional benchmarks."""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from array import array
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from typing import TypeVar
from urllib.parse import urlsplit

import httpx2

_Vector = TypeVar("_Vector")

_LOCK = threading.Lock()
_MODEL = "e5-large"
_MAX_RESPONSE = 2 * 1024 * 1024


class NeuralDeepError(RuntimeError):
    """A sanitized embedding failure."""


class NeuralDeepEmbeddingProvider:
    """OpenAI-compatible E5 embeddings with bounded remote work."""

    model_id = "neuraldeep/e5-large:1024:passage:query"
    dimension = 1024

    def __init__(
        self, endpoint: str, api_key: str | None = None, *, max_total_attempts: int = 1000, timeout: float = 600.0
    ) -> None:
        try:
            url = urlsplit(endpoint)
            port = url.port
        except ValueError:
            raise ValueError("invalid embedding endpoint") from None
        if (
            url.scheme != "https"
            or url.hostname != "api.neuraldeep.ru"
            or port not in (None, 443)
            or url.username
            or url.password
            or url.query
            or url.fragment
            or url.path.rstrip("/") != "/v1"
        ):
            raise ValueError("invalid embedding endpoint")
        self._url = endpoint.rstrip("/") + "/embeddings"
        self._key = api_key if api_key is not None else os.environ.get("NEURALDEEP_PRIMARY_KEY", "")
        if not self._key:
            raise ValueError("embedding key is missing")
        if not 1 <= max_total_attempts <= 1000:
            raise ValueError("invalid attempt budget")
        if not math.isfinite(timeout) or timeout <= 0 or timeout > 600:
            raise ValueError("invalid timeout")
        self._timeout = timeout
        self._max_total_attempts = max_total_attempts
        self.attempts = 0
        self.errors = 0
        self.input_bytes = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        return asyncio.run(self._run(texts, "passage: ", self._timeout, lambda vector: vector))

    def embed_packed(self, texts: list[str]) -> list[array[float]]:
        """Stage each returned batch in float32 under the same request deadline."""
        return asyncio.run(self._run(texts, "passage: ", self._timeout, self._pack))

    @staticmethod
    def _pack(vector: list[float]) -> array[float]:
        try:
            packed = array("f", vector)
        except (OverflowError, ValueError):
            raise NeuralDeepError("invalid_response") from None
        if packed.itemsize != 4 or any(
            not math.isfinite(value) or (value == 0 and original != 0)
            for value, original in zip(packed, vector, strict=True)
        ):
            raise NeuralDeepError("invalid_response")
        return packed

    def embed_query(self, text: str) -> list[float]:
        return asyncio.run(self._run([text], "query: ", min(self._timeout, 5.0), lambda vector: vector))[0]

    async def _run(
        self, texts: list[str], prefix: str, timeout: float, convert: Callable[[list[float]], _Vector]
    ) -> list[_Vector]:
        if any(len(text.encode("utf-8")) > 8192 for text in texts):
            raise NeuralDeepError("input_too_large")
        try:
            async with asyncio.timeout(timeout):
                while not _LOCK.acquire(blocking=False):
                    await asyncio.sleep(0.01)
                try:
                    async with httpx2.AsyncClient(trust_env=False, follow_redirects=False) as client:
                        result: list[_Vector] = []
                        for start in range(0, len(texts), 8):
                            batch = await self._batch(client, [prefix + text for text in texts[start : start + 8]])
                            result.extend(convert(vector) for vector in batch)
                        return result
                finally:
                    _LOCK.release()
        except (TimeoutError, httpx2.HTTPError):
            raise NeuralDeepError("provider_unavailable") from None

    async def _batch(self, client: httpx2.AsyncClient, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": _MODEL, "input": texts}, ensure_ascii=False).encode()
        for attempt in range(3):
            if self.attempts >= self._max_total_attempts:
                raise NeuralDeepError("budget_exceeded")
            size = sum(len(text.encode()) for text in texts)
            if self.input_bytes + size > 16 * 1024 * 1024:
                raise NeuralDeepError("budget_exceeded")
            self.attempts += 1
            self.input_bytes += size
            try:
                async with client.stream(
                    "POST",
                    self._url,
                    content=payload,
                    headers={
                        "Authorization": "Bearer " + self._key,
                        "Content-Type": "application/json",
                        "Accept-Encoding": "identity",
                    },
                ) as response:
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise NeuralDeepError("invalid_response")
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > _MAX_RESPONSE:
                            raise NeuralDeepError("response_too_large")
                        body.extend(chunk)
                    status = response.status_code
                    retry_after = response.headers.get("retry-after", "")
            except (httpx2.TimeoutException, httpx2.NetworkError):
                self.errors += 1
                if attempt == 2:
                    raise NeuralDeepError("provider_unavailable") from None
                if self.attempts >= self._max_total_attempts:
                    raise NeuralDeepError("budget_exceeded") from None
                await asyncio.sleep(2**attempt)
                continue
            except (asyncio.CancelledError, httpx2.HTTPError, NeuralDeepError):
                self.errors += 1
                raise
            if status == 200:
                try:
                    return self._vectors(body, len(texts))
                except NeuralDeepError:
                    self.errors += 1
                    raise
            self.errors += 1
            if status == 400:
                try:
                    error = json.loads(body).get("error", {}).get("code")
                except (ValueError, AttributeError):
                    error = None
                if error == "context_length_exceeded" and len(texts) > 1:
                    midpoint = len(texts) // 2
                    return await self._batch(client, texts[:midpoint]) + await self._batch(client, texts[midpoint:])
                raise NeuralDeepError("input_rejected")
            if status not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise NeuralDeepError("provider_error")
            delay = float(2**attempt)
            if status == 429 and retry_after:
                try:
                    delay = float(retry_after)
                except ValueError:
                    try:
                        delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
                    except (ValueError, TypeError, OverflowError):
                        delay = float(2**attempt)
                if not math.isfinite(delay) or delay < 0:
                    delay = float(2**attempt)
            if self.attempts >= self._max_total_attempts:
                raise NeuralDeepError("budget_exceeded")
            await asyncio.sleep(delay)
        raise NeuralDeepError("provider_error")

    @staticmethod
    def _vectors(body: bytearray, count: int) -> list[list[float]]:
        try:
            data = json.loads(body)["data"]
            if len(data) != count:
                raise ValueError
            result = []
            for index, item in enumerate(data):
                values = item["embedding"]
                if type(item["index"]) is not int or item["index"] != index or len(values) != 1024:
                    raise ValueError
                if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in values):
                    raise ValueError
                vector = [float(x) for x in values]
                if not any(vector):
                    raise ValueError
                result.append(vector)
            return result
        except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
            raise NeuralDeepError("invalid_response") from None
