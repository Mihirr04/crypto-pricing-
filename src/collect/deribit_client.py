"""Minimal client for Deribit's public REST API (no authentication needed)."""
import time
from dataclasses import dataclass
from typing import Any

import requests

BASE_URL = "https://www.deribit.com/api/v2/public/"
HISTORY_URL = "https://history.deribit.com/api/v2/public/"  # trades and instruments, incl. expired
RETRY_STATUS = {429, 500, 502, 503, 504}
RATE_LIMIT_ERROR_CODE = 10028  # Deribit 'too_many_requests'
# Params that change on every page of a paged request; left out of the request shape.
PAGING_PARAMS = frozenset({"start_timestamp", "end_timestamp"})
# Backoff for an HTTP 400 on a request shape that already succeeded (history API outage,
# 2026-11-28: ~30 s of spurious 'Invalid params' for BTC-/ETH-PERPETUAL). Total 200 s.
SEEN_SHAPE_400_BACKOFF_S = (5, 15, 45, 135)


def now_ms() -> int:
    """Current UTC time in milliseconds since epoch (collector clock)."""
    return time.time_ns() // 1_000_000


def request_shape(method: str, params: dict[str, Any]) -> tuple:
    """(method, non-paging params): requests with the same shape differ only in time window."""
    return method, tuple(sorted((k, str(v)) for k, v in params.items() if k not in PAGING_PARAMS))


def describe(method: str, params: dict[str, Any]) -> str:
    """method(k=v, ...) for error messages, so a failed request can be reproduced exactly."""
    return f"{method}({', '.join(f'{k}={v}' for k, v in params.items())})"


@dataclass
class RequestStats:
    """Per-job request counters, written to collector_runs."""
    n_requests: int = 0
    n_errors: int = 0


class DeribitClient:
    def __init__(self, base_url: str = BASE_URL, timeout_s: float = 20.0, max_retries: int = 3,
                 min_interval_s: float = 0.0, retry_seen_400: bool = False) -> None:
        """min_interval_s: minimum gap between request starts (0.2 s = at most 5 requests/s).
        Deribit's default non-matching-engine limit is 20 requests/s sustained.
        retry_seen_400: retry HTTP 400 (SEEN_SHAPE_400_BACKOFF_S) when the same request shape
        already succeeded on this client. A shape never seen to succeed still fails fast."""
        self.session = requests.Session()
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.min_interval_s = min_interval_s
        self._last_request = 0.0  # time.monotonic() of the previous request start
        self.retry_seen_400 = retry_seen_400
        self._ok_shapes: set[tuple] = set()  # shapes that succeeded on this client (this run)

    def _throttle(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def get(self, method: str, stats: RequestStats, **params: Any) -> tuple[Any, int]:
        """Call public/<method>. Returns (result, recv_ts_ms).

        Retries rate-limit and server errors with exponential backoff (1 s, 2 s, 4 s).
        Deribit also signals rate limiting as API error 10028 (too_many_requests); that is retried too.
        With retry_seen_400, an HTTP 400 is also retried if this request shape succeeded before.
        Every attempt counts as a request; every failed attempt counts as an error.
        Raises after the final failed attempt; the message includes the method and all params.
        """
        shape = request_shape(method, params)
        retries = retries_400 = 0
        while True:
            stats.n_requests += 1
            status = None
            self._throttle()
            try:
                resp = self.session.get(self.base_url + method, params=params, timeout=self.timeout_s)
            # ChunkedEncodingError: connection reset mid-body (seen once, 2026-12-07); retried like a drop.
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
                failure, retryable = RuntimeError(f"Deribit {describe(method, params)}: {exc!r}"), True
            else:
                recv, status = now_ms(), resp.status_code
                try:
                    body = resp.json()
                except ValueError:
                    body = {}
                if resp.ok and "result" in body:
                    self._ok_shapes.add(shape)
                    return body["result"], recv
                error = body.get("error", {})
                code = error.get("code") if isinstance(error, dict) else None
                failure = RuntimeError(f"Deribit {describe(method, params)}: HTTP {resp.status_code}, "
                                       f"error {error or resp.text[:200]}")
                retryable = resp.status_code in RETRY_STATUS or code == RATE_LIMIT_ERROR_CODE
            stats.n_errors += 1
            if retryable and retries < self.max_retries:
                time.sleep(2**retries)
                retries += 1
            elif (status == 400 and self.retry_seen_400 and shape in self._ok_shapes
                  and retries_400 < len(SEEN_SHAPE_400_BACKOFF_S)):
                time.sleep(SEEN_SHAPE_400_BACKOFF_S[retries_400])
                retries_400 += 1
            else:
                raise failure
