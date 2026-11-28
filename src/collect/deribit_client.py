"""Minimal client for Deribit's public REST API (no authentication needed)."""
import time
from dataclasses import dataclass
from typing import Any

import requests

BASE_URL = "https://www.deribit.com/api/v2/public/"
HISTORY_URL = "https://history.deribit.com/api/v2/public/"  # trades and instruments, incl. expired
RETRY_STATUS = {429, 500, 502, 503, 504}
RATE_LIMIT_ERROR_CODE = 10028  # Deribit 'too_many_requests'


def now_ms() -> int:
    """Current UTC time in milliseconds since epoch (collector clock)."""
    return time.time_ns() // 1_000_000


@dataclass
class RequestStats:
    """Per-job request counters, written to collector_runs."""
    n_requests: int = 0
    n_errors: int = 0


class DeribitClient:
    def __init__(self, base_url: str = BASE_URL, timeout_s: float = 20.0, max_retries: int = 3,
                 min_interval_s: float = 0.0) -> None:
        """min_interval_s: minimum gap between request starts (0.2 s = at most 5 requests/s).
        Deribit's default non-matching-engine limit is 20 requests/s sustained."""
        self.session = requests.Session()
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.min_interval_s = min_interval_s
        self._last_request = 0.0  # time.monotonic() of the previous request start

    def _throttle(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def get(self, method: str, stats: RequestStats, **params: Any) -> tuple[Any, int]:
        """Call public/<method>. Returns (result, recv_ts_ms).

        Retries rate-limit and server errors with exponential backoff (1 s, 2 s, 4 s).
        Deribit also signals rate limiting as API error 10028 (too_many_requests); that is retried too.
        Every attempt counts as a request; every failed attempt counts as an error.
        Raises after the final failed attempt.
        """
        for attempt in range(self.max_retries + 1):
            stats.n_requests += 1
            self._throttle()
            try:
                resp = self.session.get(self.base_url + method, params=params, timeout=self.timeout_s)
            except (requests.ConnectionError, requests.Timeout) as exc:
                failure, retryable = exc, True
            else:
                recv = now_ms()
                try:
                    body = resp.json()
                except ValueError:
                    body = {}
                if resp.ok and "result" in body:
                    return body["result"], recv
                error = body.get("error", {})
                code = error.get("code") if isinstance(error, dict) else None
                failure = RuntimeError(f"Deribit {method}: HTTP {resp.status_code}, error {error or resp.text[:200]}")
                retryable = resp.status_code in RETRY_STATUS or code == RATE_LIMIT_ERROR_CODE
            stats.n_errors += 1
            if not retryable or attempt == self.max_retries:
                raise failure
            time.sleep(2**attempt)
        raise AssertionError("unreachable")
