"""Minimal client for Deribit's public REST API (no authentication needed)."""
import time
from dataclasses import dataclass
from typing import Any

import requests

BASE_URL = "https://www.deribit.com/api/v2/public/"
RETRY_STATUS = {429, 500, 502, 503, 504}


def now_ms() -> int:
    """Current UTC time in milliseconds since epoch (collector clock)."""
    return time.time_ns() // 1_000_000


@dataclass
class RequestStats:
    """Per-job request counters, written to collector_runs."""
    n_requests: int = 0
    n_errors: int = 0


class DeribitClient:
    def __init__(self, timeout_s: float = 20.0, max_retries: int = 3) -> None:
        self.session = requests.Session()
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def get(self, method: str, stats: RequestStats, **params: Any) -> tuple[Any, int]:
        """Call public/<method>. Returns (result, recv_ts_ms).

        Retries rate-limit and server errors with exponential backoff (1 s, 2 s, 4 s).
        Every attempt counts as a request; every failed attempt counts as an error.
        Raises after the final failed attempt.
        """
        for attempt in range(self.max_retries + 1):
            stats.n_requests += 1
            try:
                resp = self.session.get(BASE_URL + method, params=params, timeout=self.timeout_s)
                recv = now_ms()
                if resp.status_code in RETRY_STATUS:
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                body = resp.json()
                if "error" in body:  # API-level error: not retried
                    stats.n_errors += 1
                    raise RuntimeError(f"Deribit error on {method}: {body['error']}")
                return body["result"], recv
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                stats.n_errors += 1
                retryable = not isinstance(exc, requests.HTTPError) or (
                    exc.response is not None and exc.response.status_code in RETRY_STATUS
                )
                if not retryable or attempt == self.max_retries:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")
