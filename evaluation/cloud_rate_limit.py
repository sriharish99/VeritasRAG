"""Per-call cloud pacing shared by offline inference and quality judging."""
from collections import deque
import json
import threading
import time

import tiktoken


class CloudRateLimiter:
    """Pace and account for each cloud attempt, including retries and repairs.

    A lock serialises calls from graph worker threads. Quotas cover this runner
    only. Failed requests reserve their estimated usage because provider billing
    and rate accounting may be unavailable on an error response.
    """

    def __init__(self, rpm: int, tpm: int):
        if rpm < 1 or tpm < 1:
            raise ValueError("Cloud RPM and TPM must be positive.")
        self.rpm, self.tpm = rpm, tpm
        self._events = deque()
        self._lock = threading.Lock()
        self._tokenizer = tiktoken.get_encoding("cl100k_base")
        self.calls = []

    def create(self, client, **kwargs):
        payload = {"messages": kwargs.get("messages", []), "tools": kwargs.get("tools", [])}
        prompt_estimate = len(self._tokenizer.encode(
            json.dumps(payload, ensure_ascii=False), disallowed_special=()
        ))
        # Allow for tokenizer differences and protocol overhead, plus requested output.
        reservation = int(prompt_estimate * 1.2) + 128 + kwargs.get("max_tokens", 0)
        if reservation > self.tpm:
            self.calls.append({
                "model": kwargs.get("model"), "tokens": 0, "wait_ms": 0,
                "error": "CloudBudgetExceeded", "terminal": True, "attempted": False,
            })
            raise ValueError(
                f"Estimated cloud request needs {reservation} tokens, above configured "
                f"TPM={self.tpm}. Review the prompt/output budget or account quota."
            )
        with self._lock:
            for attempt in range(3):
                wait_started = time.monotonic()
                while True:
                    now = time.monotonic()
                    while self._events and self._events[0][0] <= now - 61:
                        self._events.popleft()
                    used = sum(tokens for _, tokens in self._events)
                    if len(self._events) < self.rpm and used + reservation <= self.tpm:
                        break
                    time.sleep(min(2.0, max(0.05, self._events[0][0] + 61 - now)))
                record = {
                    "model": kwargs.get("model"), "tokens": 0, "error": "",
                    "terminal": False, "attempted": True,
                    "wait_ms": int((time.monotonic() - wait_started) * 1000),
                }
                try:
                    response = client.chat.completions.create(**kwargs)
                except Exception as exc:
                    record["error"] = type(exc).__name__
                    record["terminal"] = getattr(exc, "status_code", None) != 429 or attempt == 2
                    self.calls.append(record)
                    self._events.append((time.monotonic(), reservation))
                    if record["terminal"]:
                        raise
                    headers = getattr(getattr(exc, "response", None), "headers", {})
                    try:
                        retry_after = float(headers.get("retry-after", 61))
                    except (TypeError, ValueError):
                        retry_after = 61
                    if retry_after > 120:
                        record["terminal"] = True
                        raise
                    print("       Cloud quota response: waiting before retrying the same call.")
                    wait_started = time.monotonic()
                    time.sleep(max(61, retry_after))
                    record["wait_ms"] += int((time.monotonic() - wait_started) * 1000)
                    continue
                usage = getattr(response, "usage", None)
                record["tokens"] = int(getattr(usage, "total_tokens", 0) or (
                    (getattr(usage, "prompt_tokens", 0) or 0)
                    + (getattr(usage, "completion_tokens", 0) or 0)
                ))
                self.calls.append(record)
                charged = record["tokens"] or reservation
                self._events.append((time.monotonic(), charged))
                return response
