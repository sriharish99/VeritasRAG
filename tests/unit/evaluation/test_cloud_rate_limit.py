"""Exercise offline cloud pacing with a fake clock and fake client."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation.cloud_rate_limit import CloudRateLimiter


class ProviderError(Exception):
    def __init__(self, status):
        self.status_code = status
        self.response = SimpleNamespace(headers={"retry-after": "1"})


def completion(tokens=100):
    return SimpleNamespace(usage=SimpleNamespace(total_tokens=tokens))


class CloudPacingTests(unittest.TestCase):
    def setUp(self):
        self.clock = 0.0
        self.patchers = [
            patch("evaluation.cloud_rate_limit.time.monotonic", side_effect=lambda: self.clock),
            patch("evaluation.cloud_rate_limit.time.sleep", side_effect=self.advance),
            patch("evaluation.cloud_rate_limit.tiktoken.get_encoding"),
        ]
        for patcher in self.patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.limiter = CloudRateLimiter(30, 8000)
        self.limiter._tokenizer.encode.return_value = [1] * 20
        self.client = Mock()

    def advance(self, seconds):
        self.clock += seconds

    def call(self):
        return self.limiter.create(
            self.client, model="judge", messages=[], max_tokens=1024,
        )

    def test_usage_and_requests_are_recorded_per_call(self):
        self.client.chat.completions.create.return_value = completion(123)
        self.call()
        self.assertEqual(len(self.limiter.calls), 1)
        self.assertEqual(self.limiter.calls[0]["tokens"], 123)

    def test_oversized_request_does_not_hit_provider(self):
        self.limiter.tpm = 1
        with self.assertRaisesRegex(ValueError, "above configured"):
            self.call()
        self.client.chat.completions.create.assert_not_called()
        self.assertFalse(self.limiter.calls[0]["attempted"])

    def test_quota_wait_is_recorded_without_real_sleep(self):
        self.client.chat.completions.create.side_effect = [completion(7500), completion()]
        self.call()
        self.call()
        self.assertGreaterEqual(self.limiter.calls[1]["wait_ms"], 61000)

    def test_rate_limit_retries_same_call(self):
        self.client.chat.completions.create.side_effect = [ProviderError(429), completion()]
        self.call()
        self.assertEqual(self.client.chat.completions.create.call_count, 2)
        self.assertFalse(self.limiter.calls[0]["terminal"])
        self.assertEqual(self.limiter.calls[0]["wait_ms"], 61000)

    def test_non_rate_error_is_terminal(self):
        self.client.chat.completions.create.side_effect = ProviderError(400)
        with self.assertRaises(ProviderError):
            self.call()
        self.assertEqual(self.client.chat.completions.create.call_count, 1)
        self.assertTrue(self.limiter.calls[0]["terminal"])
