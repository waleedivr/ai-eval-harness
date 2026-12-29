import unittest

from evalharness.cases import EvalCase
from evalharness.providers import (
    CallableProvider,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
    build_provider,
)


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.case = EvalCase(
            id="a",
            prompt="how long is the refund window?",
            expected="30 days from delivery",
            keywords=["30 days", "delivery"],
        )

    def test_mock_good_returns_expected(self):
        provider = MockProvider("good")
        self.assertEqual(provider.complete(self.case.prompt, self.case), "30 days from delivery")
        self.assertEqual(provider.calls, 1)

    def test_mock_uses_scripted_answer_first(self):
        case = EvalCase(id="a", prompt="q", expected="e", metadata={"mock": {"good": "scripted"}})
        self.assertEqual(MockProvider("good").complete("q", case), "scripted")

    def test_mock_degraded_is_worse(self):
        degraded = MockProvider("degraded").complete(self.case.prompt, self.case)
        self.assertNotEqual(degraded, self.case.expected)
        self.assertNotIn("delivery", degraded.lower())
        self.assertLess(len(degraded), len(self.case.expected) + 10)

    def test_unknown_mock_profile(self):
        with self.assertRaises(ProviderError):
            MockProvider("perfect")

    def test_callable_provider_with_and_without_case(self):
        one = CallableProvider(lambda prompt: prompt.upper(), name="upper")
        self.assertEqual(one.complete("hi"), "HI")
        two = CallableProvider(lambda prompt, case: f"{case.id}:{prompt}", name="withcase")
        self.assertEqual(two.complete("hi", self.case), "a:hi")

    def test_callable_provider_wraps_errors(self):
        def broken(prompt):
            raise RuntimeError("boom")

        with self.assertRaises(ProviderError):
            CallableProvider(broken, name="broken").complete("x")

    def test_build_provider_specs(self):
        self.assertIsInstance(build_provider("mock:good"), MockProvider)
        self.assertEqual(build_provider("mock:degraded").profile, "degraded")
        delayed = build_provider("mock:good@50")
        self.assertEqual(delayed.delay_ms, 50.0)
        api = build_provider("openai:gpt-4o-mini")
        self.assertIsInstance(api, OpenAICompatibleProvider)
        self.assertEqual(api.model, "gpt-4o-mini")
        custom = build_provider("openai:llama@https://api.groq.com/openai/v1")
        self.assertEqual(custom.base_url, "https://api.groq.com/openai/v1")

    def test_build_provider_rejects_unknown(self):
        for spec in ("", "nope:x", "openai:"):
            with self.assertRaises(ProviderError):
                build_provider(spec)

    def test_openai_provider_requires_key(self):
        provider = OpenAICompatibleProvider(model="x", api_key_env="DEFINITELY_NOT_SET_ENV_VAR")
        with self.assertRaises(ProviderError):
            provider.complete("hi")

    def test_describe(self):
        described = MockProvider("good").describe()
        self.assertEqual(described["kind"], "mock")
        self.assertIn("model", described)


if __name__ == "__main__":
    unittest.main()
