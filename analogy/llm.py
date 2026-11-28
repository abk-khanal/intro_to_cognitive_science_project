"""Model clients: OpenAI (real) and Mock (free, for testing the pipeline)."""

import random
import re
import threading
import time

from .config import env

_print_lock = threading.Lock()


class LLMReply:
    def __init__(self, text: str, model_version: str, usage: dict | None = None):
        self.text = text
        self.model_version = model_version  # the exact model name the API reports
        self.usage = usage or {}


class OpenAIClient:
    """Thin wrapper around the OpenAI Chat Completions API."""

    provider = "openai"

    def __init__(self, model: str, temperature: float | None, max_tokens: int):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise SystemExit("Install the OpenAI package first: pip install -r requirements.txt") from e

        api_key = env("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        # max_retries handles rate limits and temporary server errors with backoff.
        self.client = OpenAI(api_key=api_key, base_url=env("OPENAI_BASE_URL"), max_retries=6, timeout=180)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._temperature_supported = True

    def chat(self, messages: list[dict], temperature: float | None = "default") -> LLMReply:
        from openai import BadRequestError

        temp = self.temperature if temperature == "default" else temperature
        kwargs = {"model": self.model, "messages": messages, "max_completion_tokens": self.max_tokens}
        if temp is not None and self._temperature_supported:
            kwargs["temperature"] = temp
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            # Some reasoning models only allow the default temperature.
            if "temperature" in str(e).lower() and "temperature" in kwargs:
                with _print_lock:
                    if self._temperature_supported:
                        print(f"[note] {self.model} does not accept a custom temperature; using its default.")
                    self._temperature_supported = False
                kwargs.pop("temperature")
                resp = self.client.chat.completions.create(**kwargs)
            else:
                raise
        text = resp.choices[0].message.content or ""
        usage = resp.usage.model_dump() if resp.usage else {}
        return LLMReply(text.strip(), resp.model, usage)

    @property
    def temperature_used(self):
        return self.temperature if self._temperature_supported else "model default"


class MockClient:
    """Fake model for testing. Costs nothing and needs no API key.

    It gives the split-and-meet answer at made-up rates (low without the
    story, higher with it), so you can check that the whole pipeline works.
    """

    provider = "mock"
    RATES = {"control": 0.1, "no_hint": 0.4, "hint": 0.8}

    def __init__(self, model: str = "mock-model", temperature=None, max_tokens=0, seed: int = 0):
        self.model = model
        self.temperature_used = temperature
        self.rng = random.Random(seed)

    def chat(self, messages: list[dict], temperature="default") -> LLMReply:
        time.sleep(0.001)
        last = messages[-1]["content"]
        if last.startswith("You are grading"):
            return LLMReply(self._judge(last), "mock-judge")
        if last.startswith("Please read the following three stories"):
            return LLMReply("1. A summary.\n2. A summary.\n3. A summary.", self.model)
        condition = "control" if len(messages) == 1 else ("hint" if "Hint:" in last else "no_hint")
        if self.rng.random() < self.RATES[condition]:
            answer = ("Use several weaker sources from different directions so that they all "
                      "meet at the target at the same time; together they are strong enough.")
        else:
            answer = "Apply the force slowly through one path over a longer period of time."
        return LLMReply(answer, self.model)

    @staticmethod
    def _judge(prompt: str) -> str:
        answer = prompt.split("ANSWER TO GRADE:", 1)[-1].lower()
        ok = bool(re.search(r"different directions", answer) and re.search(r"same time", answer))
        return '{"split_and_meet": %s, "reason": "mock keyword judge"}' % ("true" if ok else "false")


def make_client(provider: str, model: str | None, temperature: float | None, max_tokens: int, seed: int = 0):
    if provider == "mock":
        return MockClient(model or "mock-model", temperature, max_tokens, seed)
    if provider == "openai":
        model = model or env("OPENAI_MODEL")
        if not model:
            raise SystemExit("Choose a model with --model or set OPENAI_MODEL in .env.")
        return OpenAIClient(model, temperature, max_tokens)
    raise SystemExit(f"Unknown provider: {provider}")
