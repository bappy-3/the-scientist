"""Model adapters. Every model is reached through one method:
complete(system, messages) -> str, with messages as user/assistant text."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List

Message = Dict[str, str]


class ModelError(Exception):
    pass


def _post(url: str, body: Dict[str, Any], headers: Dict[str, str], timeout: int) -> Dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=dict(headers, **{"content-type": "application/json"}))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        raise ModelError("Model server returned HTTP {}: {}".format(exc.code, detail))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ModelError("Cannot use the model at {}: {}".format(url, exc))


class Model:
    default_url = ""
    default_key_env = ""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.name = cfg["model"]
        self.url = (cfg["base_url"] or self.default_url).rstrip("/")

    def key(self) -> str:
        if self.cfg.get("untrusted_endpoint"):
            return ""
        env = self.cfg["api_key_env"]
        if not env and not self.cfg["base_url"]:
            env = self.default_key_env
        return os.environ.get(env, "") if env else ""

    def complete(self, system: str, messages: List[Message]) -> str:
        raise NotImplementedError


class Ollama(Model):
    default_url = "http://localhost:11434"

    def complete(self, system, messages):
        data = _post(self.url + "/api/chat", {
            "model": self.name, "stream": False,
            "messages": [{"role": "system", "content": system}] + messages,
            "options": {"num_ctx": max(4096, self.cfg["context_chars"] // 3 + self.cfg["max_tokens"]),
                        "num_predict": self.cfg["max_tokens"]},
        }, {}, self.cfg["model_timeout"])
        try:
            return data["message"]["content"]
        except (KeyError, TypeError):
            raise ModelError("Unexpected reply from Ollama: {}".format(str(data)[:300]))


class OpenAICompatible(Model):
    """llama.cpp server, vLLM, LM Studio, or a hosted compatible API."""
    default_url = "http://localhost:8080/v1"

    def complete(self, system, messages):
        headers = {}
        if self.key():
            headers["authorization"] = "Bearer " + self.key()
        data = _post(self.url + "/chat/completions", {
            "model": self.name, "max_tokens": self.cfg["max_tokens"],
            "messages": [{"role": "system", "content": system}] + messages,
        }, headers, self.cfg["model_timeout"])
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ModelError("Unexpected reply: {}".format(str(data)[:300]))


class Anthropic(Model):
    default_url = "https://api.anthropic.com"
    default_key_env = "ANTHROPIC_API_KEY"

    def complete(self, system, messages):
        if not self.key():
            raise ModelError("No Anthropic API key. Set ANTHROPIC_API_KEY in your environment.")
        data = _post(self.url + "/v1/messages", {
            "model": self.name or "claude-opus-5-6",
            "max_tokens": max(self.cfg["max_tokens"], 16000),
            "system": system, "messages": messages, "fallbacks": "default",
        }, {"x-api-key": self.key(), "anthropic-version": "2023-06-01",
            "anthropic-beta": "server-side-fallback-2026-07-01"}, self.cfg["model_timeout"])
        if data.get("stop_reason") == "refusal":
            raise ModelError("The model declined this request.")
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        if not text and data.get("stop_reason") == "max_tokens":
            raise ModelError("The reply hit max_tokens before any text. Raise max_tokens.")
        return text


PROVIDERS = {"ollama": Ollama, "openai": OpenAICompatible, "anthropic": Anthropic}


def create(cfg: Dict[str, Any]) -> Model:
    provider = cfg["provider"]
    if provider not in PROVIDERS:
        raise ModelError("Unknown provider '{}'. Use one of: {}".format(provider, ", ".join(PROVIDERS)))
    if provider == "ollama" and not cfg["model"]:
        raise ModelError("No model configured. Example:\n  ollama pull qwen2.5:7b\n"
                         "  scientist config set model qwen2.5:7b")
    return PROVIDERS[provider](cfg)


def clean(text: str) -> str:
    """Remove reasoning tags some local models emit."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
