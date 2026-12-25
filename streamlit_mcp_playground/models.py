"""The four providers: which key to use, build a model, list models."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx2
from langchain_core.language_models import BaseChatModel

from .security import Refused, Rules, check_url
from .types import ModelChoice


@dataclass(frozen=True)
class Provider:
    label: str
    env: str | None = None
    url: str = ""


PROVIDERS = {
    "demo": Provider("Scripted demo"),
    "openai": Provider("OpenAI", "OPENAI_API_KEY", "https://api.openai.com"),
    "anthropic": Provider("Anthropic", "ANTHROPIC_API_KEY", "https://api.anthropic.com"),
    "google": Provider("Google", "GOOGLE_API_KEY", "https://generativelanguage.googleapis.com"),
    "ollama": Provider("Ollama", None, "http://localhost:11434"),
}


def key_source(provider: str, typed: str | None, rules: Rules, env: Mapping[str, str] = os.environ) -> str | None:
    """Where the key comes from: "typed", the name of a variable, or None."""
    name = PROVIDERS[provider].env
    if typed:
        return "typed"
    return name if name and rules.allow_env_keys and env.get(name) else None


def key_for(choice: ModelChoice, rules: Rules, env: Mapping[str, str] = os.environ) -> str:
    provider = PROVIDERS[choice.provider]
    source = key_source(choice.provider, choice.key, rules, env)
    if source is None:
        raise Refused(f"Enter a key for {provider.label}.")
    return choice.key if source == "typed" else env[source]  # type: ignore[return-value]


def ollama_url(choice: ModelChoice, rules: Rules, env: Mapping[str, str] = os.environ) -> str:
    """On a shared copy only the operator chooses the address, because the app itself connects to it."""
    default = env.get("OLLAMA_HOST") or PROVIDERS["ollama"].url
    url = default if rules.shared or not choice.base_url else choice.base_url
    if "://" not in url:  # as the Ollama client reads it
        url = f"http://{url}" if re.search(r":\d+/?$", url) else f"http://{url.rstrip('/')}:11434"
    return check_url(url).rstrip("/")


def build(choice: ModelChoice, rules: Rules, env: Mapping[str, str] = os.environ) -> BaseChatModel:
    if choice.provider == "demo":
        from .scripted import demo

        return demo()
    if not choice.model:
        raise Refused("Choose a model first.")
    if choice.provider == "ollama":
        from langchain_ollama import ChatOllama

        # Without this header the library sends OLLAMA_API_KEY of the environment to any address.
        nothing = {"headers": {"authorization": "none"}}
        return ChatOllama(model=choice.model, base_url=ollama_url(choice, rules, env), client_kwargs=nothing)
    key = key_for(choice, rules, env)
    if choice.key:
        _check_headers(choice.provider, env)
    if choice.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=choice.model, api_key=key)
    if choice.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model_name=choice.model, api_key=key)
    from langchain_google_genai import ChatGoogleGenerativeAI

    # With GOOGLE_GENAI_USE_VERTEXAI the library would take the key of the environment instead.
    return ChatGoogleGenerativeAI(model=choice.model, google_api_key=key, vertexai=False)


def _check_headers(provider: str, env: Mapping[str, str]) -> None:
    """The OpenAI and Anthropic libraries add the headers of this variable last, so they replace a typed key."""
    name = f"{provider.upper()}_CUSTOM_HEADERS"
    headers = {line.partition(":")[0].strip().lower() for line in env.get(name, "").splitlines()}
    if headers & {"authorization", "x-api-key"}:
        raise Refused(f"{name} is set where the app runs, and it would replace your key. Remove the key from it.")


def list_models(
    choice: ModelChoice, rules: Rules, env: Mapping[str, str] = os.environ, transport: Any = None
) -> list[str]:
    """Ask the provider. There is no fixed list in the app, because such a list goes out of date."""
    provider = PROVIDERS[choice.provider]
    headers: dict[str, str] = {}
    base = provider.url
    if choice.provider == "ollama":
        base, path, field, name = ollama_url(choice, rules, env), "/api/tags", "models", "name"
    elif choice.provider == "openai":
        path, field, name = "/v1/models", "data", "id"
        headers["Authorization"] = f"Bearer {key_for(choice, rules, env)}"
    elif choice.provider == "anthropic":
        path, field, name = "/v1/models?limit=1000", "data", "id"
        headers |= {"x-api-key": key_for(choice, rules, env), "anthropic-version": "2023-06-01"}
    else:
        path, field, name = "/v1beta/models?pageSize=1000", "models", "name"
        headers["x-goog-api-key"] = key_for(choice, rules, env)
    try:
        with httpx2.Client(timeout=15, transport=transport) as client:
            answer = client.get(base + path, headers=headers)
        if answer.status_code in {400, 401, 403}:
            raise Refused(f"{provider.label} did not accept the key (HTTP {answer.status_code}).")
        if answer.status_code != 200:
            raise Refused(f"{provider.label} answered with HTTP {answer.status_code}.")
        items = answer.json()[field]
        if choice.provider == "google":
            items = [i for i in items if "generateContent" in i.get("supportedGenerationMethods", [])]
        return sorted(str(item[name]).removeprefix("models/") for item in items)
    except httpx2.HTTPError as error:
        raise Refused(f"{provider.label} could not be reached at {base}.") from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise Refused(f"{provider.label} sent an answer that this app does not understand.") from error
