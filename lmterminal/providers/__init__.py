"""Look up the adapters available for request preparation and transport."""

from .base import Provider
from .openai_chat import OpenAIChatProvider

_PROVIDERS: dict[str, Provider] = {"openai": OpenAIChatProvider()}


class UnknownProviderError(ValueError):
    """The requested provider is absent from the registry."""


def provider_names() -> tuple[str, ...]:
    return tuple(sorted(_PROVIDERS))


def get_provider(name: str) -> Provider:
    if isinstance(name, str) and name in _PROVIDERS:
        return _PROVIDERS[name]
    raise UnknownProviderError(f"Unknown provider. Choose from: {', '.join(provider_names())}.")
