"""Provider contracts for offline preparation and synchronous transport."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..diagnostics import RequestDiagnostics
    from ..request_options import PreparedRequest


# Distinguish omitted controls from explicit values such as None.
UNSET = object()


@dataclass(frozen=True)
class ProviderResult:
    """Unmodified text, elapsed seconds, optional usage and raw provider data."""

    text: str
    elapsed_seconds: float
    usage: object | None
    raw: object


class Provider(Protocol):
    name: str
    display_name: str
    route: str
    default_model: str | None  # Canonical ID, or None to require an explicit model.

    def prepare_controls(
        self, model: str, temperature, reasoning_effort, request_options: dict
    ) -> dict:
        """Finalize and validate settings without credentials or network access."""
        ...

    def open_client(self, api_key: str) -> AbstractContextManager:
        """Return a context manager for callers that need a client."""
        ...

    def send(
        self,
        client,
        request: "PreparedRequest",
        *,
        stream: bool = False,
        on_text: Callable[[str], None] | None = None,
        diagnostics: "RequestDiagnostics | None" = None,
    ) -> ProviderResult:
        """Use a caller-owned client and deliver nonempty stream text synchronously."""
        ...


class UnsupportedProviderSetting(ValueError):
    """A provider cannot use one of the requested settings."""


class ProviderError(Exception):
    """A transport failure with the provider's display name."""

    def __init__(self, provider: str, message: str | None = None):
        self.provider = provider
        super().__init__(message or f"{provider} request failed.")


class ProviderStatusError(ProviderError):
    """An HTTP failure, optionally with a message supplied by the provider."""

    def __init__(self, provider: str, status_code: int, message: str | None = None):
        self.status_code = status_code
        super().__init__(provider, message or f"{provider} request failed (HTTP {status_code}).")


class ProviderAuthenticationError(ProviderStatusError):
    """The provider rejected the credentials."""


class ProviderRateLimitError(ProviderStatusError):
    """The provider rate-limited the request."""


class ProviderConnectionError(ProviderError):
    """The provider could not be reached."""
