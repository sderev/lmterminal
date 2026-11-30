from collections.abc import Mapping
from dataclasses import dataclass, field

from .model_registry import get_request_model_spec, resolve_model_name
from .providers import get_provider
from .providers.base import UNSET, UnsupportedProviderSetting

DEFAULT_MODEL = get_provider("openai").default_model

RESERVED_REQUEST_OPTION_KEYS = {
    "messages": None,
    "model": "--model",
    "n": None,
    "stop": None,
    "reasoning_effort": "--reasoning-effort",
    "stream": "--no-stream",
    "temperature": "--temperature",
}


def validate_request_options(options):
    """Protect fields owned by the helpers, including SDK body overrides."""
    if options is None:
        return
    if not isinstance(options, Mapping):
        raise TypeError("Request options must be a mapping.")
    for key in options:
        if key in RESERVED_REQUEST_OPTION_KEYS:
            flag = RESERVED_REQUEST_OPTION_KEYS[key]
            hint = f" Use {flag} instead." if flag else ""
            raise ValueError(f"Option `{key}` is reserved.{hint}")
    if "extra_body" in options:
        validate_request_options(options["extra_body"])


def snapshot_containers(value, active=None):
    """Copy acyclic mappings, lists and tuples; borrow opaque provider values.

    This intentionally does not deepcopy SDK objects, iterators or other opaque
    values. Mapping keys (normally strings) are borrowed too.
    """
    if not isinstance(value, (Mapping, list, tuple)):
        return value
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        raise ValueError("Request containers must be acyclic.")
    active.add(identity)
    try:
        if isinstance(value, Mapping):
            return {key: snapshot_containers(item, active) for key, item in value.items()}
        items = [snapshot_containers(item, active) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    finally:
        active.remove(identity)


@dataclass(frozen=True, init=False)
class PreparedRequest:
    """Owned container snapshot; public access returns independent container copies.

    Construct with prepare_request/resolve_request to validate controls. Opaque
    objects remain borrowed: callers must keep them stable through estimation/send.
    """

    model: str
    provider: str
    _messages: object = field(repr=False)
    _controls: dict = field(repr=False)

    def __init__(self, model, messages, controls, *, provider="openai"):
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "_messages", snapshot_containers(messages))
        object.__setattr__(self, "_controls", snapshot_containers(controls))

    @property
    def messages(self):
        return snapshot_containers(self._messages)

    @property
    def controls(self):
        return snapshot_containers(self._controls)


def _resolve_request_target(model, provider):
    adapter = None if provider is UNSET or provider is None else get_provider(provider)
    if model is UNSET:
        if adapter is None:
            adapter = get_provider("openai")
        default_model = adapter.default_model
        if default_model is None:
            raise UnsupportedProviderSetting(f"{adapter.display_name} requires an explicit model.")
        return default_model, adapter

    if not isinstance(model, str) or not model:
        raise ValueError("Model must be a nonempty string.")
    model = (
        resolve_model_name(
            model, include_unsupported=True, provider=adapter.name if adapter is not None else None
        )
        or model
    )
    if adapter is None:
        spec = get_request_model_spec(model)
        adapter = get_provider(spec.provider if spec is not None else "openai")
    return model, adapter


def _prepare_request(
    model, messages, temperature, reasoning_effort, request_options, *, adapter, implicit_model
):
    if reasoning_effort is UNSET:
        reasoning_effort = "none" if implicit_model and adapter.name == "openai" else None
    options = snapshot_containers(request_options)
    validate_request_options(options)
    controls = adapter.prepare_controls(model, temperature, reasoning_effort, options or {})
    return PreparedRequest(model, messages, controls, provider=adapter.name)


def prepare_request(
    model=UNSET,
    messages=None,
    temperature=UNSET,
    reasoning_effort=UNSET,
    request_options=None,
    *,
    provider=UNSET,
):
    """Finalize once before estimation or transport; unknown models pass through."""
    canonical_model, adapter = _resolve_request_target(model, provider)
    return _prepare_request(
        canonical_model,
        messages,
        temperature,
        reasoning_effort,
        request_options,
        adapter=adapter,
        implicit_model=model is UNSET,
    )
