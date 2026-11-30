"""OpenAI Chat Completions request policy and transport."""

import re
import time
from collections.abc import Mapping
from contextlib import contextmanager, suppress

from ..model_registry import get_request_model_spec
from .base import (
    UNSET,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResult,
    ProviderStatusError,
)


def _sampling_supported(model, reasoning_effort, spec):
    """Return True/False for known sampling rules, None for unverified acceptance."""
    if spec is not None:
        if spec.sampling_policy == "unverified":
            return None
        if spec.sampling_policy == "none_only":
            effective_effort = (
                spec.default_reasoning_effort if reasoning_effort is None else reasoning_effort
            )
            return effective_effort == "none"
        return spec.sampling_policy == "always"
    family = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
    if family in {"gpt-5", "gpt-5-mini", "gpt-5-nano"}:
        return False
    if family in {"gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano"}:
        # These models default to none. Do not send a reasoning override.
        return reasoning_effort in (None, "none")
    return not (family.startswith(("o1", "o3", "o4")) or "search-preview" in family)


def _prepare_controls(model, temperature, reasoning_effort, request_options):
    """Return optional controls without changing the provider's reasoning default."""
    spec = get_request_model_spec(model)
    if spec is not None and spec.provider != OpenAIChatProvider.name:
        spec = None
    if spec is not None and not spec.chat_completions:
        raise ValueError(
            f"Invalid model name. Model `{model}` is not supported for Chat Completions generation."
        )
    if (
        reasoning_effort is not None
        and spec is not None
        and spec.reasoning_efforts is not None
        and reasoning_effort not in spec.reasoning_efforts
    ):
        supported = ", ".join(spec.reasoning_efforts)
        raise ValueError(
            f"Reasoning effort `{reasoning_effort}` is not supported for `{model}`. "
            f"Use --reasoning-effort with one of: {supported}, or omit it for the model default."
        )
    controls = dict(request_options or {})
    if reasoning_effort is not None:
        controls["reasoning_effort"] = reasoning_effort
    sampling = _sampling_supported(model, reasoning_effort, spec)
    if sampling is not False:
        if temperature is UNSET:
            if sampling is True:
                controls["temperature"] = 1
        elif temperature is not None:
            controls["temperature"] = temperature
    else:
        if temperature is not UNSET and temperature is not None:
            raise ValueError(
                f"Temperature is not supported for `{model}` with this reasoning effort."
            )
        body = controls.get("extra_body") or {}
        for key in ("top_p", "logprobs", "top_logprobs"):
            if key in controls or key in body:
                raise ValueError(
                    f"Option `{key}` is not supported for `{model}` with this reasoning effort."
                )
    return controls


def send_chat_completions(
    client, request, *, n=1, stop=None, stream=False, on_text=None, diagnostics=None
):
    """Return the result with the raw response or collected stream events.

    No output or client discovery occurs here. Nonempty streaming text is delivered
    synchronously to on_text before requesting the next event. Errors propagate;
    the caller owns client lifetime. A stream is closed on exceptional exit.
    Text is never newline-normalized.
    """
    provider = getattr(request, "provider", OpenAIChatProvider.name)
    if provider != OpenAIChatProvider.name:
        raise ValueError(
            f"OpenAI Chat Completions cannot send a request for provider {provider!r}."
        )

    start_time = time.monotonic_ns()
    request_kwargs = dict(
        messages=request.messages, model=request.model, n=n, stream=stream, **request.controls
    )
    if stop is not None:
        request_kwargs["stop"] = stop
    if diagnostics:
        diagnostics.mark("request dispatched")
    response = client.chat.completions.create(**request_kwargs)
    try:
        return _read_chat_completions(response, start_time, stream, on_text, diagnostics)
    except BaseException:
        if stream:
            # Cleanup errors must not replace the error that interrupted the stream.
            with suppress(BaseException):
                close = getattr(response, "close", None)
                if callable(close):
                    close()
        raise


def _read_chat_completions(response, start_time, stream, on_text, diagnostics):
    if diagnostics:
        diagnostics.received(response, stream=stream)
    usage = getattr(response, "usage", None)
    events = text_chunks = 0

    if stream:
        # Create variables to collect the stream of chunks
        collected_chunks = []
        collected_messages = []

        # Iterate through the stream of events
        for chunk in response:
            events += 1
            if diagnostics:
                model = getattr(chunk, "model", None)
                diagnostics.first(
                    "first stream event received",
                    level=2,
                    detail=f"model={model!r}" if isinstance(model, str) else "",
                )
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            collected_chunks.append(chunk)  # save the event response
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta  # extract the delta
            if delta.content:
                text_chunks += 1
                if diagnostics:
                    diagnostics.first("first text received")
            if delta.content is not None:
                collected_messages.append(delta.content)  # save the message

            if on_text is not None and delta.content:
                on_text(delta.content)

        # Save the time delay and text received
        response_time = (time.monotonic_ns() - start_time) / 1e9
        generated_text = "".join(collected_messages)
        response_payload = collected_chunks

    else:
        # Extract and save the generated response
        generated_text = response.choices[0].message.content or ""
        if diagnostics and generated_text:
            diagnostics.first("first text received")

        # Save the time delay
        response_time = (time.monotonic_ns() - start_time) / 1e9
        response_payload = response

    if diagnostics:
        diagnostics.completed(events=events, text_chunks=text_chunks, usage=usage)
    return ProviderResult(generated_text, response_time, usage, response_payload)


@contextmanager
def _map_errors(provider):
    import openai

    try:
        yield openai
    except openai.APIConnectionError as error:
        raise ProviderConnectionError(provider) from error
    except openai.APIStatusError as error:
        if isinstance(error, openai.AuthenticationError):
            raise ProviderAuthenticationError(provider, error.status_code) from None
        message = error.body.get("message") if isinstance(error.body, Mapping) else None
        error_class = (
            ProviderRateLimitError
            if isinstance(error, openai.RateLimitError)
            else ProviderStatusError
        )
        raise error_class(
            provider, error.status_code, message.strip() if isinstance(message, str) else None
        ) from error
    except openai.OpenAIError as error:
        raise ProviderError(provider, str(error)) from error


class OpenAIChatProvider:
    name = "openai"
    display_name = "OpenAI"
    default_model = "gpt-6-luna"
    route = "/chat/completions"

    def prepare_controls(self, model, temperature, reasoning_effort, request_options):
        return _prepare_controls(model, temperature, reasoning_effort, request_options)

    @contextmanager
    def open_client(self, api_key):
        with _map_errors(self.display_name) as openai, openai.OpenAI(api_key=api_key) as client:
            yield client

    def send(self, client, request, *, stream=False, on_text=None, diagnostics=None):
        with _map_errors(self.display_name):
            return send_chat_completions(
                client, request, stream=stream, on_text=on_text, diagnostics=diagnostics
            )
