"""Compatibility entry point for callers that supply their own OpenAI client."""

from .providers.openai_chat import send_chat_completions


def send_prepared_request(
    client, request, *, n=1, stop=None, stream=False, on_text=None, diagnostics=None
):
    """Return (text, elapsed seconds, raw payload) and propagate SDK errors."""
    result = send_chat_completions(
        client,
        request,
        n=n,
        stop=stop,
        stream=stream,
        on_text=on_text,
        diagnostics=diagnostics,
    )
    return result.text, result.elapsed_seconds, result.raw
