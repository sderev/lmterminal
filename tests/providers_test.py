import json
import stat
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from click.testing import CliRunner

from lmterminal import cli, cli_output, estimation, providers, storage
from lmterminal.model_registry import MODEL_REGISTRY, ModelSpec
from lmterminal.providers.base import (
    UNSET,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResult,
    ProviderStatusError,
    UnsupportedProviderSetting,
)
from lmterminal.request_options import prepare_request
from lmterminal.resolution import resolve_request
from lmterminal.templates import Template


class FixtureProvider:
    name = "fixture"
    display_name = "Fixture"
    route = "/test"
    default_model = "fixture-default"

    def __init__(self):
        self.keys = []
        self.requests = []

    def prepare_controls(self, model, temperature, reasoning_effort, request_options):
        if temperature is not UNSET and temperature is not None:
            raise UnsupportedProviderSetting("Fixture does not support temperature.")
        return dict(request_options)

    def open_client(self, api_key):
        self.keys.append(api_key)
        return nullcontext(self)

    def send(self, client, request, *, stream=False, on_text=None, diagnostics=None):
        assert client is self
        self.requests.append((request, stream))
        text = "fixture response"
        if stream and on_text:
            on_text(text)
        return ProviderResult(text, 0, None, None)


@pytest.fixture
def fixture_provider(monkeypatch, tmp_path):
    adapter = FixtureProvider()
    monkeypatch.setitem(providers._PROVIDERS, adapter.name, adapter)
    monkeypatch.setitem(
        MODEL_REGISTRY, "fixture-model", ModelSpec(aliases=("fm", "sol"), provider=adapter.name)
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    return adapter


def test_provider_lookup(fixture_provider):
    assert providers.get_provider("openai").display_name == "OpenAI"
    assert providers.get_provider("fixture") is fixture_provider
    with pytest.raises(providers.UnknownProviderError, match="Choose from: fixture, openai"):
        providers.get_provider("unknown")


@pytest.mark.parametrize(
    "flag, template, config, model, expected_provider, expected_model",
    [
        ("openai", "fixture", "fixture", "fm", "openai", "fm"),
        (None, "openai", "fixture", "fm", "openai", "fm"),
        (None, "fixture", "openai", "sol", "fixture", "fixture-model"),
        (None, None, "openai", "fm", "openai", "fm"),
        (None, None, "fixture", "unlisted-Model", "fixture", "unlisted-Model"),
        (None, None, "fixture", None, "fixture", "fixture-default"),
        (None, None, None, "fm", "fixture", "fixture-model"),
        (None, None, None, "unlisted-Model", "openai", "unlisted-Model"),
        (None, None, None, None, "openai", "gpt-6-luna"),
    ],
)
def test_provider_precedence(
    fixture_provider,
    monkeypatch,
    tmp_path,
    flag,
    template,
    config,
    model,
    expected_provider,
    expected_model,
):
    directory = tmp_path / ".config" / "lmt"
    (directory / "templates").mkdir(parents=True)
    (directory / "templates" / "task.yaml").write_text(json.dumps({"provider": template}))
    (directory / "config.json").write_text(json.dumps({"provider": config}))
    requests = []
    monkeypatch.setattr(cli, "execute_request", lambda request, **_: requests.append(request))

    args = ["--template", "task"]
    if flag is not None:
        args += ["--provider", flag]
    if model is not None:
        args += ["--model", model]
    result = CliRunner().invoke(cli.lmt, [*args, "hello"])
    assert result.exit_code == 0, result.output
    assert len(requests) == 1
    assert (requests[0].provider, requests[0].model) == (expected_provider, expected_model)


@pytest.mark.parametrize(
    "arguments, template, config",
    [
        (["--provider", "unknown"], "openai", "openai"),
        ([], "unknown", "openai"),
        ([], None, "unknown"),
        ([], None, ["private-config-value"]),
    ],
)
def test_selected_unknown_provider_fails_without_reading_keys(
    monkeypatch, tmp_path, arguments, template, config, no_provider_or_download
):
    directory = tmp_path / ".config" / "lmt"
    (directory / "templates").mkdir(parents=True)
    (directory / "templates" / "task.yaml").write_text(json.dumps({"provider": template}))
    (directory / "config.json").write_text(json.dumps({"provider": config}))

    result = CliRunner().invoke(cli.lmt, ["-t", "task", *arguments, "hello"])

    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    assert "Unknown provider. Choose from: openai." in result.stderr
    assert "private-config-value" not in result.stderr


def test_library_prepares_provider_from_model_or_explicit_choice(fixture_provider):
    raw = prepare_request("fm", [])
    assert (raw.model, raw.provider, raw.controls) == ("fixture-model", "fixture", {})

    raw = prepare_request("fm", [], provider="openai")
    assert (raw.model, raw.provider) == ("fm", "openai")
    raw = prepare_request(provider="fixture")
    assert (raw.model, raw.provider, raw.controls) == ("fixture-default", "fixture", {})
    request = resolve_request(template=Template(provider="fixture", prompt="task"))
    assert (request.model, request.provider) == ("fixture-default", "fixture")
    assert request.controls == {}
    request = resolve_request(
        provider="openai", template=Template(provider="fixture", prompt="task")
    )
    assert (request.model, request.provider) == ("gpt-6-luna", "openai")
    assert request.controls == {"reasoning_effort": "none", "temperature": 1}


@pytest.mark.parametrize(
    "model, provider, expected_model, expected_provider",
    [
        ("SoL", "fixture", "fixture-model", "fixture"),
        ("SoL", "openai", "gpt-6.1-sol", "openai"),
        ("SoL", None, "gpt-6.1-sol", "openai"),
        ("4O", "fixture", "4O", "fixture"),
        ("gpt-6-luna", "fixture", "gpt-6-luna", "fixture"),
    ],
)
def test_model_aliases_resolve_within_selected_provider(
    fixture_provider, model, provider, expected_model, expected_provider
):
    for request in (
        prepare_request(model, [], provider=provider),
        resolve_request(prompt="task", model=model, provider=provider),
    ):
        assert (request.model, request.provider) == (expected_model, expected_provider)


def test_family_alias_versions_are_independent_across_providers(fixture_provider, monkeypatch):
    monkeypatch.setitem(
        MODEL_REGISTRY,
        "fixture-sol",
        ModelSpec(alias_family="sol", alias_version=(6, 1), provider=fixture_provider.name),
    )
    assert prepare_request("sol", provider="fixture").model == "fixture-sol"
    assert prepare_request("sol").model == "gpt-6.1-sol"


def test_provider_can_require_explicit_model(fixture_provider, monkeypatch):
    monkeypatch.setattr(fixture_provider, "default_model", None)
    with pytest.raises(UnsupportedProviderSetting, match="Fixture requires an explicit model"):
        prepare_request(provider="fixture")
    result = CliRunner().invoke(cli.lmt, ["--provider", "fixture", "hello"])
    assert result.exit_code == 1
    assert result.stderr == "Error: Fixture requires an explicit model.\n"
    assert fixture_provider.keys == fixture_provider.requests == []
    assert prepare_request("fm", provider="fixture").model == "fixture-model"


def test_opaque_openai_model_id_with_o1_suffix_keeps_system_text():
    model = "ft:gpt-4o:fixture:contains-o1:1234"
    request = resolve_request(model=model, system="System text", prompt="Task")
    assert request.model == model
    assert request.messages == [
        {"role": "system", "content": "System text"},
        {"role": "user", "content": "Task"},
    ]


def test_unsupported_provider_control_fails_before_client_setup(fixture_provider, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Provider settings must be validated before reading credentials.")

    monkeypatch.setattr(cli_output, "read_api_key", forbidden)
    result = CliRunner().invoke(cli.lmt, ["--provider", "fixture", "--temperature", "0.5", "hello"])
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == "Error: Fixture does not support temperature.\n"
    assert fixture_provider.keys == fixture_provider.requests == []


@pytest.mark.parametrize("stream", [True, False])
def test_cli_dispatches_to_selected_provider(fixture_provider, monkeypatch, stream):
    monkeypatch.setenv("FIXTURE_API_KEY", "synthetic-env-key")
    args = [] if stream else ["--no-stream"]
    result = CliRunner().invoke(cli.lmt, ["--model", "fm", *args, "-v", "hello"])
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "fixture response\n"
    assert "route=/test" in result.stderr
    assert "synthetic-env-key" not in result.output
    assert fixture_provider.keys == ["synthetic-env-key"]
    assert len(fixture_provider.requests) == 1
    request, observed_stream = fixture_provider.requests[0]
    assert request.model == "fixture-model"
    assert observed_stream is stream


def test_non_openai_estimate_unavailable_even_for_openai_model(fixture_provider, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Non-OpenAI estimates must skip tokenizer and credentials.")

    monkeypatch.setattr(estimation.tiktoken, "encoding_for_model", forbidden)
    monkeypatch.setattr(cli_output, "read_api_key", forbidden)
    estimate = estimation.estimate_request(prepare_request("gpt-4o", [], provider="fixture"))
    assert estimate.message_tokens is estimate.input_tokens is estimate.input_cost_usd is None

    result = CliRunner().invoke(
        cli.lmt, ["--model", "4o", "--provider", "fixture", "--tokens", "hello"]
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == (
        "Model: 4o\n"
        "Request input tokens and cost: unavailable\n"
        "Note: No local input estimate for provider `fixture`.\n"
    )
    assert result.stderr == ""


def test_provider_key_commands_use_selected_entry(fixture_provider, monkeypatch, tmp_path):
    monkeypatch.setenv("FIXTURE_API_KEY", "synthetic-env-key")
    key_path = tmp_path / ".config" / "lmt" / "keys.json"
    storage.write_key(key_path, "synthetic-openai-key")
    key_path.chmod(0o644)
    runner = CliRunner()
    for command, key in [("set", "synthetic-saved-key"), ("edit", "synthetic-new-key")]:
        result = runner.invoke(cli.lmt, ["key", command, "--provider", "fixture"], input=key + "\n")
        assert result.exit_code == 0, result.stderr
        assert "Your Fixture API key" in result.output
        assert key not in result.output
        assert json.loads(key_path.read_text()) == {
            "openai": "synthetic-openai-key",
            "fixture": key,
        }
        assert stat.S_IMODE(key_path.stat().st_mode) == 0o600


def test_template_editor_and_view_preserve_provider(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))

    def edit(*, filename):
        path = Path(filename)
        assert "\nprovider:\n" in path.read_text()
        path.write_text("provider: openai\nprompt: Task\n")

    monkeypatch.setattr(cli.click, "edit", edit)
    runner = CliRunner()
    added = runner.invoke(cli.lmt, ["templates", "add", "task"])
    assert added.exit_code == 0, added.output
    viewed = runner.invoke(cli.lmt, ["templates", "view", "task"])
    assert viewed.exit_code == 0, viewed.output
    assert viewed.stdout == "provider: openai\nprompt: Task\n"


def test_missing_provider_key_names_provider_and_command(fixture_provider):
    result = CliRunner().invoke(cli.lmt, ["--provider", "fixture", "hello"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert (
        result.stderr
        == "Error: You need to set your Fixture API key. Run `lmt key set --provider fixture`.\n"
    )


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "sdk_type, expected_type, status",
    [
        (openai.AuthenticationError, ProviderAuthenticationError, 401),
        (openai.RateLimitError, ProviderRateLimitError, 429),
        (openai.InternalServerError, ProviderStatusError, 503),
        (openai.APIConnectionError, ProviderConnectionError, None),
        (openai.APITimeoutError, ProviderConnectionError, None),
    ],
)
def test_openai_adapter_maps_request_and_stream_errors(stream, sdk_type, expected_type, status):
    request = httpx.Request("POST", "https://example.invalid")
    if status is not None:
        error = sdk_type(
            "private SDK payload",
            response=httpx.Response(status, request=request),
            body={"message": "  A public error.  "},
        )
    else:
        error = sdk_type(request=request)

    def failing_events():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"))])
        raise error

    def create(**kwargs):
        if kwargs["stream"]:
            return failing_events()
        raise error

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    on_text = []
    with pytest.raises(expected_type) as caught:
        providers.get_provider("openai").send(
            client, prepare_request(), stream=stream, on_text=on_text.append
        )
    assert type(caught.value) is expected_type
    assert caught.value.provider == "OpenAI"
    assert getattr(caught.value, "status_code", None) == status
    assert on_text == (["hi"] if stream else [])
    if expected_type in (ProviderRateLimitError, ProviderStatusError):
        assert str(caught.value) == "A public error."


def test_openai_adapter_result_retains_usage_and_stream_events():
    adapter = providers.get_provider("openai")
    observed = []
    usage = SimpleNamespace(total_tokens=5)
    text_event = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"))])
    usage_event = SimpleNamespace(choices=[], usage=usage)

    def events():
        yield text_event
        assert observed == ["hi"]
        yield usage_event

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: events()))
    )
    result = adapter.send(client, prepare_request(), stream=True, on_text=observed.append)
    assert result.text == "hi"
    assert result.elapsed_seconds >= 0
    assert result.usage is usage
    assert result.raw == [text_event, usage_event]


def test_openai_adapter_maps_other_sdk_errors():
    def create(**kwargs):
        raise openai.OpenAIError("Fixture SDK error.")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(ProviderError, match="Fixture SDK error") as caught:
        providers.get_provider("openai").send(client, prepare_request())
    assert caught.value.provider == "OpenAI"


def test_cli_redacts_key_from_provider_error(fixture_provider, monkeypatch):
    key = "synthetic-env-key"
    monkeypatch.setenv("FIXTURE_API_KEY", key)

    def fail(*args, **kwargs):
        raise ProviderStatusError("Fixture", 400, f"Bad request for {key}")

    monkeypatch.setattr(fixture_provider, "send", fail)
    result = CliRunner().invoke(cli.lmt, ["--provider", "fixture", "hello"])
    assert result.stderr == "Error: Bad request for [redacted]\n"
    assert key not in result.output
