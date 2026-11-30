import io
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from click.exceptions import BadParameter
from click.testing import CliRunner

from lmterminal import cli, cli_output
from lmterminal.request_options import DEFAULT_MODEL, prepare_request


class UnreadableInput(io.BytesIO):
    def read(self, size=-1):
        if size == 0:
            return b""
        pytest.fail("Must not read stdin")

    read1 = read


def test_top_level_help_points_to_prompt_controls():
    result = CliRunner().invoke(cli.lmt, ["--help"])
    assert result.exit_code == 0
    assert "lmt prompt --help" in result.output
    assert "--reasoning-effort" in result.output
    assert "model-dependent" in result.output
    assert "lmt prompt config ..." in result.output


@pytest.mark.parametrize(
    "command, resource",
    [
        ("config", "config.json"),
        ("key", "keys.json"),
        ("templates", "templates"),
        ("template", "templates"),
    ],
)
def test_resource_paths_do_not_read_or_create(
    no_provider_or_download, monkeypatch, tmp_path, command, resource
):
    home = tmp_path / "home with spaces"
    monkeypatch.setenv("HOME", str(home))
    directory = home / ".config" / "lmt"

    def forbidden(*args, **kwargs):
        pytest.fail("Path commands must not read resources or open an editor/provider")

    for module, names in [
        (
            cli,
            (
                "load_config",
                "load_template",
                "list_templates",
                "read_stored_api_key",
                "execute_request",
            ),
        ),
        (cli_output, ("read_api_key",)),
        (cli.click, ("edit",)),
    ]:
        for name in names:
            monkeypatch.setattr(module, name, forbidden)

    runner = CliRunner()
    for seeded in (False, True):
        if seeded:
            (directory / "templates").mkdir(parents=True)
            contents = {
                directory / "config.json": b"{invalid JSON\n",
                directory / "keys.json": b"[invalid keys\n",
                directory / "templates" / "fixture.yaml": b"prompt: [invalid YAML\n",
            }
            for path, content in contents.items():
                path.write_bytes(content)
        result = runner.invoke(cli.lmt, [command, "path"], input=UnreadableInput())
        assert result.exit_code == 0, result.output
        assert result.stdout_bytes == f"{directory / resource}\n".encode()
        assert result.stderr == ""
        if seeded:
            assert {path: path.read_bytes() for path in contents} == contents
        else:
            assert not home.exists()


@pytest.mark.parametrize(
    "words, word_index, expected",
    [
        ("lmt ", 1, ["config", "key", "models", "prompt", "template", "templates"]),
        ("lmt con", 1, ["config"]),
        ("lmt tem", 1, ["template", "templates"]),
        ("lmt mo", 1, ["models"]),
        ("lmt config ", 2, ["path"]),
        ("lmt key ", 2, ["edit", "path", "set"]),
        ("lmt --tex", 1, ["--text"]),
        ("lmt prompt --tex", 2, ["--text"]),
    ],
)
def test_shell_command_and_option_completion(shell_completion, words, word_index, expected):
    assert shell_completion(words, word_index) == expected


@pytest.mark.parametrize("command", ["lmt", "lmt prompt"])
@pytest.mark.parametrize("previous", ["", "--template=translate "])
def test_joined_reasoning_option_shell_completion(
    shell_completion, completion_shell, command, previous
):
    words = f"{command} {previous}--reasoning-effort=no"
    expected = "--reasoning-effort=none"
    if completion_shell == "bash":
        words = words.replace("=", "\n=\n")
        expected = "none"
    assert shell_completion(words, len(words.split()) - 1) == [expected]


def test_no_arguments_reads_terminal_input(no_provider_or_download, monkeypatch):
    stdin = io.StringIO("Typed prompt\n")
    stdout = io.StringIO()
    monkeypatch.setattr(stdin, "isatty", lambda: True)
    monkeypatch.setattr(stdout, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    requests = []
    monkeypatch.setattr(cli, "execute_request", lambda request, **kwargs: requests.append(request))

    cli.lmt.main(args=[], prog_name="lmt", standalone_mode=False)

    assert len(requests) == 1
    assert requests[0].messages[-1]["content"] == "Typed prompt\n"
    assert "press Ctrl+D" in stdout.getvalue()


@pytest.mark.parametrize(
    "args,stdin",
    [
        ([], ""),
        ([], " \t\n"),
        (["--tokens"], ""),
        (["--system", "System", "--emoji"], ""),
        (["--text", " \n", " \t"], ""),
    ],
)
def test_empty_prompt_fails_before_credentials_or_execution(
    no_provider_or_download, monkeypatch, args, stdin
):
    def forbidden(*args, **kwargs):
        pytest.fail("Empty input must fail before execution or estimation")

    monkeypatch.setattr(cli, "execute_request", forbidden)
    monkeypatch.setattr(cli, "display_tokens_count_and_cost", forbidden)
    result = CliRunner().invoke(cli.lmt, args, input=stdin)
    assert result.exit_code == 2
    assert result.stdout == ""
    assert (
        "Prompt is empty. Supply prompt text, --text, stdin, or a template task." in result.stderr
    )


@pytest.mark.parametrize(
    "source,args,model",
    [
        (b'{"default_model": "sol", "PRIVATE":', [], DEFAULT_MODEL),
        (b'["PRIVATE"]', ["-m", "4o"], "gpt-4o"),
        (b"\xffPRIVATE", ["--raw"], DEFAULT_MODEL),
    ],
)
def test_invalid_config_warns_once_and_uses_defaults(monkeypatch, tmp_path, source, args, model):
    directory = tmp_path / ".config" / "lmt"
    directory.mkdir(parents=True)
    config_path = directory / "config.json"
    config_path.write_bytes(source)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hello"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    result = CliRunner().invoke(cli.lmt, ["--no-stream", *args, "Hello"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "Hello\n"
    assert result.stderr.count("Warning:") == 1
    assert "Using defaults. Run `lmt config path` to locate it." in result.stderr
    assert "PRIVATE" not in result.stderr
    assert calls[0]["model"] == model
    assert config_path.read_bytes() == source


def test_prompt_help_explains_reasoning_default_and_debug_disclosure():
    result = CliRunner().invoke(cli.lmt, ["prompt", "--help"])
    assert result.exit_code == 0
    output = " ".join(result.output.split())
    assert "none to disable reasoning where supported" in output
    assert "CLI > template > saved default_model > package gpt-6-luna" in output
    assert "Without a CLI/template/saved model or effort, use gpt-6-luna with none" in output
    assert "selected models retain their provider default when effort is omitted" in output
    assert "[none|minimal|low|medium|high|xhigh|max]" in output
    assert "Print prompts, model and requested temperature to stderr" in output


@pytest.mark.parametrize(
    "alias, canonical",
    [
        ("gpt-3.5-turbo", "gpt-3.5-turbo"),
        ("3.5", "gpt-3.5-turbo"),
        ("gpt-4", "gpt-4"),
        ("4", "gpt-4"),
        ("gpt4", "gpt-4"),
        ("gpt-4-turbo", "gpt-4-turbo"),
        ("4t", "gpt-4-turbo"),
        ("4-turbo", "gpt-4-turbo"),
        ("gpt4-turbo", "gpt-4-turbo"),
        ("gpt-4o", "gpt-4o"),
        ("4o", "gpt-4o"),
        ("gpt-4o-2024-05-13", "gpt-4o-2024-05-13"),
        ("gpt-4o-2024-08-06", "gpt-4o-2024-08-06"),
        ("gpt-4o-2024-11-20", "gpt-4o-2024-11-20"),
        ("gpt-4o-mini", "gpt-4o-mini"),
        ("4o-mini", "gpt-4o-mini"),
        ("4omini", "gpt-4o-mini"),
        ("4om", "gpt-4o-mini"),
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini-2024-07-18"),
        ("o1", "o1"),
        ("o1-2024-12-17", "o1-2024-12-17"),
        ("gpt-4.1", "gpt-4.1"),
        ("4.1", "gpt-4.1"),
        ("gpt-4.1-2025-04-14", "gpt-4.1-2025-04-14"),
        ("gpt-4.1-mini", "gpt-4.1-mini"),
        ("gpt-4.1-mini-2025-04-14", "gpt-4.1-mini-2025-04-14"),
        ("gpt-4.1-nano", "gpt-4.1-nano"),
        ("4.1-nano", "gpt-4.1-nano"),
        ("gpt-4.1-nano-2025-04-14", "gpt-4.1-nano-2025-04-14"),
        ("o3", "o3"),
        ("o3-2025-04-16", "o3-2025-04-16"),
        ("o3-mini", "o3-mini"),
        ("o3-mini-2025-01-31", "o3-mini-2025-01-31"),
        ("o4-mini", "o4-mini"),
        ("o4-mini-2025-04-16", "o4-mini-2025-04-16"),
    ],
)
def test_request_resolution_canonicalizes_model_aliases(alias, canonical):
    assert cli.resolve_request(model=alias, prompt="Hello").model == canonical


def test_invalid_model_name_fails_before_reading_input():
    result = CliRunner().invoke(
        cli.lmt, ["--model", "invalid model", "hello"], input=UnreadableInput()
    )
    assert result.exit_code == 2, result.output
    assert "Model names must not contain whitespace." in result.stderr


@pytest.mark.parametrize(
    "value",
    [
        None,
        0,
        0.5,
        1.0,
        1,
        2,
    ],
)
def test_validate_temperature(value):
    assert cli.validate_temperature(None, None, value) == value


@pytest.mark.parametrize("value", [-0.1, 2.1])
def test_validate_temperature_invalid(value):
    with pytest.raises(BadParameter):
        cli.validate_temperature(None, None, value)


@pytest.mark.parametrize(
    "args, expected_prompt, stream",
    [
        ([], "piped input\n", True),
        (["--rich"], "piped input\n", True),
        (["prompt", "--raw", "Summarize"], "piped input\n\n___\nSummarize", True),
        (["--no-stream"], "piped input\n", False),
        (["prompt", "--no-stream", "Summarize"], "piped input\n\n___\nSummarize", False),
    ],
)
def test_piped_prompt_preserves_stream_choice(monkeypatch, tmp_path, args, expected_prompt, stream):
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        if kwargs["stream"]:
            return iter(
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])
                for text in ("Hel", "lo")
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hello"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))

    result = CliRunner().invoke(
        cli.lmt, args, input="piped input\n", env={"TERM": "xterm", "FORCE_COLOR": "1"}
    )

    assert result.exit_code == 0, result.output
    assert result.stdout == "Hello\n"
    assert calls == [
        {
            "messages": [
                {"role": "user", "content": expected_prompt},
            ],
            "model": DEFAULT_MODEL,
            "reasoning_effort": "none",
            "temperature": 1,
            "n": 1,
            "stream": stream,
        }
    ]


@pytest.mark.parametrize("command", [[], ["prompt"]])
@pytest.mark.parametrize("no_stream", [False, True])
@pytest.mark.parametrize("model, effort", [("5.4", "high"), ("6-luna", "none"), ("6.1-sol", "max")])
def test_prompt_request_controls(monkeypatch, tmp_path, command, no_stream, model, effort):
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        if kwargs["stream"]:
            return iter(
                [
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))]
                    ),
                    SimpleNamespace(choices=[]),
                ]
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    args = command + [
        "-m",
        model,
        "--reasoning-effort",
        effort,
        "-o",
        "verbosity=low",
        "-o",
        "max_completion_tokens=100",
    ]
    if no_stream:
        args += ["--no-stream"]
    else:
        args += ["-o", "stream_options.include_usage=true"]
    result = CliRunner().invoke(cli.lmt, args, input="hi")
    assert result.exit_code == 0, result.output
    assert result.stdout == "hello\n"
    call = calls[0]
    assert call["model"] == f"gpt-{model}"
    assert call["reasoning_effort"] == effort
    assert call["verbosity"] == "low"
    assert call["max_completion_tokens"] == 100
    if effort == "none":
        assert call["temperature"] == 1
    else:
        assert "temperature" not in call
    if not no_stream:
        assert call["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("no_stream", [False, True], ids=["stream", "nonstream"])
@pytest.mark.parametrize(
    "text,expected",
    [
        pytest.param("**Hello**", b"**Hello**\n", id="missing-lf"),
        pytest.param("Hello\n", b"Hello\n", id="one-lf"),
        pytest.param("Hello\n\n", b"Hello\n\n", id="two-lfs"),
        pytest.param("Hello \t", b"Hello \t\n", id="whitespace-tail"),
        pytest.param("", b"\n", id="empty"),
        pytest.param(None, b"\n", id="tool-only"),
    ],
)
def test_redirected_response_preserves_text_and_final_lf(
    monkeypatch, tmp_path, no_stream, text, expected
):
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")
    tool_calls = [{"type": "function", "function": {"name": "lookup", "arguments": "{}"}}]

    def create(**kwargs):
        assert kwargs["stream"] is not no_stream
        message = SimpleNamespace(content=text, tool_calls=tool_calls if text is None else [])
        if kwargs["stream"]:
            return iter(
                [
                    SimpleNamespace(choices=[SimpleNamespace(delta=message)]),
                    SimpleNamespace(choices=[]),
                ]
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    path = tmp_path / "response.txt"
    with path.open("w", encoding="UTF-8") as output:
        monkeypatch.setattr(sys, "stdout", output)
        args = ["--raw", "fixture"] + (["--no-stream"] if no_stream else [])
        cli.lmt.main(args, standalone_mode=False)
        # Read without flushing on behalf of the renderer.
        assert path.read_bytes() == expected


def test_redirected_failed_stream_keeps_partial_output(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")

    def events():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="partial"))])
        raise RuntimeError("fixture stream failure")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: events()))
    )
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    path = tmp_path / "response.txt"
    with path.open("w", encoding="UTF-8") as output:
        monkeypatch.setattr(sys, "stdout", output)
        with pytest.raises(SystemExit) as error:
            cli.lmt.main(["fixture"])
        assert error.value.code == 1
        assert path.read_bytes() == b"partial"
    assert "fixture stream failure" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option, message",
    [
        ("stream=true", "reserved"),
        ("n=2", "reserved"),
        ("temperature=0.9", "--temperature"),
        ("reasoning_effort=low", "--reasoning-effort"),
        ("extra_body.stream=true", "reserved"),
        ("verbosity", "key=value"),
        ("stream_options..include_usage=true", "empty path segments"),
    ],
)
def test_option_errors_are_cli_errors(monkeypatch, option, message):
    monkeypatch.setattr(
        cli_output, "read_api_key", lambda _path, _provider: pytest.fail("Must not read a key")
    )
    result = CliRunner().invoke(cli.lmt, ["-o", option], input="hi")
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize("temperature", ["0.3", "1"])
def test_cli_rejects_incompatible_sampling_before_key_read(monkeypatch, temperature):
    monkeypatch.setattr(
        cli_output, "read_api_key", lambda _path, _provider: pytest.fail("Must not read a key")
    )
    result = CliRunner().invoke(
        cli.lmt, ["-m", "gpt-5-nano", "--temperature", temperature], input="hi"
    )
    assert result.exit_code == 2
    assert "Temperature is not supported" in result.output


@pytest.mark.parametrize(
    "template_model, config, args, default_map, model, controls",
    [
        ("gpt-4o", {"default_model": "sol"}, [], None, "gpt-4o", {"temperature": 1}),
        ("gpt-4o", {"default_model": []}, ["-m", "gpt-6-luna"], None, "gpt-6-luna", {}),
        ("luna", {"default_model": "sol"}, [], None, "gpt-6-luna", {}),
        ("gpt-5.6", {}, [], None, "gpt-5.6-sol", {}),
        (
            "gpt-4o",
            {"default_model": "sol"},
            [],
            {"prompt": {"temperature": 0.7}},
            "gpt-4o",
            {"temperature": 0.7},
        ),
        (None, {}, [], None, "gpt-6-luna", {"reasoning_effort": "none", "temperature": 1}),
        (
            None,
            {},
            ["--reasoning-effort", "high"],
            None,
            "gpt-6-luna",
            {"reasoning_effort": "high"},
        ),
        (
            "gpt-4o",
            {"default_model": "sol"},
            [],
            {"prompt": {"model": "luna", "reasoning_effort": "low"}},
            "gpt-6-luna",
            {"reasoning_effort": "low"},
        ),
        (
            None,
            {"default_model": None},
            [],
            None,
            "gpt-6-luna",
            {"reasoning_effort": "none", "temperature": 1},
        ),
        (None, {"default_model": "SoL"}, [], None, "gpt-6.1-sol", {}),
        (None, {"default_model": "GPT-6-LUNA"}, [], None, "gpt-6-luna", {}),
        (
            None,
            {"default_model": "luna"},
            ["--reasoning-effort", "none", "--temperature", "0.7"],
            None,
            "gpt-6-luna",
            {"reasoning_effort": "none", "temperature": 0.7},
        ),
        ("gpt-4o", {"default_model": []}, [], None, "gpt-4o", {"temperature": 1}),
    ],
)
def test_cli_model_precedence_preserves_defaults_provenance(
    monkeypatch, tmp_path, template_model, config, args, default_map, model, controls
):
    directory = tmp_path / ".config" / "lmt"
    directory.mkdir(parents=True)
    config_path = directory / "config.json"
    original = json.dumps(config).encode()
    config_path.write_bytes(original)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "fixture.yaml").write_text(
        f'system: "Reply concisely. "\nprompt: "Translate: "\nmodel: {template_model or "null"}\n',
        encoding="UTF-8",
    )
    monkeypatch.setattr(cli, "_template_directory", lambda: tmp_path)
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    result = CliRunner().invoke(
        cli.lmt,
        ["--template", "fixture", "--no-stream", *args],
        input="hi",
        default_map=default_map,
    )
    assert result.exit_code == 0, result.output
    assert calls == [
        dict(
            messages=[
                {"role": "system", "content": "Reply concisely. "},
                {"role": "user", "content": "hi\n___\nTranslate: "},
            ],
            model=model,
            n=1,
            stream=False,
            **controls,
        )
    ]
    assert config_path.read_bytes() == original


@pytest.mark.parametrize(
    "value",
    [
        "",
        " \t",
        " sol ",
        {"SYNTHETIC": True},
    ],
)
def test_selected_invalid_saved_model_precedes_stdin_key_and_estimation(
    no_provider_or_download, monkeypatch, tmp_path, value
):
    directory = tmp_path / ".config" / "lmt"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(
        json.dumps({"default_model": value, "private": "SYNTHETIC"}), encoding="UTF-8"
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid selected model must fail before generation or estimation")

    monkeypatch.setattr(cli, "execute_request", forbidden)
    monkeypatch.setattr(cli, "display_tokens_count_and_cost", forbidden)
    result = CliRunner().invoke(cli.lmt, ["Hello"], input=UnreadableInput())
    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    assert result.stderr.endswith(
        "Error: Invalid `default_model` in config.json. "
        "Use `lmt models` for registered model names and aliases.\n"
    )
    assert "SYNTHETIC" not in result.stderr
    assert not (directory / "keys.json").exists()


def test_saved_luna_sampling_requires_none_and_inherits_template_controls(
    no_provider_or_download, monkeypatch, tmp_path
):
    directory = tmp_path / ".config" / "lmt"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text('{"default_model": "luna"}', encoding="UTF-8")
    requests = []
    monkeypatch.setattr(cli, "execute_request", lambda request, **kw: requests.append(request))
    runner = CliRunner()
    result = runner.invoke(cli.lmt, ["--temperature", "0.7", "Hello"], input=UnreadableInput())
    assert result.exit_code == 2, result.output
    assert "Temperature is not supported for `gpt-6-luna`" in result.stderr
    assert requests == []

    (directory / "templates").mkdir()
    (directory / "templates" / "sampling.yaml").write_text(
        "model: null\nreasoning_effort: none\ntemperature: 0.7\n", encoding="UTF-8"
    )
    result = runner.invoke(cli.lmt, ["-t", "sampling", "Hello"])
    assert result.exit_code == 0, result.output
    assert len(requests) == 1
    assert requests[0].model == "gpt-6-luna"
    assert requests[0].controls == {"reasoning_effort": "none", "temperature": 0.7}


@pytest.mark.parametrize(
    "model, effort",
    [("6-luna", "minimal"), ("6.1-sol", "none"), ("6-astra", "none")],
)
def test_cli_current_effort_errors_before_key_read(monkeypatch, model, effort):
    monkeypatch.setattr(
        cli_output, "read_api_key", lambda _path, _provider: pytest.fail("Must not read a key")
    )
    result = CliRunner().invoke(cli.lmt, ["-m", model, "--reasoning-effort", effort, "hello"])
    assert result.exit_code == 2
    assert f"Reasoning effort `{effort}` is not supported" in result.output
    assert "Use --reasoning-effort with one of:" in result.output


def test_cli_max_uses_shared_policy(monkeypatch):
    monkeypatch.setattr(
        cli_output, "read_api_key", lambda _path, _provider: pytest.fail("Must not read a key")
    )
    result = CliRunner().invoke(
        cli.lmt, ["-m", "6-luna", "--reasoning-effort", "max", "--temperature", "0.3", "hello"]
    )
    assert result.exit_code == 2
    assert "Temperature is not supported for `gpt-6-luna`" in result.output


@pytest.mark.parametrize(
    "values",
    [
        ("verbosity=low", "verbosity=high"),
        ("response_format=text", "response_format.type=json_object"),
    ],
)
def test_option_duplicates_and_conflicts(values):
    with pytest.raises(BadParameter):
        cli.parse_request_options(None, None, values)


def test_conditional_temperature_help():
    result = CliRunner().invoke(cli.lmt, ["prompt", "--help"])
    assert result.exit_code == 0
    assert "defaults to 1 where supported" in " ".join(result.output.split())
    assert "unverified" in result.output
    assert "[default: 1]" not in result.output


@pytest.mark.parametrize("provider_rejects", [False, True])
def test_unverified_cli_and_library_controls_reach_provider(monkeypatch, provider_rejects):
    import httpx
    import openai

    from lmterminal import gpt_integration

    calls = []
    error = openai.BadRequestError(
        "sampling rejected",
        response=httpx.Response(400, request=httpx.Request("POST", "https://example.invalid")),
        body={"message": "sampling rejected"},
    )

    def create(**kwargs):
        calls.append(kwargs)
        if provider_rejects:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="pong"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")
    cli_result = CliRunner().invoke(
        cli.lmt,
        [
            "-m",
            "5.6",
            "--no-stream",
            "--temperature",
            "1",
            "--reasoning-effort",
            "none",
            "-o",
            "top_p=0.9",
            "-o",
            "extra_body.logprobs=true",
        ],
        input="hello",
    )
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": "hello"}]
    options = {"top_p": 0.9, "extra_body": {"logprobs": True}}
    if provider_rejects:
        assert cli_result.exit_code == 1
        assert "sampling rejected" in cli_result.output
        with pytest.raises(openai.BadRequestError) as raised:
            gpt_integration.send_prepared_request(
                client,
                prepare_request(
                    "gpt-5.6",
                    messages,
                    temperature=1,
                    reasoning_effort="none",
                    request_options=options,
                ),
            )
        assert raised.value is error
    else:
        assert cli_result.exit_code == 0, cli_result.output
        assert cli_result.stdout == "pong\n"
        assert (
            gpt_integration.send_prepared_request(
                client,
                prepare_request(
                    "gpt-5.6",
                    messages,
                    temperature=1,
                    reasoning_effort="none",
                    request_options=options,
                ),
            )[0]
            == "pong"
        )
    expected = dict(
        model="gpt-5.6-sol",
        n=1,
        stream=False,
        temperature=1,
        reasoning_effort="none",
        **options,
    )
    assert calls == [
        dict(messages=[{"role": "user", "content": "hello"}], **expected),
        dict(messages=messages, **expected),
    ]


@pytest.mark.parametrize("fails", [False, True])
def test_cli_closes_its_client_after_success_or_stream_failure(monkeypatch, fails):
    closed = []
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "synthetic-key")

    def events():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="part"))])
        if fails:
            raise RuntimeError("synthetic interrupted stream")

    class Client:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: events()))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

    monkeypatch.setattr("openai.OpenAI", lambda **_: Client())
    result = CliRunner().invoke(cli.lmt, ["--raw", "Task"], input="")
    assert result.exit_code == (1 if fails else 0)
    assert result.stdout == ("part" if fails else "part\n")
    assert closed == [True]
