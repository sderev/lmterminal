import io
import json
import sys
from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner
from pygments.token import Keyword, Name
from rich.console import Console
from rich.markdown import Markdown
from rich.syntax import PygmentsSyntaxTheme
from rich.theme import Theme

from lmterminal import cli, cli_output, storage
from lmterminal.code_themes import AlabasterStyle, resolve_code_theme
from lmterminal.estimation import InputEstimate
from lmterminal.providers.base import ProviderResult
from lmterminal.providers.openai_chat import OpenAIChatProvider
from lmterminal.resolution import resolve_request


class TerminalOutput(io.TextIOWrapper):
    def __init__(self, is_terminal):
        super().__init__(io.BytesIO(), encoding="UTF-8")
        self._is_terminal = is_terminal

    def isatty(self):
        return self._is_terminal


def _use_terminal(
    monkeypatch, *, is_terminal=True, term="xterm", tty_interactive=None, color_system=None
):
    output = TerminalOutput(is_terminal)
    monkeypatch.setattr(sys, "stdout", output)
    terminal_env = {"TERM": term}
    if tty_interactive is not None:
        terminal_env["TTY_INTERACTIVE"] = tty_interactive
    console_type = cli_output.Console
    monkeypatch.setattr(
        cli_output,
        "Console",
        lambda **kwargs: console_type(
            force_terminal=is_terminal,
            _environ=terminal_env,
            color_system=color_system,
            width=80,
            height=24,
            **kwargs,
        ),
    )
    return output


def _execute(*, prompt, **kwargs):
    request = resolve_request(prompt=prompt[0]["content"] if prompt else "Fixture request")
    return cli_output.execute_request(request, config={}, key_path=Path("unused"), **kwargs)


def _prepare_generate_response(monkeypatch):
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(object()))
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")
    monkeypatch.setattr(cli_output, "code_block_theme", lambda _config: "monokai")
    monkeypatch.setattr(cli_output, "inline_code_theme", lambda _config: "blue on black")


def test_alabaster_resolution_preserves_palette_and_installed_styles():
    assert AlabasterStyle.background_color == "#f0f0f0"
    assert AlabasterStyle.style_for_token(Keyword)["color"] == "7a3e9d"
    assert AlabasterStyle.style_for_token(Name.Function)["color"] == "325cc0"
    theme = resolve_code_theme("alabaster")
    assert isinstance(theme, PygmentsSyntaxTheme)
    assert theme.get_style_for_token(Keyword).color.triplet == (122, 62, 157)
    assert resolve_code_theme("monokai").get_style_for_token(Keyword).color is not None
    assert resolve_code_theme("ansi_dark").get_style_for_token(Keyword).color is not None


def test_generate_response_renders_configured_alabaster_and_inline_colors(monkeypatch):
    _prepare_generate_response(monkeypatch)
    monkeypatch.setattr(cli_output, "code_block_theme", lambda _config: "alabaster")
    monkeypatch.setattr(cli_output, "inline_code_theme", lambda _config: "#325cc0 on #f0f0f0")
    output = _use_terminal(monkeypatch, color_system="truecolor")
    text = 'Inline `fib`.\n\n```python\ndef fib():\n    return "hello"\n```\n'

    def send(self, **kwargs):
        kwargs["on_text"](text)
        return ProviderResult(text, 0, None, None)

    monkeypatch.setattr(OpenAIChatProvider, "send", send)
    _execute(prompt=[{"role": "user", "content": "fixture"}])
    rendered = output.buffer.getvalue().decode("UTF-8")
    assert "38;2;122;62;157;48;2;240;240;240mdef" in rendered  # Purple code on grey.
    assert "\x1b[48;2;240;240;240m" + " " * 80 + "\x1b[0m" in rendered  # Block padding.
    assert "Inline \x1b[38;2;50;92;192;48;2;240;240;240mfib\x1b[0m." in rendered


def test_unknown_code_theme_fails_before_credentials_or_provider(monkeypatch):
    _use_terminal(monkeypatch)
    monkeypatch.setattr(cli_output, "code_block_theme", lambda _config: "missing-lmt-style")

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid formatted theme must fail before credentials or provider work")

    monkeypatch.setattr(cli_output, "read_api_key", forbidden)
    monkeypatch.setattr(OpenAIChatProvider, "send", forbidden)
    with pytest.raises(click.ClickException, match="missing-lmt-style.*unavailable") as error:
        _execute(prompt=[{"role": "user", "content": "fixture"}])
    assert "code_block_theme" in error.value.format_message()
    assert "--raw" in error.value.format_message()


@pytest.mark.parametrize(
    "raw,stream,is_terminal", [(True, True, True), (False, False, True), (False, True, False)]
)
def test_plain_response_skips_theme_validation(monkeypatch, raw, stream, is_terminal):
    _prepare_generate_response(monkeypatch)
    output = _use_terminal(monkeypatch, is_terminal=is_terminal)

    def forbidden(*args, **kwargs):
        pytest.fail("Plain responses must not load or validate formatting preferences")

    monkeypatch.setattr(cli_output, "code_block_theme", forbidden)
    monkeypatch.setattr(cli_output, "inline_code_theme", forbidden)

    def send(self, **kwargs):
        if kwargs["stream"]:
            kwargs["on_text"]("hello")
        return ProviderResult("hello", 0, None, None)

    monkeypatch.setattr(OpenAIChatProvider, "send", send)
    assert (
        _execute(prompt=[{"role": "user", "content": "fixture"}], raw=raw, stream=stream)[0]
        == "hello\n"
    )
    assert output.buffer.getvalue() == (b"hello" if stream and is_terminal else b"hello\n")


def test_token_estimate_skips_response_theme_validation(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Token estimates must not load themes or credentials")

    monkeypatch.setattr(cli_output, "code_block_theme", forbidden)
    monkeypatch.setattr(cli_output, "read_api_key", forbidden)
    monkeypatch.setattr(cli_output, "estimate_request", lambda _: InputEstimate(model="gpt-5-nano"))
    result = CliRunner().invoke(cli.lmt, ["--tokens"], input="fixture")
    assert result.exit_code == 1  # Explicit unavailable estimate, independent of themes.
    assert "Request input tokens and cost: unavailable" in result.output


@pytest.mark.parametrize(
    "raw, is_terminal, term, tty_interactive",
    [
        pytest.param(True, True, "xterm", None, id="raw-terminal"),
        pytest.param(False, True, "xterm", None, id="formatted-terminal"),
        pytest.param(False, True, "dumb", None, id="dumb-terminal"),
        pytest.param(False, False, "xterm", None, id="pipe"),
        pytest.param(False, True, "xterm", "0", id="noninteractive-terminal"),
    ],
)
def test_generate_response_stream_is_visible_before_completion(
    monkeypatch, raw, is_terminal, term, tty_interactive
):
    _prepare_generate_response(monkeypatch)
    output = _use_terminal(
        monkeypatch, is_terminal=is_terminal, term=term, tty_interactive=tty_interactive
    )
    plain = raw or not is_terminal or term == "dumb" or tty_interactive == "0"
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])
        for text in ("**Hel", None, "lo**")
    ]
    checkpoints = []

    def gated_chunks():
        yield chunks[0]
        # Read the bytes beneath TextIOWrapper without flushing it. Both the real
        # request loop and Rich renderer must deliver text before asking for more.
        first_output = output.buffer.getvalue().decode("UTF-8")
        assert "Hel" in first_output
        if plain:
            assert first_output == "**Hel"
        checkpoints.append(first_output)
        yield from chunks[1:]

    def fake_create(**kwargs):
        assert kwargs["stream"] is True
        return gated_chunks()

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))

    content, response_time, response = _execute(
        prompt=[{"role": "user", "content": "hello"}],
        raw=raw,
        stream=True,
    )

    assert len(checkpoints) == 1
    assert content == "**Hello**\n"
    assert isinstance(response_time, float)
    assert response == chunks
    final_output = output.buffer.getvalue().decode("UTF-8")
    if plain:
        assert final_output == ("**Hello**" if is_terminal else "**Hello**\n")
    else:
        assert "Hello" in final_output
        assert "**Hello**" not in final_output


def test_generate_response_non_stream_preserves_plain_text_and_response(monkeypatch):
    _prepare_generate_response(monkeypatch)
    output = _use_terminal(monkeypatch)
    text = "**Hello** [world]\n"
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    def fake_create(**kwargs):
        assert kwargs["stream"] is False
        return response

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))

    content, response_time, response_payload = _execute(
        prompt=[{"role": "user", "content": "hello"}], raw=False, stream=False
    )
    output.flush()

    assert text in output.buffer.getvalue().decode("UTF-8")
    assert content == text
    assert isinstance(response_time, float)
    assert response_payload is response


def test_markdown_burst_refreshes_are_bounded_and_final_text_is_complete(monkeypatch):
    _prepare_generate_response(monkeypatch)
    output = _use_terminal(monkeypatch)
    now = [0.0]
    monkeypatch.setattr(cli_output, "monotonic", lambda: now[0])
    refreshes = []
    live_type = cli_output.Live

    class ObservedLive(live_type):
        def refresh(self):
            super().refresh()
            refreshes.append((now[0], output.buffer.getvalue()))

    monkeypatch.setattr(cli_output, "Live", ObservedLive)
    parts = ["FIRST ", *(f"part{i:03d} " for i in range(180)), "FINAL"]
    checkpoints = []

    def events():
        # Metadata and empty events must not render a response.
        yield SimpleNamespace(choices=[], usage=SimpleNamespace(total_tokens=0))
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=""))])
        assert b"FIRST" not in output.buffer.getvalue()
        for index, part in enumerate(parts):
            now[0] = index / 1000
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=part))])
            if index == 0:
                assert b"FIRST" in output.buffer.getvalue()
                assert refreshes[-1][0] == 0.0
            elif index == 50:
                # Capture visible progress while the producer still has later text.
                checkpoints.append(output.buffer.getvalue())
        assert b"FINAL" not in output.buffer.getvalue()  # Still coalesced on stream end.

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: events()))
    )
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    content, _, _ = _execute(prompt=[])

    assert content == "".join(parts) + "\n"
    assert b"FINAL" in output.buffer.getvalue()
    assert b"part049" in checkpoints[0], "Later text must be visible after 50 ms during streaming"
    # Includes Live's initial blank and final refreshes; no wall-clock threshold.
    assert 3 <= len(refreshes) <= 7
    periodic = [instant for instant, data in refreshes[1:-1] if b"FIRST" in data]
    assert all(later - earlier >= 0.05 for earlier, later in pairwise(periodic))


@pytest.mark.parametrize(
    "interruption", [RuntimeError("Synthetic interruption"), KeyboardInterrupt()]
)
def test_markdown_interruption_renders_coalesced_partial_text(monkeypatch, interruption):
    _prepare_generate_response(monkeypatch)
    output = _use_terminal(monkeypatch)
    monkeypatch.setattr(cli_output, "monotonic", lambda: 0.0)

    def events():
        for text in ("FIRST ", "PARTIAL-TAIL"):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])
        assert b"FIRST" in output.buffer.getvalue()
        assert b"PARTIAL-TAIL" not in output.buffer.getvalue()
        raise interruption

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: events()))
    )
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    expected = (
        KeyboardInterrupt if isinstance(interruption, KeyboardInterrupt) else click.ClickException
    )
    with pytest.raises(expected):
        _execute(prompt=[])
    assert b"FIRST PARTIAL-TAIL" in output.buffer.getvalue()
    restored = output.buffer.getvalue().split(b"\x1b[?1049l")
    assert len(restored) == 2
    assert restored[1].count(b"FIRST PARTIAL-TAIL") == 1


@pytest.mark.parametrize("kind", ["fence", "paragraph", "list-table"])
def test_markdown_tail_is_styled_before_completion_and_final_document_is_printed_once(
    monkeypatch, kind
):
    _prepare_generate_response(monkeypatch)
    output = _use_terminal(monkeypatch, color_system="truecolor")
    monkeypatch.setattr(cli_output, "code_block_theme", lambda _: "alabaster")
    monkeypatch.setattr(cli_output, "inline_code_theme", lambda _: "#325cc0 on #f0f0f0")
    now = [0.0]
    monkeypatch.setattr(cli_output, "monotonic", lambda: now[0])
    if kind == "fence":
        parts = ["```python\n"] + [f'def item_{n}(): return "TRACE-{n:03d}"\n' for n in range(60)]
        tail = "```\n\nCOMPLETE\n"
        palette = "38;2;122;62;157"
    elif kind == "paragraph":
        parts = [f"TRACE-{n:03d} **bold** `inline` café 漢字 " for n in range(100)]
        tail = "END\n\nA [link][late].\n\n[late]: https://example.invalid/\n"
        palette = "38;2;50;92;192;48;2;240;240;240"
    else:
        parts = [f"{n + 1}. TRACE-{n:03d} **bold** `inline`\n" for n in range(30)]
        parts += ["\n| Item | Value |\n| --- | --- |\n"]
        parts += [f"| TRACE-{n:03d} | `inline` |\n" for n in range(30, 60)]
        tail = "| A later wide column | a later wide value |\n"
        palette = "38;2;50;92;192;48;2;240;240;240"

    def events():
        yield SimpleNamespace(choices=[])
        assert output.buffer.getvalue() == b"", "Metadata must not enter the alternate screen"
        for part in parts:
            now[0] += 0.1
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=part))])
        preview = output.buffer.getvalue().decode()
        assert "TRACE-059" in preview
        assert palette in preview
        assert "\x1b[?1049l" not in preview
        # This chunk is coalesced and must still reach the canonical print.
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=tail))])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: events()))
    )
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    content, _, payload = _execute(prompt=[])
    text = "".join(parts) + tail
    assert content == text
    assert len(payload) == len(parts) + 2
    rendered = output.buffer.getvalue().decode()
    assert rendered.count("\x1b[?1049h") == rendered.count("\x1b[?1049l") == 1
    final = rendered.split("\x1b[?1049l")[1]
    expected = io.StringIO()
    console = Console(file=expected, force_terminal=True, color_system="truecolor", width=80)
    console.push_theme(Theme({"markdown.code": "#325cc0 on #f0f0f0"}))
    console.print(Markdown(text, code_theme=resolve_code_theme("alabaster")))
    # Rich assigns a random instance id to OSC-8 links; preserve the URL and styles.
    import re

    def normalize_links(value):
        return re.sub(r"id=[^;\x1b]*;", "id=LINK;", value)

    assert normalize_links(final) == normalize_links(expected.getvalue())
    for index in range(100 if kind == "paragraph" else 60):
        assert final.count(f"TRACE-{index:03d}") == 1


def test_empty_markdown_response_uses_normal_screen_only(monkeypatch):
    _prepare_generate_response(monkeypatch)
    output = _use_terminal(monkeypatch)
    monkeypatch.setattr(
        OpenAIChatProvider, "send", lambda *_, **kw: ProviderResult("", 0, None, [])
    )
    assert _execute(prompt=[])[0] == "\n"
    assert output.buffer.getvalue() == b"\n"


@pytest.mark.parametrize(
    "config_bytes, expected_config, expected_themes",
    [
        pytest.param(
            b'{"code_block_theme": "default", "inline_code_theme": "cyan", '
            b'"unrelated": {"keep": true}}\n',
            {
                "code_block_theme": "default",
                "inline_code_theme": "cyan",
                "unrelated": {"keep": True},
            },
            ("default", "cyan"),
            id="custom-themes-and-unrelated-keys",
        ),
    ],
)
def test_theme_reads_preserve_config_bytes(
    monkeypatch, tmp_path, config_bytes, expected_config, expected_themes
):
    config_path = tmp_path / "config.json"
    config_path.write_bytes(config_bytes)

    assert storage.load_config(config_path) == expected_config
    assert (
        cli_output.code_block_theme(storage.load_config(config_path)),
        cli_output.inline_code_theme(storage.load_config(config_path)),
    ) == expected_themes
    assert config_path.read_bytes() == config_bytes


def test_theme_reads_do_not_create_missing_config(monkeypatch, tmp_path):
    config_path = tmp_path / "missing" / "config.json"

    assert storage.load_config(config_path) == {}
    assert cli_output.code_block_theme(storage.load_config(config_path)) == "monokai"
    assert cli_output.inline_code_theme(storage.load_config(config_path)) == "blue on black"
    assert not config_path.exists()
    assert not config_path.parent.exists()


@pytest.mark.parametrize("source", [b'{"PRIVATE":', b'["PRIVATE"]', b"null", b"\xffPRIVATE"])
def test_invalid_config_raises_without_printing_or_changing_contents(tmp_path, capsys, source):
    config_path = tmp_path / "config.json"
    config_path.write_bytes(source)
    with pytest.raises(storage.StorageError, match="config.json") as error:
        storage.load_config(config_path)
    assert "PRIVATE" not in str(error.value)
    assert capsys.readouterr() == ("", "")
    assert config_path.read_bytes() == source


@pytest.mark.parametrize("invalid", [False, True])
def test_cli_preserves_configured_model_and_terminal_colors(monkeypatch, tmp_path, capsys, invalid):
    config_path = tmp_path / ".config" / "lmt" / "config.json"
    config_path.parent.mkdir(parents=True)
    config = {
        "default_model": "4o",
        "code_block_theme": "alabaster",
        "inline_code_theme": "#325cc0 on #f0f0f0",
    }
    source = b'{"PRIVATE":' if invalid else json.dumps(config).encode()
    config_path.write_bytes(source)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(cli_output, "read_api_key", lambda _path, _provider: "test-key")
    output = _use_terminal(monkeypatch, color_system="truecolor")
    models = []
    text = 'Inline `fib`.\n\n```python\ndef fib(): return "hello"\n```\n'

    def create(**kwargs):
        models.append(kwargs["model"])
        return iter(
            [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])]
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openai.OpenAI", lambda **_: nullcontext(client))
    cli.lmt.main(["Fixture"], standalone_mode=False)
    rendered = output.buffer.getvalue().decode()
    assert "hello" in cli.click.unstyle(rendered)
    assert "\x1b[" in rendered
    if invalid:
        assert models == [cli.DEFAULT_MODEL]
        stderr = capsys.readouterr().err
        assert stderr.count("Warning:") == 1
        assert "lmt config path" in stderr
        assert "PRIVATE" not in stderr
    else:
        assert models == ["gpt-4o"]
        assert "38;2;122;62;157;48;2;240;240;240mdef" in rendered
        assert "Inline \x1b[38;2;50;92;192;48;2;240;240;240mfib\x1b[0m." in rendered
        assert capsys.readouterr().err == ""
    assert config_path.read_bytes() == source
