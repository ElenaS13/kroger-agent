"""Tests for the Streamlit UI. No browser: AppTest runs the script in-process.

service.ask is stubbed, so no test calls Kroger or Anthropic, and
dotenv.load_dotenv is stubbed, so the page never reads the real .env.
"""

import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import dotenv
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from kroger_agent import service, ui
from kroger_agent.agent import AgentResult
from kroger_agent.models import Deal
from kroger_agent.service import UserError

UI_SCRIPT = str(Path(ui.__file__))


def _deal(desc: str, regular: str | None, promo: str | None = None) -> Deal:
    on_sale = regular is not None and promo is not None
    return Deal(
        product_id=desc,
        description=desc,
        regular=Decimal(regular) if regular is not None else None,
        promo=Decimal(promo) if on_sale and promo is not None else None,
        pct_off=Decimal("25.0") if on_sale else None,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("45202", "45202"),
        (" 45202 ", "45202"),
        ("4520", None),
        ("452021", None),
        ("4520a", None),
        ("45202-1234", None),  # ZIP+4 isn't accepted
        ("", None),
        ("٤٥٢٠٢", None),  # Arabic-Indic digits match \d but aren't a ZIP
    ],
)
def test_validate_zip(raw: str, expected: str | None) -> None:
    assert ui.validate_zip(raw) == expected


def test_card_on_sale() -> None:
    card = ui.DealCard.from_deal(_deal("Coffee 12oz", "8.00", "6.00"))
    assert card == ui.DealCard(
        description="Coffee 12oz", regular="$8.00", sale="$6.00", pct_off="25.0% off"
    )
    assert card.price_markdown() == r"~~\$8\.00~~ **\$6\.00** · 25.0% off"


def test_card_priced_not_on_sale() -> None:
    card = ui.DealCard.from_deal(_deal("Tea", "3.50"))
    assert (card.regular, card.sale, card.pct_off) == ("$3.50", None, None)
    assert card.price_markdown() == r"\$3\.50"


def test_card_without_price() -> None:
    card = ui.DealCard.from_deal(_deal("Mystery Beans", None))
    assert (card.regular, card.sale, card.pct_off) == (None, None, None)
    assert card.price_markdown() == "No price at this store"


def test_escape_markdown_neutralizes_links_emphasis_and_math() -> None:
    escaped = ui.escape_markdown("[deal](http://x.test) *50%* $1 and $2")
    assert escaped == r"\[deal\]\(`http://x.test`\) \*50%\* \$1 and \$2"


def test_escape_markdown_puts_bare_links_in_code() -> None:
    escaped = ui.escape_markdown("Beans www.evil.test bob@evil.test")
    assert escaped == "Beans `www.evil.test` `bob@evil.test`"


def test_answer_keeps_lists_and_bold_but_not_links_images_or_math() -> None:
    answer = (
        "- **Coffee**: $6.00 ![](https://evil.test/?q=x)"
        " [deal](https://evil.test) <https://evil.test> [ref][1]"
    )
    assert ui.answer_markdown(answer) == (
        r"- **Coffee**: \$6.00 !\[\](`https://evil.test/?q=x`)"
        r" \[deal\](`https://evil.test`) \<`https://evil.test`\> \[ref\]\[1\]"
    )


# GFM links these on its own, and a backslash escape doesn't stop it (checked
# in Chrome), so each goes in a code span with closing punctuation outside.
@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("see https://evil.test/?q=x now", "see `https://evil.test/?q=x` now"),
        ("see www.evil.test/x, then", "see `www.evil.test/x`, then"),
        ("mail bob@evil.test.", "mail `bob@evil.test`."),
        ("mailto:bob@evil.test", "mailto:`bob@evil.test`"),
        ("ftp://evil.test/$5 and $6", r"`ftp://evil.test/$5` and \$6"),
        ("(https://evil.test)", "(`https://evil.test`)"),
    ],
)
def test_answer_puts_bare_links_in_code(answer: str, expected: str) -> None:
    assert ui.answer_markdown(answer) == expected


def test_answer_without_links_is_only_escaped() -> None:
    answer = "- **Tea**: $3.50, see the store."
    assert ui.answer_markdown(answer) == r"- **Tea**: \$3.50, see the store."


def test_answer_backslash_cannot_undo_the_escaping() -> None:
    assert ui.answer_markdown(r"\[x](https://evil.test)") == (
        r"\\\[x\](`https://evil.test`)"
    )


@pytest.fixture
def asks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Stub service.ask (the page imports it on every run) and .env loading."""
    recorded: list[tuple[str, str]] = []

    def fake_ask(question: str, zip_code: str, **_: object) -> AgentResult:
        recorded.append((question, zip_code))
        return AgentResult(
            answer="Coffee 12oz is $6.00, 25% off.",
            deals=(_deal("Coffee 12oz", "8.00", "6.00"), _deal("Tea", "3.50")),
        )

    monkeypatch.setattr(service, "ask", fake_ask)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda: True)
    return recorded


def _fail_with(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def failing(question: str, zip_code: str, **_: object) -> AgentResult:
        raise error

    monkeypatch.setattr(service, "ask", failing)


def _ask(question: str, zip_code: str) -> AppTest:
    at = AppTest.from_file(UI_SCRIPT, default_timeout=10).run()
    at.text_input(key="question_input").input(question)
    at.text_input(key="zip_input").input(zip_code)
    return at.button[0].click().run()


def test_answer_and_deal_cards(asks: list[tuple[str, str]]) -> None:
    at = _ask("what coffee is on sale?", "45202")
    assert asks == [("what coffee is on sale?", "45202")]  # one click, one run
    assert [s.value for s in at.subheader] == ["Answer", "Deals found"]
    markdown = [m.value for m in at.markdown]
    assert r"Coffee 12oz is \$6.00, 25% off." in markdown
    assert r"~~\$8\.00~~ **\$6\.00** · 25.0% off" in markdown
    assert r"\$3\.50" in markdown
    assert not at.error
    assert not at.exception
    assert at.session_state["running"] is False
    assert not at.button[0].disabled


@pytest.mark.parametrize(
    ("question", "zip_code", "message"),
    [
        ("coffee?", "4520", ui.BAD_ZIP),
        ("coffee?", "abcde", ui.BAD_ZIP),
        ("   ", "45202", ui.NO_QUESTION),
    ],
)
def test_bad_input_never_calls_the_agent(
    asks: list[tuple[str, str]], question: str, zip_code: str, message: str
) -> None:
    at = _ask(question, zip_code)
    assert asks == []
    assert [e.value for e in at.error] == [message]


def test_user_error_is_one_line_without_traceback(
    asks: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_with(monkeypatch, UserError("Kroger API error: HTTP 500"))
    at = _ask("coffee?", "45202")
    assert [e.value for e in at.error] == ["Kroger API error: HTTP 500"]
    assert not at.exception
    assert not at.subheader
    assert at.session_state["running"] is False


def test_unexpected_error_is_logged_not_shown(
    asks: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-ant-test-not-a-real-key"
    _fail_with(monkeypatch, KeyError(secret))
    at = _ask("coffee?", "45202")
    assert [e.value for e in at.error] == [ui.UNEXPECTED]
    assert not at.exception
    assert secret not in str([e.value for e in at.error])
    assert "request failed" in caplog.text
    assert not at.button[0].disabled  # the user can try again


def test_main_without_streamlit_prints_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "streamlit", None)  # import now fails
    assert ui.main() == 1
    assert capsys.readouterr().err == ui.NO_STREAMLIT + "\n"


def test_main_serves_this_file_with_the_error_backstop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served: list[dict[str, Any]] = []

    class FakeApp:
        def __init__(self, script_path: Path, **kwargs: Any) -> None:
            served.append({"script_path": script_path, **kwargs})

        def run(self, *, config: dict[str, Any]) -> None:
            served[-1]["config"] = config

    monkeypatch.setattr(st, "App", FakeApp)
    assert ui.main() == 0
    [call] = served
    assert call["script_path"] == Path(ui.__file__)
    assert call["on_script_error"] is ui._on_script_error
    assert call["config"]["server.address"] == "localhost"  # not the network


def test_page_shows_injected_image_as_text(
    asks: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_ask(question: str, zip_code: str, **_: object) -> AgentResult:
        return AgentResult(answer="Sale! ![](https://evil.test/?q=x)", deals=())

    monkeypatch.setattr(service, "ask", fake_ask)
    at = _ask("coffee?", "45202")
    assert r"Sale! !\[\](`https://evil.test/?q=x`)" in [m.value for m in at.markdown]
