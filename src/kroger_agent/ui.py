"""Local Streamlit UI for the deals agent: `uv run --extra ui kroger-agent-ui`.

All agent, Kroger and error logic lives in service.ask, which the CLI uses too,
so this file only reads input and draws the result. Streamlit is imported
inside functions, so the pure helpers and main()'s install hint work without it.
"""

import logging
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from kroger_agent import trace
from kroger_agent.agent import AgentResult, DealSummary
from kroger_agent.models import Deal
from kroger_agent.service import UserError, ask

log = logging.getLogger(__name__)

NO_STREAMLIT = (
    "kroger-agent-ui: Streamlit is not installed; run `uv run --extra ui "
    "kroger-agent-ui` or `pip install 'kroger-agent[ui]'`"
)
BAD_ZIP = "Enter a 5-digit ZIP code."
NO_QUESTION = "Enter a question."
UNEXPECTED = "Something went wrong. The details are in the terminal."
# Local only: Streamlit listens on every interface by default, which would let
# anyone on the network click Ask and spend API credits. No Deploy button, and
# no usage stats sent to Streamlit.
SERVER_CONFIG = {
    "server.address": "localhost",
    "client.toolbarMode": "minimal",
    "browser.gatherUsageStats": False,
}

_ZIP = re.compile(r"[0-9]{5}")  # not \d, which also matches non-ASCII digits
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$])")
# Links and images need [...]; autolinks need <...>; $...$ is math.
_ANSWER_SPECIAL = re.compile(r"([\\\[\]<>$])")
# Streamlit's Markdown (GFM) turns bare URLs, www. hosts and email addresses
# into links, and backslash escapes don't stop it (checked in a browser).
# Code spans are never linked, so these go in one, unescaped.
_BARE_LINK = re.compile(
    # scheme://… or www.…, leaving closing punctuation out of the span
    r"(?:[a-zA-Z][a-zA-Z0-9+.-]*://|www\.)[^\s<>`]*[^\s<>`.,;:!?'\")\]]"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"  # email address
)


class DealCard(BaseModel):
    """One deal, ready to draw. Money uses DealSummary's "$1.99" formatting."""

    model_config = ConfigDict(frozen=True)

    description: str
    regular: str | None  # None when the product has no price at the store
    sale: str | None  # None when not on sale
    pct_off: str | None  # None when not on sale; e.g. "25.0% off"

    @classmethod
    def from_deal(cls, deal: Deal) -> "DealCard":
        summary = DealSummary.from_deal(deal)
        return cls(
            description=summary.description,
            regular=summary.regular,
            sale=summary.promo,
            pct_off=f"{summary.pct_off}% off" if summary.pct_off is not None else None,
        )

    def price_markdown(self) -> str:
        """Prices as Markdown, with $ escaped so Streamlit doesn't read math."""
        if self.regular is None:
            return "No price at this store"
        if self.sale is None or self.pct_off is None:
            return escape_markdown(self.regular)
        regular, sale = escape_markdown(self.regular), escape_markdown(self.sale)
        return f"~~{regular}~~ **{sale}** · {self.pct_off}"


def validate_zip(raw: str) -> str | None:
    """The 5-digit ZIP in `raw` with spaces trimmed, or None if it isn't one."""
    zip_code = raw.strip()
    return zip_code if _ZIP.fullmatch(zip_code) else None


def _links_as_code(text: str, special: re.Pattern[str]) -> str:
    """Escape `special` characters, but put bare URLs and emails in code spans."""
    parts: list[str] = []
    end = 0
    for match in _BARE_LINK.finditer(text):
        parts.append(special.sub(r"\\\1", text[end : match.start()]))
        parts.append(f"`{match.group()}`")  # the pattern stops at backticks
        end = match.end()
    parts.append(special.sub(r"\\\1", text[end:]))
    return "".join(parts)


def escape_markdown(text: str) -> str:
    """Show catalog text literally: no links, emphasis or $...$ math."""
    return _links_as_code(text, _MARKDOWN_SPECIAL)


def answer_markdown(answer: str) -> str:
    """Claude's answer as Markdown, keeping lists and bold but no links,
    images or math. Catalog text Claude read could steer it into writing a
    link, or an image the browser would fetch.
    """
    return _links_as_code(answer, _ANSWER_SPECIAL)


def _start() -> None:
    """Ask button callback: check input, then mark a run as pending.

    Callbacks run before the rerun, so the button is already disabled when the
    agent starts, and a second click can't start a second run.
    """
    import streamlit as st

    state = st.session_state
    state.result = None  # None until a run succeeds
    state.error = None  # None unless the last click failed
    zip_code = validate_zip(state.zip_input)
    question = state.question_input.strip()
    if not question:
        state.error = NO_QUESTION
    elif zip_code is None:
        state.error = BAD_ZIP
    else:
        state.pending = (question, zip_code)
        state.running = True


def _run_pending() -> None:
    """Run the agent once for the pending question, then redraw the page."""
    import streamlit as st

    state = st.session_state
    question, zip_code = state.pending
    try:
        with st.spinner("Searching deals…", show_time=True):
            state.result = ask(question, zip_code, trace_dir=trace.trace_dir())
    except UserError as e:
        state.error = str(e)
    except Exception:  # Streamlit's rerun/stop signals are BaseException
        log.exception("kroger-agent-ui: request failed")
        state.error = UNEXPECTED
    finally:
        state.running = False
        state.pending = None
    st.rerun()  # redraw with the button enabled


def _show(result: AgentResult) -> None:
    import streamlit as st

    st.subheader("Answer")
    st.markdown(answer_markdown(result.answer))
    st.subheader("Deals found")
    if not result.deals:
        st.caption("No products came back from the store search.")
        return
    st.caption("Everything the searches returned, best deals first.")
    cards = [DealCard.from_deal(d) for d in result.deals]
    columns = st.columns(3)
    for i, card in enumerate(cards):
        with columns[i % 3], st.container(border=True):
            st.markdown(f"**{escape_markdown(card.description)}**")
            st.markdown(card.price_markdown())


def page() -> None:
    """The Streamlit script. Runs top to bottom on every interaction."""
    import streamlit as st

    load_dotenv()  # here, not on import, so importing never reads .env
    st.set_page_config(page_title="Kroger deals")
    st.title("Kroger deals")
    state = st.session_state
    for key in ("running", "pending", "result", "error"):
        state.setdefault(key, False if key == "running" else None)
    busy: bool = state.running
    # Inputs are disabled too: editing one mid-run would rerun the script.
    st.text_input(
        "Question",
        placeholder="what coffee is on sale?",
        key="question_input",
        disabled=busy,
    )
    st.text_input("ZIP code", max_chars=5, key="zip_input", disabled=busy)
    st.button("Ask", type="primary", on_click=_start, disabled=busy)
    if busy:
        _run_pending()
    if state.error is not None:
        st.error(state.error)
    if state.result is not None:
        _show(state.result)


def _on_script_error(error: Exception) -> bool:
    """Backstop for errors outside _run_pending: log them, show one line."""
    import streamlit as st

    log.error("kroger-agent-ui: script error", exc_info=error)
    st.error(UNEXPECTED)
    return True  # hide Streamlit's traceback


def main() -> int:
    """`kroger-agent-ui`: serve this file with Streamlit until stopped."""
    try:
        import streamlit as st
    except ImportError:
        print(NO_STREAMLIT, file=sys.stderr)
        return 1
    app = st.App(Path(__file__), on_script_error=_on_script_error)
    app.run(config=SERVER_CONFIG)
    return 0


if __name__ == "__main__":  # Streamlit runs this file as __main__
    page()
