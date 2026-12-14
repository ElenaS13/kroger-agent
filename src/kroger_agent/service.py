"""One question in, one answer out: the shared entry for the CLI and the UI.

Both front ends call `ask` and show `UserError`'s one-line message, so error
handling can't drift between them and never shows a key, header or traceback.
"""

import anthropic
import httpx

from kroger_agent.agent import AgentError, AgentResult, run_agent_with_deals
from kroger_agent.client import KrogerClient

NO_CREDENTIALS = (
    "no Anthropic credentials: set ANTHROPIC_API_KEY in .env or run `ant auth login`"
)


class UserError(Exception):
    """A failure the user can act on. str() is a safe one-line message."""


def _has_credentials(client: anthropic.Anthropic) -> bool:
    """Whether the SDK found a key, token or profile.

    Without one the SDK raises a bare TypeError on the first request, which
    can't be told apart from a bug, so ask checks before calling anything.
    """
    return bool(client.api_key or client.auth_token or client.credentials)


def describe(error: Exception) -> str:
    """A one-line message that names the failure but never the key or headers."""
    match error:
        case anthropic.APIStatusError():
            name, status = type(error).__name__, error.status_code
            return f"Anthropic API error: {name} (HTTP {status})"
        case anthropic.APIConnectionError():  # includes APITimeoutError
            return f"could not reach the Anthropic API ({type(error).__name__})"
        case anthropic.AnthropicError():
            return f"Anthropic SDK error ({type(error).__name__})"
        case httpx.HTTPStatusError():
            return f"Kroger API error: HTTP {error.response.status_code}"
        case httpx.HTTPError():
            return f"could not reach the Kroger API ({type(error).__name__})"
        case _:  # LookupError, AgentError: messages written in this package
            return str(error)


def ask(question: str, zip_code: str) -> AgentResult:
    """Answer `question` for the store nearest `zip_code`.

    Credentials come from the environment; callers load .env first. Raises
    UserError for expected failures. KeyError propagates with its traceback:
    it's a LookupError too, but means a bug or a missing env var.
    """
    try:
        with anthropic.Anthropic() as client, KrogerClient() as kroger:
            if not _has_credentials(client):
                raise UserError(NO_CREDENTIALS)
            return run_agent_with_deals(
                question, zip_code, client=client, kroger=kroger
            )
    except KeyError:
        raise
    except (
        LookupError,
        AgentError,
        anthropic.AnthropicError,
        httpx.HTTPError,
    ) as e:
        raise UserError(describe(e)) from e
