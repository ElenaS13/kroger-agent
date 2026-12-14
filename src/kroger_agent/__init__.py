import argparse
import sys
from collections.abc import Sequence

import anthropic
import httpx
from dotenv import load_dotenv

from kroger_agent.agent import AgentError, run_agent
from kroger_agent.client import KrogerClient

NO_CREDENTIALS = (
    "no Anthropic credentials: set ANTHROPIC_API_KEY in .env or run `ant auth login`"
)


def _has_credentials(client: anthropic.Anthropic) -> bool:
    """Whether the SDK found a key, token or profile.

    Without one the SDK raises a bare TypeError on the first request, which
    can't be told apart from a bug, so main checks before calling anything.
    """
    return bool(client.api_key or client.auth_token or client.credentials)


def _describe(error: Exception) -> str:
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


def main(argv: Sequence[str] | None = None) -> int:
    """`kroger-agent QUESTION --zip ZIP`: print Claude's answer about deals."""
    parser = argparse.ArgumentParser(
        prog="kroger-agent", description="Ask about deals at your nearest Kroger."
    )
    parser.add_argument("question", help="what to ask, e.g. 'cheapest eggs?'")
    parser.add_argument(
        "--zip", required=True, dest="zip_code", help="ZIP code near the store"
    )
    args = parser.parse_args(argv)
    question: str = args.question
    zip_code: str = args.zip_code

    load_dotenv()  # here, not on import, so importing never reads .env
    try:
        with anthropic.Anthropic() as client, KrogerClient() as kroger:
            if not _has_credentials(client):
                print(f"kroger-agent: {NO_CREDENTIALS}", file=sys.stderr)
                return 1
            answer = run_agent(question, zip_code, client=client, kroger=kroger)
    except KeyError:  # a LookupError too, but a bug or missing env var: traceback
        raise
    except (
        LookupError,
        AgentError,
        anthropic.AnthropicError,
        httpx.HTTPError,
    ) as e:
        print(f"kroger-agent: {_describe(e)}", file=sys.stderr)
        return 1
    print(answer)
    return 0
