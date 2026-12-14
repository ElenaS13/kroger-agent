import argparse
import sys
from collections.abc import Sequence

from dotenv import load_dotenv

from kroger_agent import trace
from kroger_agent.service import UserError, ask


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
        result = ask(question, zip_code, trace_dir=trace.trace_dir())
    except UserError as e:
        print(f"kroger-agent: {e}", file=sys.stderr)
        return 1
    print(result.answer)
    return 0
