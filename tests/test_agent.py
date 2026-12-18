"""Tests for the tool-use loop. The Anthropic client and KrogerClient are fakes.

The SDK sends through httpx2, which respx doesn't intercept, so the Anthropic
client is replaced with an object that returns scripted responses.
"""

import copy
import json
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx
import pytest
from pydantic import ValidationError

from kroger_agent import agent
from kroger_agent.agent import AgentError, DealSummary, PickedDeal, run_agent
from kroger_agent.client import KrogerClient
from kroger_agent.models import (
    KROGER_MAX_TOTAL,
    Deal,
    DealSearch,
    Location,
    ProductsResponse,
)
from kroger_agent.units import Unit, parse_size

STORE = Location.model_validate({"locationId": "01400943", "name": "Kroger Westwood"})


def _deal(
    desc: str, regular: str | None, promo: str | None = None, size: str | None = None
) -> Deal:
    pct = None
    if regular is not None and promo is not None:
        pct = ((Decimal(regular) - Decimal(promo)) / Decimal(regular) * 100).quantize(
            Decimal("0.1")
        )
    return Deal(
        product_id=desc,
        description=desc,
        regular=Decimal(regular) if regular is not None else None,
        promo=Decimal(promo) if promo is not None else None,
        pct_off=pct,
        size=size,
        quantity=parse_size(size) if size else None,
    )


def _found(*deals: Deal, total: int | None = None, capped: bool = False) -> DealSearch:
    """A search_all result. Kroger's total defaults to the number of deals."""
    return DealSearch(
        deals=deals, total=len(deals) if total is None else total, capped=capped
    )


class FakeKroger:
    def __init__(self, result: DealSearch | Exception | None = None) -> None:
        self.result = _found() if result is None else result  # None: no matches
        self.searches: list[tuple[str, str]] = []

    def find_store(self, zip_code: str) -> Location:
        return STORE

    def search_all(self, term: str, location_id: str) -> DealSearch:
        self.searches.append((term, location_id))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeMessages:
    def __init__(self, *responses: SimpleNamespace) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(copy.deepcopy(kwargs))  # the loop mutates messages
        return self.responses.pop(0)


def usage(
    input_tokens: int = 100,
    output_tokens: int = 20,
    cache_read: int | None = None,
    cache_creation: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_creation,
    )


def _reply(stop_reason: str, *blocks: SimpleNamespace, **extra: Any) -> SimpleNamespace:
    extra.setdefault("usage", usage())
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks), **extra)


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


def thinking() -> SimpleNamespace:
    return SimpleNamespace(type="thinking", thinking="", signature="sig")


def tool_use(id_: str, term: Any, name: str = "search_deals") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id_, name=name, input={"term": term})


def _run(kroger: FakeKroger, *responses: SimpleNamespace) -> tuple[str, FakeMessages]:
    messages = FakeMessages(*responses)
    client = cast(anthropic.Anthropic, SimpleNamespace(messages=messages))
    answer = run_agent(
        "cheapest eggs?", "90024", client=client, kroger=cast(KrogerClient, kroger)
    )
    return answer, messages


def _results(call: dict[str, Any]) -> list[dict[str, Any]]:
    """The tool_result blocks of the last user message in a request."""
    last = call["messages"][-1]
    assert last["role"] == "user"
    return cast(list[dict[str, Any]], last["content"])


def test_one_tool_call_then_answer() -> None:
    kroger = FakeKroger(_found(_deal("Eggs 12ct", "3.99", "2.99")))
    answer, messages = _run(
        kroger,
        _reply("tool_use", thinking(), tool_use("t1", "eggs")),
        _reply("end_turn", thinking(), text(" Eggs are $2.99. ")),
    )
    assert answer == "Eggs are $2.99."
    assert kroger.searches == [("eggs", STORE.location_id)]
    [result] = _results(messages.calls[1])
    assert result["tool_use_id"] == "t1"
    assert "is_error" not in result


def test_every_request_has_fixed_model_limits_and_rules() -> None:
    _, messages = _run(
        FakeKroger(),
        _reply("tool_use", tool_use("t1", "eggs")),
        _reply("end_turn", text("No eggs found.")),
    )
    for call in messages.calls:
        assert call["model"] == "claude-haiku-5-5"
        assert call["max_tokens"] == 4000
        assert call["tools"] == agent.TOOLS
        assert "must come from a search_deals result" in call["system"]
        assert "tool_choice" not in call  # forced tool use 400s on Opus/Sonnet 5.5
        assert "fallbacks" not in call  # Haiku 5.5 has no server-side fallback


def test_assistant_content_goes_back_unchanged_with_thinking() -> None:
    first = _reply("tool_use", thinking(), text("Looking."), tool_use("t1", "eggs"))
    _, messages = _run(FakeKroger(), first, _reply("end_turn", text("Done.")))
    sent = messages.calls[1]["messages"]
    assert sent[0] == {"role": "user", "content": "cheapest eggs?"}
    assert sent[1]["role"] == "assistant"
    assert [b.type for b in sent[1]["content"]] == ["thinking", "text", "tool_use"]


def test_parallel_tool_calls_answered_in_one_message() -> None:
    kroger = FakeKroger()
    _, messages = _run(
        kroger,
        _reply("tool_use", tool_use("a", "eggs"), tool_use("b", "milk")),
        _reply("end_turn", text("Done.")),
    )
    assert [r["tool_use_id"] for r in _results(messages.calls[1])] == ["a", "b"]
    assert len(messages.calls[1]["messages"]) == 3  # user, assistant, one results msg
    assert [t for t, _ in kroger.searches] == ["eggs", "milk"]


def test_kroger_http_error_is_an_error_result() -> None:
    request = httpx.Request("GET", "https://api.kroger.com/v1/products")
    error = httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(500, request=request)
    )
    _, messages = _run(
        FakeKroger(error),
        _reply("tool_use", tool_use("t1", "eggs")),
        _reply("end_turn", text("The store search is down.")),
    )
    [result] = _results(messages.calls[1])
    assert result == {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": "Kroger search failed: HTTP 500",
        "is_error": True,
    }


def test_network_error_is_an_error_result() -> None:
    _, messages = _run(
        FakeKroger(httpx.ConnectError("no route")),
        _reply("tool_use", tool_use("t1", "eggs")),
        _reply("end_turn", text("Try later.")),
    )
    [result] = _results(messages.calls[1])
    assert result["is_error"] is True
    assert result["content"] == "Kroger search failed: ConnectError"


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (tool_use("t1", "eggs", name="buy_eggs"), "Unknown tool 'buy_eggs'"),
        (tool_use("t1", ""), "Invalid input for search_deals: 1 error(s)"),
        (tool_use("t1", 42), "Invalid input for search_deals: 1 error(s)"),
    ],
)
def test_bad_tool_call_is_an_error_result(block: SimpleNamespace, message: str) -> None:
    kroger = FakeKroger()
    _, messages = _run(
        kroger, _reply("tool_use", block), _reply("end_turn", text("Sorry."))
    )
    [result] = _results(messages.calls[1])
    assert result["is_error"] is True
    assert result["content"] == message
    assert kroger.searches == []


def test_stops_after_max_turns() -> None:
    replies = [_reply("tool_use", tool_use(f"t{i}", "eggs")) for i in range(9)]
    with pytest.raises(AgentError, match="No answer after 8 turns"):
        _run(FakeKroger(), *replies)


def test_refusal_raises_with_category() -> None:
    reply = _reply("refusal", stop_details=SimpleNamespace(category="general_harms"))
    with pytest.raises(AgentError, match=r"declined.*general_harms"):
        _run(FakeKroger(), reply)


@pytest.mark.parametrize(
    ("reply", "match"),
    [
        (_reply("max_tokens", thinking()), "cut off at 4000 tokens"),
        (_reply("pause_turn"), "Unexpected stop_reason 'pause_turn'"),
        (_reply("end_turn", thinking()), "finished without an answer"),
    ],
)
def test_unusable_reply_raises(reply: SimpleNamespace, match: str) -> None:
    with pytest.raises(AgentError, match=match):
        _run(FakeKroger(), reply)


def test_tool_result_is_trimmed_and_money_is_two_decimal_strings() -> None:
    deals = (
        _deal("Eggs 12ct", "3.9", "2.5"),
        _deal("Eggs 18ct", "5"),
        _deal("Duck eggs", None),
        *(_deal(f"Egg {i}", "1") for i in range(20)),
    )
    _, messages = _run(
        FakeKroger(_found(*deals)),
        _reply("tool_use", tool_use("t1", "eggs")),
        _reply("end_turn", text("Done.")),
    )
    payload = json.loads(_results(messages.calls[1])[0]["content"])
    assert payload["store"] == "Kroger Westwood"
    assert payload["term"] == "eggs"
    assert payload["total"] == 23
    assert len(payload["deals"]) == agent.MAX_DEALS
    assert payload["deals"][:3] == [
        {
            "ref": "p1",
            "description": "Eggs 12ct",
            "regular": "$3.90",
            "promo": "$2.50",
            "pct_off": "35.9",
            "size": None,
            "unit_price": None,
        },
        {
            "ref": "p2",
            "description": "Eggs 18ct",
            "regular": "$5.00",
            "promo": None,
            "pct_off": None,
            "size": None,
            "unit_price": None,
        },
        {
            "ref": "p3",
            "description": "Duck eggs",
            "regular": None,
            "promo": None,
            "pct_off": None,
            "size": None,
            "unit_price": None,
        },
    ]
    assert "product_id" not in payload["deals"][0]


def test_deal_summary_never_holds_floats() -> None:
    summary = DealSummary.from_deal(_deal("Milk", "4.19", "3.49", "1/2 gal"))
    assert summary.model_dump() == {
        "description": "Milk",
        "regular": "$4.19",
        "promo": "$3.49",
        "pct_off": "16.7",
        "size": "1/2 gal",
        "unit_price": "5.45¢/fl oz",  # sale price: 3.49 / 64 fl oz
    }


@pytest.mark.parametrize(
    ("total", "capped"),
    [(1000, True), (3, False), (None, False)],
)
def test_tool_result_passes_krogers_total_and_capped(
    total: int | None, capped: bool
) -> None:
    deals = tuple(_deal(f"Coffee {i}", "9.99") for i in range(3))
    found = DealSearch(deals=deals, total=total, capped=capped)
    kroger = FakeKroger(found)
    _, messages = _run(
        kroger,
        _reply("tool_use", tool_use("t1", "coffee")),
        _reply("end_turn", text("Done.")),
    )
    payload = json.loads(_results(messages.calls[1])[0]["content"])
    assert payload["total"] == total  # Kroger's count, not len(deals)
    assert payload["capped"] is capped
    assert payload["total_is_minimum"] is (total == KROGER_MAX_TOTAL)
    assert len(payload["deals"]) == 3


def test_system_prompt_rules_for_capped_results_and_unit_prices() -> None:
    assert "showing top results" in agent.SYSTEM_PROMPT
    assert "lowest unit price among the" in agent.SYSTEM_PROMPT
    assert "first 250 matches searched" in agent.SYSTEM_PROMPT
    assert "Don't call them the first results" in agent.SYSTEM_PROMPT
    assert '"at least <total>"' in agent.SYSTEM_PROMPT
    assert "with its $ sign" in agent.SYSTEM_PROMPT
    assert "never convert it to dollars, never put a $" in agent.SYSTEM_PROMPT
    assert "never add a unit price of your own" in agent.SYSTEM_PROMPT
    assert "`capped` is true" in agent.SYSTEM_PROMPT
    assert "Lead with one pick" in agent.SYSTEM_PROMPT
    assert "means the standard version most shoppers mean" in agent.SYSTEM_PROMPT
    assert '"eggs" means large chicken eggs in the shell' in agent.SYSTEM_PROMPT
    assert "labeled as a different flavor" in agent.SYSTEM_PROMPT
    assert "never as the pick" in agent.SYSTEM_PROMPT
    assert "lowest `unit_price`" in agent.SYSTEM_PROMPT
    assert "A big discount alone doesn't make a product the pick" in agent.SYSTEM_PROMPT
    assert "only between deals with the same unit" in agent.SYSTEM_PROMPT
    assert "oz with oz, ct with ct" in agent.SYSTEM_PROMPT
    assert "per item for counts" in agent.SYSTEM_PROMPT
    assert "never work out a per-unit price yourself" in agent.SYSTEM_PROMPT


def test_rank_for_term_prefers_relevance_then_lowest_per_ounce() -> None:
    deals = (
        _deal("Organic Lactose Free 2% Milk", "6.79", "3.99", "1/2 gal"),  # 41% off
        _deal("Whole Milk Gallon", "4.99", "4.49", "1 gal"),  # cheap, not 2%
        _deal("2% Milk Gallon", "4.99", "4.49", "1 gal"),
        _deal("2% Milk Half Gallon", "3.19", None, "1/2 gal"),
        _deal("2% Milk Mystery Size", "0.99", None, None),
        _deal("2% Milk Unpriced", None, None, "1 gal"),
    )

    ranked = [d.description for d in agent.rank_for_term(deals, "2% milk")]

    assert ranked == [
        "2% Milk Gallon",  # 3.51¢/fl oz
        "2% Milk Half Gallon",  # 4.98¢
        "Organic Lactose Free 2% Milk",  # 6.23¢, despite the biggest discount
        "2% Milk Mystery Size",  # no size: no per-ounce price
        "2% Milk Unpriced",
        "Whole Milk Gallon",  # matches one word of two
    ]


def test_rank_for_term_matches_plurals_and_keeps_order_on_ties() -> None:
    deals = (_deal("Large Egg", "3"), _deal("Duck Eggs", "9"), _deal("Bread", "2"))

    ranked = [d.description for d in agent.rank_for_term(deals, "eggs")]

    assert ranked == ["Large Egg", "Duck Eggs", "Bread"]


def test_tool_result_sends_lowest_per_ounce_not_biggest_discount() -> None:
    discounted = [
        _deal(f"Fancy 2% Milk {i}", "9.99", "3.99", "1/2 gal") for i in range(12)
    ]
    gallon = _deal("Store 2% Milk Gallon", "4.99", "4.49", "1 gal")
    _, messages = _run(
        FakeKroger(_found(*discounted, gallon)),  # best_first order: gallon last
        _reply("tool_use", tool_use("t1", "2% milk")),
        _reply("end_turn", text("Done.")),
    )

    sent = json.loads(_results(messages.calls[1])[0]["content"])["deals"]

    assert len(sent) == agent.MAX_DEALS
    assert sent[0]["description"] == "Store 2% Milk Gallon"
    assert sent[0]["size"] == "1 gal"
    assert sent[0]["unit_price"] == "3.51¢/fl oz"


def _kroger_validation_error() -> ValidationError:
    """A real error from parsing a Kroger reply whose product has no productId."""
    try:
        ProductsResponse.model_validate_json(b'{"data": [{"description": "Eggs"}]}')
    except ValidationError as e:
        return e
    raise AssertionError("expected the reply to fail validation")


def test_bad_kroger_data_is_not_reported_as_bad_input(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, messages = _run(
        FakeKroger(_kroger_validation_error()),
        _reply("tool_use", tool_use("t1", "eggs")),
        _reply("end_turn", text("The store data is unavailable.")),
    )
    [result] = _results(messages.calls[1])
    assert result == {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": "Kroger returned data in an unexpected format.",
        "is_error": True,
    }
    assert "Kroger data for 'eggs' failed validation" in caplog.text


def test_tool_use_stop_without_a_tool_call_raises() -> None:
    reply = _reply("tool_use", thinking(), text("Let me check."))
    # Only one reply is scripted, so a second API call would fail with IndexError.
    with pytest.raises(AgentError, match="called none"):
        _run(FakeKroger(), reply)


class FakeKrogerByTerm(FakeKroger):
    """A FakeKroger that returns a different search result for each term."""

    def __init__(self, results: dict[str, DealSearch | Exception]) -> None:
        super().__init__()
        self.by_term = results

    def search_all(self, term: str, location_id: str) -> DealSearch:
        self.result = self.by_term[term]
        return super().search_all(term, location_id)


def _run_with_deals(
    kroger: FakeKroger, *responses: SimpleNamespace
) -> agent.AgentResult:
    client = cast(
        anthropic.Anthropic, SimpleNamespace(messages=FakeMessages(*responses))
    )
    return agent.run_agent_with_deals(
        "coffee deals?", "45202", client=client, kroger=cast(KrogerClient, kroger)
    )


def test_deals_from_every_search_come_back_once_best_first() -> None:
    both = _deal("Latte 4pk", "6.00", "4.50")  # 25% off, found by both searches
    kroger = FakeKrogerByTerm(
        {
            "coffee": _found(_deal("Beans 12oz", "10.00", "8.00"), both),
            "latte": _found(both, _deal("Cold Brew", "4.00")),
        }
    )
    result = _run_with_deals(
        kroger,
        _reply("tool_use", tool_use("a", "coffee"), tool_use("b", "latte")),
        _reply("end_turn", text("Lattes are 25% off.")),
    )
    assert result.answer == "Lattes are 25% off."
    assert [d.description for d in result.deals] == [
        "Latte 4pk",  # 25% off
        "Beans 12oz",  # 20% off
        "Cold Brew",  # priced, not on sale
    ]


def test_deals_are_only_those_sent_to_claude() -> None:
    many = [_deal(f"Coffee {i:02}", "5.00") for i in range(agent.MAX_DEALS + 5)]
    result = _run_with_deals(
        FakeKroger(_found(*many)),
        _reply("tool_use", tool_use("a", "coffee")),
        _reply("end_turn", text("Here are some coffees.")),
    )
    assert result.deals == tuple(many[: agent.MAX_DEALS])


def test_failed_search_adds_no_deals() -> None:
    kroger = FakeKrogerByTerm(
        {
            "coffee": httpx.ConnectError("no route"),
            "tea": _found(_deal("Green Tea", "3.00", "2.00")),
        }
    )
    result = _run_with_deals(
        kroger,
        _reply("tool_use", tool_use("a", "coffee"), tool_use("b", "tea")),
        _reply("end_turn", text("Only tea came back.")),
    )
    assert [d.description for d in result.deals] == ["Green Tea"]


def test_no_search_means_no_deals_and_run_agent_still_returns_text() -> None:
    reply = _reply("end_turn", text("Ask me about a product."))
    assert _run_with_deals(FakeKroger(), reply).deals == ()
    answer, _ = _run(FakeKroger(), _reply("end_turn", text("Hi.")))
    assert answer == "Hi."


def give_answer(
    id_: str, answer: str, pick: str | None, alternatives: list[str] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        type="tool_use",
        id=id_,
        name=agent.ANSWER_TOOL,
        input={"answer": answer, "pick": pick, "alternatives": alternatives or []},
    )


MILK = (
    _deal("Milk Gallon", "4.99", "4.49", "1 gal"),  # p1, 3.51¢/fl oz
    _deal("Milk Half Gallon", "3.19", None, "1/2 gal"),  # p2, 4.98¢/fl oz
    _deal("Milk 12ct", "9.99"),  # p3, no per-ounce price
)


def _milk_run(*responses: SimpleNamespace) -> tuple[agent.AgentResult, FakeMessages]:
    messages = FakeMessages(*responses)
    client = cast(anthropic.Anthropic, SimpleNamespace(messages=messages))
    result = agent.run_agent_with_deals(
        "milk",
        "90024",
        client=client,
        kroger=cast(KrogerClient, FakeKroger(_found(*MILK))),
    )
    return result, messages


def test_give_answer_returns_the_pick_as_data_from_the_deals_sent() -> None:
    result, messages = _milk_run(
        _reply("tool_use", tool_use("t1", "milk")),
        _reply(
            "tool_use",
            thinking(),
            give_answer("t2", " Get the gallon. ", "p1", ["p3", "p2"]),
        ),
    )
    assert result.answer == "Get the gallon."
    assert result.pick == PickedDeal(
        product_id="Milk Gallon",
        description="Milk Gallon",
        size="1 gal",
        price=Decimal("4.49"),
        regular_price=Decimal("4.99"),
        on_sale=True,
        cents_per_unit=Decimal("3.51"),
        unit=Unit.FL_OZ,
    )
    assert [a.product_id for a in result.alternatives] == [
        "Milk 12ct",
        "Milk Half Gallon",
    ]
    unpriced_per_unit = result.alternatives[0]
    assert (unpriced_per_unit.cents_per_unit, unpriced_per_unit.unit) == (None, None)
    half = result.alternatives[1]
    assert (half.price, half.regular_price, half.on_sale) == (
        Decimal("3.19"),
        Decimal("3.19"),
        False,
    )
    assert len(messages.calls) == 2  # no tool_result is sent for give_answer


def test_refs_are_sent_and_kept_across_searches() -> None:
    both = _deal("Latte 4pk", "6.00", "4.50")
    kroger = FakeKrogerByTerm(
        {
            "coffee": _found(_deal("Beans 12oz", "10.00", "8.00"), both),
            "latte": _found(both, _deal("Cold Brew", "4.00")),
        }
    )
    messages = FakeMessages(
        _reply("tool_use", tool_use("a", "coffee")),
        _reply("tool_use", tool_use("b", "latte")),
        _reply("tool_use", give_answer("c", "Cold brew.", "p3")),
    )
    client = cast(anthropic.Anthropic, SimpleNamespace(messages=messages))
    result = agent.run_agent_with_deals(
        "coffee", "45202", client=client, kroger=cast(KrogerClient, kroger)
    )
    first = json.loads(_results(messages.calls[1])[0]["content"])["deals"]
    second = json.loads(_results(messages.calls[2])[0]["content"])["deals"]
    # rank_for_term puts the better match first; the latte keeps its first ref.
    assert {d["description"]: d["ref"] for d in first + second} == {
        "Beans 12oz": "p1",
        "Latte 4pk": "p2",
        "Cold Brew": "p3",
    }
    assert result.pick is not None
    assert result.pick.description == "Cold Brew"


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (give_answer("x", "Gallon.", "p9"), "Unknown ref(s) p9"),
        (give_answer("x", "Gallon.", "p1", ["p4", "p2"]), "Unknown ref(s) p4"),
        (give_answer("x", "Gallon.", "p1", ["p1"]), "A ref appears twice"),
        (give_answer("x", "Gallon.", None, ["p2", "p2"]), "A ref appears twice"),
        (give_answer("x", "   ", "p1"), "Invalid input for give_answer"),
        (
            SimpleNamespace(
                type="tool_use", id="x", name="give_answer", input={"answer": "Hi"}
            ),
            "Invalid input for give_answer",
        ),
    ],
)
def test_bad_give_answer_is_an_error_result_and_claude_can_retry(
    call: SimpleNamespace, message: str
) -> None:
    result, messages = _milk_run(
        _reply("tool_use", tool_use("t1", "milk")),
        _reply("tool_use", call),
        _reply("tool_use", give_answer("t3", "Gallon.", "p1")),
    )
    (error,) = _results(messages.calls[2])
    assert error["tool_use_id"] == "x"
    assert error["is_error"] is True
    assert error["content"].startswith(message)
    assert result.pick is not None
    assert result.pick.product_id == "Milk Gallon"


def test_give_answer_with_a_search_in_the_same_turn_is_refused() -> None:
    result, messages = _milk_run(
        _reply("tool_use", tool_use("t1", "milk"), give_answer("t2", "Gallon.", "p1")),
        _reply("tool_use", give_answer("t3", "Gallon.", "p1")),
    )
    search, early = _results(messages.calls[1])
    assert "is_error" not in search
    assert early["is_error"] is True
    assert early["content"] == "Call give_answer alone, after your searches."
    assert result.answer == "Gallon."


def test_give_answer_without_a_pick() -> None:
    result, _ = _milk_run(
        _reply("tool_use", tool_use("t1", "milk")),
        _reply("tool_use", give_answer("t2", "No oat milk here.", None)),
    )
    assert (result.pick, result.alternatives) == (None, ())
    assert [d.product_id for d in result.deals] == [
        "Milk Gallon",
        "Milk 12ct",  # best_first: sale, then priced by description
        "Milk Half Gallon",
    ]


def test_plain_text_answer_has_no_pick() -> None:
    result, _ = _milk_run(
        _reply("tool_use", tool_use("t1", "milk")),
        _reply("end_turn", text("Get the gallon.")),
    )
    assert result.answer == "Get the gallon."
    assert (result.pick, result.alternatives) == (None, ())


def test_give_answer_tool_is_strict_and_the_prompt_asks_for_it() -> None:
    (tool,) = [t for t in agent.TOOLS if t["name"] == agent.ANSWER_TOOL]
    assert tool.get("strict") is True
    schema = cast(dict[str, Any], tool["input_schema"])
    assert schema["required"] == ["answer", "pick", "alternatives"]
    assert schema["additionalProperties"] is False
    assert "call give_answer once, on its own" in agent.SYSTEM_PROMPT
    assert "Refs are only for give_answer: never write them" in agent.SYSTEM_PROMPT


def test_count_sizes_send_a_price_per_item() -> None:
    eggs = _deal("Large Eggs", "2.49", None, "12 ct")
    butter = _deal("Butter Sticks", "4.29", "3.49", "4 sticks / 16 oz")  # 16 oz total

    assert DealSummary.from_deal(eggs).unit_price == "20.75¢/ct"
    assert DealSummary.from_deal(butter).unit_price == "21.81¢/oz"


def test_rank_for_term_compares_unit_prices_only_within_one_unit() -> None:
    # From eggs.json: the egg nog is cheaper per fl oz than any carton is per
    # egg, and the egg whites per oz than most cartons. Cartons are the main
    # kind (most deals), so they rank first, each kind cheapest first.
    deals = (
        _deal("Almond Milk Egg Nog", "7.49", "5.49", "48 fl oz"),  # 11.44¢/fl oz
        _deal("Liquid Egg Whites", "6.99", None, "32 oz"),  # 21.84¢/oz
        _deal("Large White Eggs 18", "3.69", None, "18 ct"),  # 20.50¢/ct
        _deal("Large White Eggs 30", "5.99", None, "30 ct"),  # 19.97¢/ct
        _deal("Brown Eggs", "6.99", None, "18 ct"),  # 38.83¢/ct
        _deal("Egg Substitute", "8.49", None, "32 oz"),  # 26.53¢/oz
        _deal("Pickled Eggs", None, None, "18 oz"),  # unpriced: last
    )

    ranked = [d.description for d in agent.rank_for_term(deals, "eggs")]

    assert ranked == [
        "Large White Eggs 30",
        "Large White Eggs 18",
        "Brown Eggs",
        "Liquid Egg Whites",
        "Egg Substitute",
        "Almond Milk Egg Nog",
        "Pickled Eggs",
    ]


def test_rank_for_term_breaks_equal_kind_counts_by_unit_order() -> None:
    deals = (
        _deal("Eggs 12", "2.49", None, "12 ct"),
        _deal("Egg Whites", "1.00", None, "32 oz"),
    )

    ranked = [d.description for d in agent.rank_for_term(deals, "egg")]

    assert ranked == ["Egg Whites", "Eggs 12"]  # one each: oz comes before ct
