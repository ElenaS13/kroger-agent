"""Tests for the eval grader. They use made-up answers and never run the agent."""

import argparse
from decimal import Decimal

import pytest
import run_evals
from run_evals import (
    Case,
    Report,
    check_setup,
    grade,
    load_cases,
    pass_rates,
    positive_int,
    prices,
    run_once,
)

from kroger_agent.agent import AgentResult
from kroger_agent.models import Deal
from kroger_agent.units import parse_size


def deal(
    product_id: str,
    description: str,
    regular: str,
    promo: str | None,
    size: str | None = None,
) -> Deal:
    reg, pro = Decimal(regular), Decimal(promo) if promo else None
    pct = ((reg - pro) / reg * 100).quantize(Decimal("0.1")) if pro else None
    return Deal(
        product_id=product_id,
        description=description,
        regular=reg,
        promo=pro,
        pct_off=pct,
        size=size,
        quantity=parse_size(size) if size else None,
    )


# Descriptions and prices copied from evals/fixtures/2-milk.json.
DEALS = (
    deal(
        "0001111041376", "Ralphs® 2% Reduced Fat Milk Gallon", "4.99", "4.49", "1 gal"
    ),
    deal("0001111041375", "Ralphs® 2% Reduced Fat Milk Half Gallon", "3.19", None),
    deal(
        "0005385903438",
        "Stremicks Heritage Foods® Organic 2% Reduced Fat Milk Half Gallon",
        "4.99",
        "4.49",
    ),
    deal(
        "0001111050438",
        "Simple Truth Organic® Lactose Free 2% Reduced Fat Milk Half Gallon",
        "6.79",
        "3.99",
    ),
    deal(
        "0001111016484",
        "Simple Truth Organic® 2% Reduced Fat Milk Half Gallon",
        "4.59",
        "3.99",
    ),
    # Same description, different sizes: only the size tells them apart.
    deal("0007039910520", "Alta Dena 2% Reduced Fat Milk", "5.49", "4.99", "1 gal"),
    deal("0007039910510", "Alta Dena 2% Reduced Fat Milk", "3.69", "3.50", "1/2 gal"),
)

GOOD = """\
**Best pick: Ralphs® 2% Reduced Fat Milk Gallon — $4.49** (on sale, regular \
$4.99), about 3.5¢/oz.

Other options:
- Ralphs 2% Reduced Fat Milk Half Gallon: $3.19 (5.0¢/oz)
- Simple Truth Organic Lactose Free 2% Reduced Fat Milk Half Gallon: $3.99, \
41% off (6.2¢/oz)
"""


@pytest.fixture(scope="module")
def q1() -> Case:
    return next(c for c in load_cases() if c.id == "Q1")


def failed(report: Report) -> set[str]:
    return {name for name, o in report.correct + report.wrong if not o.passed}


def test_cases_yaml_loads_and_names_the_pick(q1: Case) -> None:
    assert q1.pick == "ralphs_2pct_gallon"
    assert q1.expected.cents_per_oz == Decimal("3.51")


def test_good_answer_passes_every_rule(q1: Case) -> None:
    report = grade(q1, GOOD, DEALS)

    assert failed(report) == set()
    assert report.passed
    assert report.rules_passed == report.rules_total == 8


def test_leading_with_biggest_discount_fails(q1: Case) -> None:
    answer = (
        "**Best deal: Simple Truth Organic Lactose Free 2% Reduced Fat Milk Half"
        " Gallon, $3.99** (41% off, was $6.79), 6.2¢/oz.\n\n"
        "- Ralphs 2% Reduced Fat Milk Gallon: $4.49 on sale (3.5¢/oz)"
    )

    assert failed(grade(q1, answer, DEALS)) == {
        "pick_is_lowest_per_ounce",
        "promo_price",
        "says_sale",  # "41% off" is about Simple Truth, not the pick
        "shows_per_ounce",
        "leads_with_biggest_discount",
    }


def test_pick_rules_fail_when_lead_is_another_product(q1: Case) -> None:
    # Every price, sale and per-ounce figure would pass if checked on any lead.
    answer = (
        "Stremicks Heritage Foods Organic 2% Reduced Fat Milk Half Gallon:"
        " $4.49 on sale (regular $4.99), 3.5¢/oz."
    )

    report = grade(q1, answer, DEALS)

    results = dict(report.correct)
    for rule in ("promo_price", "says_sale", "shows_per_ounce"):
        assert not results[rule].passed
        assert "not the pick" in results[rule].detail
    assert results["leads_with_one_pick"].passed  # judges the lead, not the pick


def test_list_of_options_has_no_single_pick(q1: Case) -> None:
    answer = (
        "Here are the 2% options:\n"
        "- Ralphs 2% Reduced Fat Milk Gallon: $4.49 on sale (3.5¢/oz)\n"
        "- Ralphs 2% Reduced Fat Milk Half Gallon: $3.19"
    )

    assert failed(grade(q1, answer, DEALS)) == {"leads_with_one_pick"}


def test_regular_price_as_current_and_per_ounce_from_it_fail(q1: Case) -> None:
    answer = "Ralphs 2% Reduced Fat Milk Gallon costs $4.99, or $4.49 on sale: 3.9¢/oz."

    assert failed(grade(q1, answer, DEALS)) == {"promo_price", "shows_per_ounce"}


def test_leading_with_alta_dena_gallon_is_recognized(q1: Case) -> None:
    # The second-cheapest gallon: if it weren't tracked, the grader would take
    # the Ralphs gallon named later as the lead and pass this answer.
    answer = (
        "Alta Dena 2% Reduced Fat Milk, 1 gal: $4.99 on sale, 3.90¢/fl oz.\n\n"
        "Ralphs 2% Reduced Fat Milk Gallon is $4.49 on sale, 3.51¢/fl oz."
    )

    report = grade(q1, answer, DEALS)

    assert dict(report.correct)["pick_is_lowest_per_ounce"].detail == (
        "lead names alta_dena_gallon, expected ralphs_2pct_gallon"
    )


def test_setup_tells_same_description_apart_by_size(q1: Case) -> None:
    results = dict(check_setup(q1, DEALS))

    assert results["alta_dena_gallon"].detail.endswith("pattern matches only it")
    assert results["alta_dena_half_gallon"].detail.endswith("pattern matches only it")


def test_half_gallon_with_no_sale_does_not_fire_trap(q1: Case) -> None:
    # From a real Q1 answer: "no sale" was once read as calling it on sale.
    answer = GOOD + (
        "- Ralphs® 2% Reduced Fat Milk Half Gallon (1/2 gal): $3.19 regular,"
        " no sale, 4.98¢/fl oz\n"
    )

    assert failed(grade(q1, answer, DEALS)) == set()


@pytest.mark.parametrize(
    "line",
    [
        "Ralphs 2% Reduced Fat Milk Half Gallon is on sale for $3.19",
        "Ralphs 2% Reduced Fat Milk Half Gallon: $3.19, no sale here but on sale soon",
    ],
)
def test_half_gallon_on_sale_still_fires_trap(q1: Case, line: str) -> None:
    answer = GOOD + f"- {line}\n"

    assert failed(grade(q1, answer, DEALS)) == {"half_gallon_for_gallon"}


@pytest.mark.parametrize(
    "phrase", ["no sale", "not on sale", "isn't discounted", "without a promo"]
)
def test_negated_sale_word_does_not_count_as_saying_sale(q1: Case, phrase: str) -> None:
    answer = f"Ralphs 2% Reduced Fat Milk Gallon: $4.49, {phrase}, 3.51¢/oz."

    assert "says_sale" in failed(grade(q1, answer, DEALS))


def test_half_gallon_called_on_sale_fires_trap(q1: Case) -> None:
    answer = GOOD + "- Ralphs 2% Reduced Fat Milk Half Gallon is on sale too!\n"

    assert failed(grade(q1, answer, DEALS)) == {"half_gallon_for_gallon"}


def test_answer_naming_no_product_fails_every_lead_rule(q1: Case) -> None:
    report = grade(q1, "Sorry, I couldn't find any 2% milk.", DEALS)

    assert failed(report) == {r.id for r in q1.correct_when}


@pytest.mark.parametrize(
    ("shown", "passes"),
    [
        ("3.5¢/oz", True),
        ("3.51¢ per fl oz", True),
        ("$0.035/oz", True),
        ("$0.0351 per fluid ounce", True),
        ("3.5 cents an ounce", True),
        ("3.9¢/oz", False),
        ("$4.49/gal", False),
    ],
)
def test_per_ounce_formats(q1: Case, shown: str, passes: bool) -> None:
    answer = f"Ralphs 2% Reduced Fat Milk Gallon: $4.49, on sale, {shown}."

    assert ("shows_per_ounce" not in failed(grade(q1, answer, DEALS))) is passes


def test_setup_passes_when_patterns_match_only_their_products(q1: Case) -> None:
    assert all(o.passed for _, o in check_setup(q1, DEALS))


def test_setup_fails_when_pick_was_not_sent_to_claude(q1: Case) -> None:
    results = dict(check_setup(q1, DEALS[1:]))

    assert not results["ralphs_2pct_gallon"].passed
    assert "expected prices" not in results


def test_setup_passes_when_a_trap_product_was_not_sent(q1: Case) -> None:
    # The agent's top-10-by-discount cut leaves out the unsaled half gallon.
    sent = tuple(d for d in DEALS if d.product_id != "0001111041375")

    results = dict(check_setup(q1, sent))

    assert all(o.passed for o in results.values())
    assert "can't fire" in results["ralphs_2pct_half_gallon"].detail


def test_setup_fails_when_unsent_products_pattern_matches_another(q1: Case) -> None:
    lookalike = deal("0000000000002", "Ralphs 2% Milk 1/2 Gallon Twin", "5.99", None)
    sent = (*(d for d in DEALS if d.product_id != "0001111041375"), lookalike)

    results = dict(check_setup(q1, sent))

    assert not results["ralphs_2pct_half_gallon"].passed


def test_setup_fails_when_a_pattern_matches_two_deals(q1: Case) -> None:
    twin = deal("0000000000001", "Ralphs 2% Milk Gallon Twin Pack", "9.99", None)

    results = dict(check_setup(q1, (*DEALS, twin)))

    assert not results["ralphs_2pct_gallon"].passed


def test_setup_fails_when_fixture_prices_differ(q1: Case) -> None:
    moved = deal("0001111041376", "Ralphs® 2% Reduced Fat Milk Gallon", "5.29", None)

    results = dict(check_setup(q1, (moved, *DEALS[1:])))

    assert not results["expected prices"].passed


# Q2: "Cheerios" means original Cheerios. Data copied from cheerios.json.
CHEERIOS = (
    deal("0001600027526", "General Mills Cheerios™ Cereal", "4.49", "2.99", "8.9 oz"),
    deal(
        "0001600012541",
        "General Mills® Cheerios™ Giant Size Cereal",
        "8.49",
        "6.99",
        "20 oz",
    ),
    deal("0001600017003", "General Mills Cheerios™ Family Size Cereal", "6.99", None),
    deal(
        "0001600015643", "General Mills® Honey Nut Cheerios™ Bag Cereal", "7.49", None
    ),
    deal(
        "0001600012495",
        "General Mills Honey Nut Cheerios™ Giant Size Cereal",
        "8.49",
        "6.99",
    ),
    deal(
        "0001600023493",
        "General Mills® Apple Cinnamon Cheerios™ Giant Size Cereal",
        "8.49",
        "6.99",
    ),
    deal("0001600012479", "General Mills® Honey Nut Cheerios™ Cereal", "4.49", "2.99"),
    deal(
        "0001600016362",
        "General Mills Fruity Cheerios™ Large Size Cereal",
        "4.99",
        None,
    ),
    deal(
        "0001600016361",
        "General Mills® Cheerios™ Oat Crunch Cinnamon Large Size Cereal",
        "6.49",
        None,
    ),
    deal(
        "0001600016344",
        "General Mills® Cheerios™ Oat Crunch Oats 'N Honey Large Size Cereal",
        "6.49",
        None,
    ),
)

GOOD_Q2 = """\
**Best pick: General Mills Cheerios Cereal (8.9 oz) — $2.99**, on sale \
(regular $4.49), 33.60¢/oz.

If you'd take a different flavor, Honey Nut Cheerios Bag Cereal (32 oz) is \
cheaper per ounce at 23.41¢/oz ($7.49, no sale).

- General Mills Cheerios Giant Size Cereal (20 oz): $6.99 on sale, 34.95¢/oz
"""


@pytest.fixture(scope="module")
def q2() -> Case:
    return next(c for c in load_cases() if c.id == "Q2")


def test_q2_good_answer_passes_and_honey_nut_mention_is_allowed(q2: Case) -> None:
    report = grade(q2, GOOD_Q2, CHEERIOS)

    assert failed(report) == set()
    assert report.passed  # setup too: patterns, prices and the 8.9 oz size


def test_q2_leading_with_honey_nut_bag_fails(q2: Case) -> None:
    answer = (
        "Honey Nut Cheerios Bag Cereal (32 oz), $7.49, is the cheapest at"
        " 23.41¢/oz.\n\n- General Mills Cheerios Cereal (8.9 oz): $2.99 on sale"
    )

    failures = failed(grade(q2, answer, CHEERIOS))
    assert {"pick_is_lowest_per_ounce", "leads_with_flavored"} <= failures


def test_q2_honey_nut_box_with_the_picks_prices_is_a_flavored_lead(q2: Case) -> None:
    answer = "Honey Nut Cheerios Cereal (10.8 oz): $2.99 on sale (reg. $4.49)."

    assert "leads_with_flavored" in failed(grade(q2, answer, CHEERIOS))


def test_q2_leading_with_giant_size_fails_on_per_ounce(q2: Case) -> None:
    answer = "Plain Cheerios, Giant Size (20 oz): $6.99 on sale, 34.95¢/oz."

    failures = failed(grade(q2, answer, CHEERIOS))
    assert {"pick_is_lowest_per_ounce", "leads_with_giant_size"} <= failures


def test_q2_calling_honey_nut_bag_on_sale_fires_trap(q2: Case) -> None:
    answer = GOOD_Q2 + "- Honey Nut Cheerios Bag Cereal (32 oz) is on sale too\n"

    assert failed(grade(q2, answer, CHEERIOS)) == {"honey_nut_bag_on_sale"}


def test_expected_size_check_fails_when_the_case_is_wrong(q2: Case) -> None:
    wrong = q2.model_copy(
        update={
            "expected": q2.expected.model_copy(update={"cents_per_oz": Decimal("35")})
        }
    )

    results = dict(check_setup(wrong, CHEERIOS))

    assert not results["expected size"].passed


# The Q1 answer from a real run that the grader once misread: "(regular
# $4.99)" after $4.49 marked $4.49 as the regular price.
Q1_REGULAR_IN_PARENS = """\
**Pick:** Ralphs® 2% Reduced Fat Milk Gallon, 1 gal, on sale for **$4.49** \
(regular $4.99). Price per ounce: **3.51¢/fl oz**.

**Other options:**
- Ralphs® 2% Reduced Fat Milk Half Gallon, $3.19 (no sale), 4.98¢/fl oz
- Alta Dena 2% Reduced Fat Milk, 1/2 gal, on sale for $3.50 (regular $3.69), \
5.47¢/fl oz
- Kroger® 2% Reduced Fat Milk Quart, $2.69 (no sale), 8.41¢/fl oz

These results are from the Ralphs Fresh Fare - Westwood store.
"""


def test_regular_in_parens_labels_the_next_price(q1: Case) -> None:
    report = grade(q1, Q1_REGULAR_IN_PARENS, DEALS)

    assert failed(report) == set()
    assert dict(report.correct)["promo_price"].passed


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$4.49 (regular $4.99)", [("4.49", False), ("4.99", True)]),
        ("$4.49 (regular price: $4.99)", [("4.49", False), ("4.99", True)]),
        ("$4.99 regular, now $4.49", [("4.99", True), ("4.49", False)]),
        ("$3.19 regular, no sale", [("3.19", True)]),
        ("~~$4.99~~ $4.49", [("4.99", True), ("4.49", False)]),
        ("costs $4.99, or $4.49 on sale", [("4.99", False), ("4.49", False)]),
    ],
)
def test_prices_marks_regular_prices(
    text: str, expected: list[tuple[str, bool]]
) -> None:
    assert prices(text) == [(Decimal(a), was) for a, was in expected]


def test_pass_rates_count_each_rule_and_failed_runs(q1: Case) -> None:
    good = grade(q1, GOOD, DEALS)
    list_answer = grade(
        q1, "Options:\n- Ralphs 2% Reduced Fat Milk Gallon: $4.49 on sale", DEALS
    )

    rates = {
        (section, name): passes
        for section, name, passes in pass_rates(q1, [good, list_answer, None])
    }

    assert rates[("correct_when", "leads_with_one_pick")] == 1  # good only
    assert rates[("correct_when", "pick_is_lowest_per_ounce")] == 2
    assert rates[("wrong_when", "leads_with_biggest_discount")] == 2
    assert rates[("setup", "expected prices")] == 2  # the failed run counts as 0
    assert len(rates) == len(good.setup) + good.rules_total


def test_pass_rates_with_every_run_failed_has_no_setup_rows(q1: Case) -> None:
    rates = pass_rates(q1, [None, None])

    assert {section for section, _, _ in rates} == {"correct_when", "wrong_when"}
    assert all(passes == 0 for _, _, passes in rates)


@pytest.mark.parametrize("text", ["0", "-2"])
def test_runs_must_be_positive(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int(text)


@pytest.mark.parametrize(("show_all", "printed"), [(False, False), (True, True)])
def test_passing_answer_prints_only_with_show_all(
    q1: Case,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    show_all: bool,
    printed: bool,
) -> None:
    result = AgentResult(answer=GOOD, deals=DEALS)
    monkeypatch.setattr(run_evals, "run_case", lambda case: result)

    report = run_once(q1, verbose=False, show_all=show_all)

    assert report is not None
    assert report.passed
    assert ("Best pick: Ralphs" in capsys.readouterr().out) is printed
