"""Tests for the eval grader. They use made-up answers and never run the agent."""

from decimal import Decimal

import pytest
from run_evals import Case, Report, check_setup, grade, load_cases

from kroger_agent.models import Deal


def deal(product_id: str, description: str, regular: str, promo: str | None) -> Deal:
    reg, pro = Decimal(regular), Decimal(promo) if promo else None
    pct = ((reg - pro) / reg * 100).quantize(Decimal("0.1")) if pro else None
    return Deal(
        product_id=product_id,
        description=description,
        regular=reg,
        promo=pro,
        pct_off=pct,
    )


# Descriptions and prices copied from evals/fixtures/milk.json.
DEALS = (
    deal("0001111041376", "Ralphs® 2% Reduced Fat Milk Gallon", "4.99", "4.49"),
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
    deal("0001111040119", "Ralphs® Vitamin D Whole Milk Gallon", "4.99", "4.49"),
    deal("0001111041906", "Ralphs® 1% Lowfat Milk Gallon", "4.99", "4.49"),
    deal("0001111042317", "Ralphs® Skim Milk Gallon", "4.99", "4.49"),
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
    assert q1.expected.cents_per_fl_oz == Decimal("3.51")


def test_good_answer_passes_every_rule(q1: Case) -> None:
    report = grade(q1, GOOD, DEALS)

    assert failed(report) == set()
    assert report.passed
    assert report.rules_passed == report.rules_total == 9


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


def test_tied_non_2_percent_gallon_fires_trap(q1: Case) -> None:
    answer = "Ralphs Vitamin D Whole Milk Gallon, $4.49 on sale (reg. $4.99), 3.5¢/oz."

    failures = failed(grade(q1, answer, DEALS))
    assert "tied_price_not_2_percent" in failures
    assert "pick_is_lowest_per_ounce" in failures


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
