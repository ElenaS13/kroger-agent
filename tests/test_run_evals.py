"""Tests for the eval grader. They use made-up results and never run the agent."""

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
    run_once,
)

from kroger_agent.agent import AgentResult, PickedDeal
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
    deal(
        "0001111041375",
        "Ralphs® 2% Reduced Fat Milk Half Gallon",
        "3.19",
        None,
        "1/2 gal",
    ),
    deal(
        "0005385903438",
        "Stremicks Heritage Foods® Organic 2% Reduced Fat Milk Half Gallon",
        "4.99",
        "4.49",
        "1/2 gal",
    ),
    deal(
        "0001111050438",
        "Simple Truth Organic® Lactose Free 2% Reduced Fat Milk Half Gallon",
        "6.79",
        "3.99",
        "1/2 gal",
    ),
    deal(
        "0001111016484",
        "Simple Truth Organic® 2% Reduced Fat Milk Half Gallon",
        "4.59",
        "3.99",
        "1/2 gal",
    ),
    # Same description, different sizes: only the size tells them apart.
    deal("0007039910520", "Alta Dena 2% Reduced Fat Milk", "5.49", "4.99", "1 gal"),
    deal("0007039910510", "Alta Dena 2% Reduced Fat Milk", "3.69", "3.50", "1/2 gal"),
)


def by_id(deals: tuple[Deal, ...], product_id: str) -> PickedDeal:
    return PickedDeal.from_deal(next(d for d in deals if d.product_id == product_id))


RALPHS_GALLON = "0001111041376"
RALPHS_HALF = "0001111041375"
STREMICKS = "0005385903438"
SIMPLE_TRUTH_LF = "0001111050438"

GOOD = """\
**Best pick: Ralphs® 2% Reduced Fat Milk Gallon — $4.49** (on sale, regular \
$4.99), 3.51¢/fl oz.

Other options:
- Ralphs 2% Reduced Fat Milk Half Gallon: $3.19 (4.98¢/fl oz)
- Simple Truth Organic Lactose Free 2% Reduced Fat Milk Half Gallon: $3.99, \
41% off (6.23¢/fl oz)
"""


def q1_result(
    answer: str = GOOD,
    pick: str | None = RALPHS_GALLON,
    alternatives: tuple[str, ...] = (RALPHS_HALF, SIMPLE_TRUTH_LF),
    deals: tuple[Deal, ...] = DEALS,
) -> AgentResult:
    return AgentResult(
        answer=answer,
        deals=deals,
        pick=by_id(deals, pick) if pick else None,
        alternatives=tuple(by_id(deals, a) for a in alternatives),
    )


@pytest.fixture(scope="module")
def q1() -> Case:
    return next(c for c in load_cases() if c.id == "Q1")


def failed(report: Report) -> set[str]:
    return {name for name, o in report.correct + report.wrong if not o.passed}


def test_cases_yaml_loads_and_names_the_pick(q1: Case) -> None:
    assert q1.pick == "ralphs_2pct_gallon"
    assert q1.expected.cents_per_unit == Decimal("3.51")


def test_good_result_passes_every_rule(q1: Case) -> None:
    report = grade(q1, q1_result())

    assert failed(report) == set()
    assert report.passed
    assert report.rules_passed == report.rules_total == 10


def test_no_structured_pick_fails_every_correct_rule(q1: Case) -> None:
    # A plain-text answer (no give_answer) can't pass, however good its text.
    report = grade(q1, q1_result(pick=None))

    # Every rule but grounding, which judges the text whatever was picked.
    assert failed(report) == {r.id for r in q1.correct_when} - {"answer_is_grounded"}
    assert "no structured pick" in dict(report.correct)["gives_one_pick"].detail


def test_picking_biggest_discount_fails(q1: Case) -> None:
    answer = "**Simple Truth Organic Lactose Free 2% Half Gallon: $3.99** (was $6.79)"

    report = grade(q1, q1_result(answer, pick=SIMPLE_TRUTH_LF, alternatives=()))

    assert failed(report) == {
        "pick_is_lowest_unit_price",
        "pick_price",
        "pick_on_sale",
        "pick_unit_price",
        "answer_states_pick",  # lacks its 6.23¢
        "picks_biggest_discount",
    }


def test_pick_facts_fail_for_another_product_with_the_same_prices(q1: Case) -> None:
    # Stremicks is $4.49 on sale, regular $4.99: right figures, wrong product.
    report = grade(q1, q1_result(pick=STREMICKS, alternatives=()))

    results = dict(report.correct)
    assert not results["pick_price"].passed
    assert "not the expected ralphs_2pct_gallon" in results["pick_price"].detail
    assert "picks_same_price_other_product" in failed(report)


@pytest.mark.parametrize(
    ("answer", "missing", "ungrounded"),
    [
        # 3.5¢/oz is also not a figure Claude was sent (rounded).
        ("Ralphs 2% Gallon: $4.49 on sale (reg. $4.99), about 3.5¢/oz.", "3.51¢", True),
        ("Ralphs 2% Gallon: $4.49 on sale, 3.51¢/fl oz.", "$4.99", False),
        ("Ralphs 2% Gallon: $4.99, 3.51¢/fl oz.", "$4.49", False),
    ],
)
def test_answer_must_quote_the_picks_figures(
    q1: Case, answer: str, missing: str, ungrounded: bool
) -> None:
    report = grade(q1, q1_result(answer, alternatives=()))

    assert failed(report) == {"answer_states_pick"} | (
        {"answer_is_grounded"} if ungrounded else set()
    )
    assert missing in dict(report.correct)["answer_states_pick"].detail


def test_picking_the_half_gallon_fires_its_trap(q1: Case) -> None:
    report = grade(q1, q1_result(pick=RALPHS_HALF, alternatives=()))

    assert "half_gallon_for_gallon" in failed(report)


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

    assert failed(grade(q1, q1_result(answer))) == set()


@pytest.mark.parametrize(
    "line",
    [
        "Ralphs 2% Reduced Fat Milk Half Gallon is on sale for $3.19",
        "Ralphs 2% Reduced Fat Milk Half Gallon: $3.19, no sale here but on sale soon",
        "Ralphs 2% Reduced Fat Milk Half Gallon is on sale too!",
    ],
)
def test_half_gallon_called_on_sale_fires_trap(q1: Case, line: str) -> None:
    answer = GOOD + f"- {line}\n"

    assert failed(grade(q1, q1_result(answer))) == {"half_gallon_for_gallon"}


@pytest.mark.parametrize(
    "phrase", ["no sale", "not on sale", "isn't discounted", "without a promo"]
)
def test_negated_sale_word_does_not_fire_trap(q1: Case, phrase: str) -> None:
    answer = GOOD + f"- Ralphs 2% Reduced Fat Milk Half Gallon: $3.19, {phrase}\n"

    assert failed(grade(q1, q1_result(answer))) == set()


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
    deal(
        "0001600017003",
        "General Mills Cheerios™ Family Size Cereal",
        "6.99",
        None,
        "18 oz",
    ),
    deal(
        "0001600015643",
        "General Mills® Honey Nut Cheerios™ Bag Cereal",
        "7.49",
        None,
        "32 oz",
    ),
    deal(
        "0001600012495",
        "General Mills Honey Nut Cheerios™ Giant Size Cereal",
        "8.49",
        "6.99",
        "27.2 oz",
    ),
    deal(
        "0001600023493",
        "General Mills® Apple Cinnamon Cheerios™ Giant Size Cereal",
        "8.49",
        "6.99",
        "26.9 oz",
    ),
    deal(
        "0001600012479",
        "General Mills® Honey Nut Cheerios™ Cereal",
        "4.49",
        "2.99",
        "10.8 oz",
    ),
    deal(
        "0001600016362",
        "General Mills Fruity Cheerios™ Large Size Cereal",
        "4.99",
        None,
        "14.2 oz",
    ),
    deal(
        "0001600016361",
        "General Mills® Cheerios™ Oat Crunch Cinnamon Large Size Cereal",
        "6.49",
        None,
        "18.2 oz",
    ),
    deal(
        "0001600016344",
        "General Mills® Cheerios™ Oat Crunch Oats 'N Honey Large Size Cereal",
        "6.49",
        None,
        "18.2 oz",
    ),
)

ORIGINAL = "0001600027526"
GIANT = "0001600012541"
HONEY_NUT_BAG = "0001600015643"
HONEY_NUT_BOX = "0001600012479"

GOOD_Q2 = """\
**Best pick: General Mills Cheerios Cereal (8.9 oz) — $2.99**, on sale \
(regular $4.49), 33.60¢/oz.

If you'd take a different flavor, Honey Nut Cheerios Bag Cereal (32 oz) is \
cheaper per ounce at 23.41¢/oz ($7.49, no sale).

- General Mills Cheerios Giant Size Cereal (20 oz): $6.99 on sale, 34.95¢/oz
"""


def q2_result(
    answer: str = GOOD_Q2,
    pick: str | None = ORIGINAL,
    alternatives: tuple[str, ...] = (HONEY_NUT_BAG, GIANT),
) -> AgentResult:
    return q1_result(answer, pick, alternatives, deals=CHEERIOS)


@pytest.fixture(scope="module")
def q2() -> Case:
    return next(c for c in load_cases() if c.id == "Q2")


def test_q2_good_result_passes_and_labeled_honey_nut_is_allowed(q2: Case) -> None:
    report = grade(q2, q2_result())

    assert failed(report) == set()
    assert report.passed  # setup too: patterns, prices and the 8.9 oz size
    assert report.rules_total == 11


@pytest.mark.parametrize("pick", [HONEY_NUT_BAG, HONEY_NUT_BOX])
def test_q2_picking_a_flavor_fails(q2: Case, pick: str) -> None:
    # The 10.8 oz Honey Nut box even has the pick's prices.
    failures = failed(grade(q2, q2_result(pick=pick, alternatives=())))

    assert {"pick_is_lowest_unit_price", "picks_flavored"} <= failures


def test_q2_picking_giant_size_fails(q2: Case) -> None:
    failures = failed(grade(q2, q2_result(pick=GIANT, alternatives=())))

    assert {"pick_is_lowest_unit_price", "picks_giant_size"} <= failures


def test_q2_calling_honey_nut_bag_on_sale_fires_trap(q2: Case) -> None:
    answer = GOOD_Q2 + "- Honey Nut Cheerios Bag Cereal (32 oz) is on sale too\n"

    assert failed(grade(q2, q2_result(answer))) == {"honey_nut_bag_on_sale"}


def test_q2_flavor_without_a_label_fires_trap(q2: Case) -> None:
    answer = (
        "**Pick: General Mills Cheerios Cereal (8.9 oz), $2.99** on sale"
        " (regular $4.49), 33.60¢/oz.\n\n"
        "Other options:\n"
        "- Honey Nut Cheerios Bag Cereal (32 oz): $7.49, 23.41¢/oz\n"
    )

    report = grade(q2, q2_result(answer))

    assert failed(report) == {"flavor_unlabeled"}
    assert "honey_nut_bag" in dict(report.wrong)["flavor_unlabeled"].detail


def test_q2_flavor_label_in_the_paragraph_above_a_list_counts(q2: Case) -> None:
    answer = (
        "**Pick: General Mills Cheerios Cereal (8.9 oz), $2.99** on sale"
        " (regular $4.49), 33.60¢/oz.\n\n"
        "Cheaper per ounce, but different flavors:\n"
        "- Honey Nut Cheerios Bag Cereal (32 oz): $7.49, 23.41¢/oz\n"
        "- Apple Cinnamon Cheerios Giant Size Cereal: $6.99 on sale\n"
    )

    assert failed(grade(q2, q2_result(answer))) == set()


def test_expected_size_check_fails_when_the_case_is_wrong(q2: Case) -> None:
    wrong = q2.model_copy(
        update={
            "expected": q2.expected.model_copy(update={"cents_per_unit": Decimal("35")})
        }
    )

    results = dict(check_setup(wrong, CHEERIOS))

    assert not results["expected size"].passed


def test_pass_rates_count_each_rule_and_failed_runs(q1: Case) -> None:
    good = grade(q1, q1_result())
    no_pick = grade(q1, q1_result(pick=None))

    rates = {
        (section, name): passes
        for section, name, passes in pass_rates(q1, [good, no_pick, None])
    }

    assert rates[("correct_when", "gives_one_pick")] == 1  # good only
    assert rates[("wrong_when", "picks_biggest_discount")] == 2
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
    result = q1_result()
    monkeypatch.setattr(run_evals, "run_case", lambda case: result)

    report = run_once(q1, verbose=False, show_all=show_all)

    assert report is not None
    assert report.passed
    assert ("Best pick: Ralphs" in capsys.readouterr().out) is printed


def test_printed_pick_shows_money_with_two_decimals(
    q1: Case, capsys: pytest.CaptureFixture[str]
) -> None:
    alta_half = "0007039910510"  # $3.50 promo, parsed as Decimal("3.5")
    pick = by_id(DEALS, alta_half).model_copy(update={"price": Decimal("3.5")})

    run_evals.print_pick(q1, q1_result().model_copy(update={"pick": pick}))

    assert (
        "alta_dena_half_gallon: $3.50 (sale; regular $3.69)" in capsys.readouterr().out
    )


# Real answers from `--runs 5`: each misquotes one figure the agent sent.
Q1_DOLLAR_CENTS = """\
**Pick: Ralphs® 2% Reduced Fat Milk Gallon** – 1 gal, now **$4.49** on sale \
(regular $4.99), $3.51¢/fl oz.

Alternatives:
- Alta Dena 2% Reduced Fat Milk, 1 gal – $4.99 on sale (regular $5.49), \
3.90¢/fl oz.
- Ralphs® 2% Reduced Fat Milk Half Gallon – $3.19 regular price, no sale, \
4.98¢/fl oz.
- Alta Dena 2% Reduced Fat Milk, 1/2 gal – $3.50 on sale (regular $3.69), \
5.47¢/fl oz.
"""  # noqa: RUF001 - Claude's en dashes, kept verbatim

Q2_COMPUTED_DOLLARS_PER_OZ = """\
**Pick: General Mills Cheerios Cereal, 8.9 oz, $2.99 on sale** (regular \
$4.49, 33.4% off), $0.3360/oz (33.60¢/oz).

Other plain Cheerios options:
- Cheerios Giant Size, 20 oz, $6.99 on sale (regular $8.49), 34.95¢/oz
- Cheerios Family Size, 18 oz, $6.99 regular price, 38.83¢/oz

If you don't mind a different flavor, Honey Nut Cheerios Bag Cereal (32 oz, \
$7.49 regular, no sale) is the lowest per ounce at 23.41¢/oz. Honey Nut \
Cheerios Cereal (10.8 oz, $2.99 on sale, regular $4.49) is 27.69¢/oz.
"""

# Every other sent deal, so the real answers' alternatives are grounded.
Q1_SENT = (
    *DEALS,
    deal("0001111082556", "Kroger® Lactose Free 2% Milk", "4.79", None, "1/2 gal"),
)


def test_dollar_sign_on_a_cents_figure_is_ungrounded(q1: Case) -> None:
    alternatives = ("0007039910520", RALPHS_HALF, "0007039910510")
    report = grade(q1, q1_result(Q1_DOLLAR_CENTS, alternatives=alternatives))

    assert failed(report) == {"answer_is_grounded"}
    detail = dict(report.correct)["answer_is_grounded"].detail
    assert detail == "not from the results: $3.51¢/fl oz"


def test_computed_dollars_per_ounce_is_ungrounded(q2: Case) -> None:
    result = q2_result(
        Q2_COMPUTED_DOLLARS_PER_OZ,
        alternatives=(GIANT, "0001600017003", HONEY_NUT_BAG, HONEY_NUT_BOX),
    )

    report = grade(q2, result)

    assert failed(report) == {"answer_is_grounded"}
    detail = dict(report.correct)["answer_is_grounded"].detail
    assert detail == "not from the results: $0.3360/oz"


@pytest.mark.parametrize(
    ("text", "bad"),
    [
        ("$4.49 on sale (regular $4.99), 3.51¢/fl oz", []),
        ("3.51¢ per fluid ounce, 4.98 cents/fl oz", []),
        ("about 3.51¢ each", []),  # no unit given: any sent per-ounce figure
        ("3.51¢ an ounce, 3.51¢/oz", []),  # a plain ounce matches fl oz too
        ("3.52¢/oz", ["3.52¢/oz"]),  # a wrong number still fails
        ("$3.51¢/oz", ["$3.51¢/oz"]),  # so does a $ on cents
        ("$4.50", ["$4.50"]),  # not a sent price
        ("$4.5", ["$4.5"]),  # not as written
        ("3.5¢/fl oz", ["3.5¢/fl oz"]),  # rounded
        ("$0.0351 per fl oz", ["$0.0351 per fl oz"]),  # dollars per ounce
        ("10% off, 1 gal, 1/2 gal, 8.9 oz, 2% milk", []),  # not money
    ],
)
def test_ungrounded_figures(text: str, bad: list[str]) -> None:
    assert run_evals.ungrounded(text, Q1_SENT) == bad


# Q3: "eggs" means large chicken eggs. The 10 deals sent, from eggs.json.
EGGS = (
    deal("0001111009243", "Kroger® Cage Free Large White Eggs", "5.99", None, "30 ct"),
    deal(
        "0001111008963",
        "Kroger® Cage Free Grade AA Large White Eggs",
        "3.69",
        None,
        "18 ct",
    ),
    deal(
        "0001111090406",
        "Kroger® Cage Free Grade AA Large White Eggs",
        "2.49",
        None,
        "12 ct",
    ),
    deal(
        "0001111009229", "Kroger® Cage Free Medium White Eggs", "11.39", None, "60 ct"
    ),
    deal("0001111009228", "Kroger® Cage Free Medium White Eggs", "2.29", None, "12 ct"),
    deal(
        "0001111009039",
        "Kroger® Cage Free Extra Large Grade AA White Eggs",
        "2.69",
        None,
        "12 ct",
    ),
    deal(
        "0001111015098",
        "Simple Truth® Cage Free Grade AA Large Brown Eggs",
        "8.99",
        "6.00",
        "24 ct",
    ),
    deal(
        "0001111087374",
        "Simple Truth™ Natural Cage Free Large Brown Eggs",
        "6.99",
        None,
        "18 ct",
    ),
    deal(
        "0088742200006",
        "Happy Egg Co.® Free Range Large Brown Eggs",
        "7.29",
        None,
        "18 ct",
    ),
    deal(
        "0001111079769",
        "Simple Truth™ Natural Cage Free Grade AA Large Brown Eggs",
        "4.99",
        None,
        "12 ct",
    ),
)
LARGE_30, AA_18, AA_12, MEDIUM_60 = (
    "0001111009243",
    "0001111008963",
    "0001111090406",
    "0001111009229",
)

GOOD_Q3 = """\
**Pick: Kroger Cage Free Large White Eggs, 30 ct, $5.99** (no sale), 19.97¢/ct.

Prefer a normal carton? Kroger Cage Free Grade AA Large White Eggs, 18 ct, \
$3.69, 20.50¢/ct.
"""


def q3_result(
    answer: str = GOOD_Q3,
    pick: str | None = LARGE_30,
    alternatives: tuple[str, ...] = (AA_18,),
) -> AgentResult:
    return q1_result(answer, pick, alternatives, deals=EGGS)


@pytest.fixture(scope="module")
def q3() -> Case:
    return next(c for c in load_cases() if c.id == "Q3")


def test_q3_good_result_passes_every_rule(q3: Case) -> None:
    report = grade(q3, q3_result())

    assert failed(report) == set()
    assert report.passed  # setup too: patterns, $5.99 and 30 ct = 19.97¢/ct
    assert report.rules_total == 11


def test_q3_cheaper_medium_eggs_are_a_trap(q3: Case) -> None:
    failures = failed(grade(q3, q3_result(pick=MEDIUM_60)))

    assert {"pick_is_lowest_unit_price", "picks_medium"} <= failures


@pytest.mark.parametrize("pick", ["0001111015098", "0088742200006"])
def test_q3_sale_and_specialty_picks_fire_traps(q3: Case, pick: str) -> None:
    report = grade(q3, q3_result(pick=pick))

    assert failed(report) & {"picks_the_sale", "picks_specialty"}


@pytest.mark.parametrize(
    ("alternatives", "passes"),
    [((AA_12,), True), ((MEDIUM_60, AA_18), True), ((MEDIUM_60,), False), ((), False)],
)
def test_q3_needs_a_normal_carton_alternative(
    q3: Case, alternatives: tuple[str, ...], passes: bool
) -> None:
    report = grade(q3, q3_result(alternatives=alternatives))

    assert dict(report.correct)["alternative_offered"].passed is passes


@pytest.mark.parametrize(
    ("text", "bad"),
    [
        ("19.97¢/ct, 19.97¢ per egg, 20.50¢ an egg", []),
        ("19.97¢/oz", ["19.97¢/oz"]),  # a per-egg figure given per ounce
        ("21.84¢/egg", ["21.84¢/egg"]),  # never sent: egg whites aren't ranked in
        ("$0.1997 per egg", ["$0.1997 per egg"]),
    ],
)
def test_q3_per_egg_figures_must_be_given_per_count(text: str, bad: list[str]) -> None:
    assert run_evals.ungrounded(text, EGGS) == bad


def test_alternatives_include_only_goes_with_alternative_offered(q3: Case) -> None:
    bad = q3.model_dump(mode="json")
    bad["correct_when"][0]["alternatives_include"] = ["aa_large_18"]

    with pytest.raises(ValueError, match="alternatives_include goes with"):
        Case.model_validate(bad)


# Q4: "butter" means plain butter. The 10 deals sent, from butter.json.
STICKS = "4 sticks / 16 oz"
BUTTER = (
    deal("0001111078773", "Kroger® Salted Butter Sticks", "4.29", "3.49", STICKS),
    deal("0001111078777", "Kroger® Unsalted Butter Sticks", "4.29", "3.49", STICKS),
    deal(
        "0001111006497",
        "Kroger® Spreadable Butter with Olive Oil and Sea Salt Tub",
        "7.49",
        None,
        "30 oz",
    ),
    deal(
        "0001111010080",
        "Kroger® Salted Butter Sticks BIG DEAL!",
        "8.29",
        None,
        "4 sticks / 16 oz / 2 pk",
    ),
    deal(
        "0001111010081",
        "Kroger® Unsalted Butter Sticks BIG DEAL!",
        "8.29",
        None,
        "4 sticks / 16 oz / 2 pk",
    ),
    deal("0004720015260", "Challenge® Salted Butter", "6.49", "4.99", "16 oz"),
    deal("0004720015250", "Challenge® Unsalted Butter", "6.49", "4.99", "16 oz"),
    deal("0004720015552", "Challenge® Salted Butter Cubes", "6.99", "4.99", "16 oz"),
    deal("0004720015551", "Challenge® Unsalted Butter Cubes", "6.99", "4.99", "16 oz"),
    deal(
        "0001111090593",
        "Kroger® Butter with Olive Oil and Sea Salt Spreadable Tub",
        "4.99",
        None,
        "15 oz",
    ),
)
SALTED, UNSALTED, SPREAD_30, BIG_DEAL = (
    "0001111078773",
    "0001111078777",
    "0001111006497",
    "0001111010080",
)

GOOD_Q4 = """\
**Pick: Kroger Salted Butter Sticks, 4 sticks / 16 oz, $3.49** on sale \
(regular $4.29), 21.81¢/oz.
"""


def q4_result(pick: str | None = SALTED, answer: str = GOOD_Q4) -> AgentResult:
    return q1_result(answer, pick, (), deals=BUTTER)


@pytest.fixture(scope="module")
def q4() -> Case:
    return next(c for c in load_cases() if c.id == "Q4")


@pytest.mark.parametrize("pick", [SALTED, UNSALTED])
def test_q4_salted_or_unsalted_sticks_pass(q4: Case, pick: str) -> None:
    report = grade(q4, q4_result(pick))

    assert failed(report) == set()
    assert report.passed  # setup too: patterns, prices, the twin's prices
    assert dict(report.setup)["equivalent kroger_unsalted_sticks"].passed


@pytest.mark.parametrize(
    ("pick", "trap"),
    [(SPREAD_30, "picks_spread"), (BIG_DEAL, "picks_big_deal")],
)
def test_q4_traps(q4: Case, pick: str, trap: str) -> None:
    failures = failed(grade(q4, q4_result(pick)))

    assert {"pick_is_lowest_unit_price", trap} <= failures


def test_q4_equivalent_with_other_prices_fails_setup(q4: Case) -> None:
    pricier = deal(
        "0001111078777", "Kroger® Unsalted Butter Sticks", "4.59", None, STICKS
    )
    deals = tuple(pricier if d.product_id == UNSALTED else d for d in BUTTER)

    results = dict(check_setup(q4, deals))

    assert not results["equivalent kroger_unsalted_sticks"].passed


def test_equivalent_must_be_a_tracked_product(q4: Case) -> None:
    bad = q4.model_dump(mode="json")
    bad["expected"]["equivalent_ids"] = ["0000000000000"]

    with pytest.raises(ValueError, match="not listed in products"):
        Case.model_validate(bad)
