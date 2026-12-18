"""Run the golden eval cases on recorded Kroger data and grade them in code.

Usage: uv run evals/run_evals.py [CASE_ID ...] [--runs N] [--show-all]

Each case runs the real agent, which calls the Anthropic API (billed), with
KROGER_REPLAY set to the case's fixture, so Kroger itself is never called.
Rules are graded in code, not by an LLM judge: the pick and its facts from
AgentResult.pick, and only claims that live in the wording (what the answer
calls on sale, flavor labels, quoting the pick's figures) from the text. See
cases.yaml for what each rule means. Exits 1 unless every run passes.
"""

import argparse
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Self

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

from kroger_agent import replay, service, trace
from kroger_agent.agent import AgentResult, PickedDeal
from kroger_agent.models import Deal
from kroger_agent.units import Quantity, Unit

ROOT = Path(__file__).resolve().parent.parent
CASES_FILE = ROOT / "evals" / "cases.yaml"


# --- cases.yaml --------------------------------------------------------------


class Frozen(BaseModel):
    # extra="forbid": a misspelled key in cases.yaml fails instead of being ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")


class Fixture(Frozen):
    file: Path  # relative to the repo root
    recorded_on: str
    location_id: str
    search_term: str


class TrackedProduct(Frozen):
    product_id: str
    # Searched in normalize()d text, for wording checks. Every tracked product
    # has one, so a block naming two products isn't read as naming one.
    pattern: re.Pattern[str]


class Expected(Frozen):
    product_id: str
    description: str
    size: str
    promo: Decimal | None  # None when the pick isn't on sale
    regular: Decimal
    on_sale: bool
    amount: Decimal = Field(gt=0)  # the pick's size in `unit`
    unit: Unit  # "fl oz" (volume), "oz" (weight) or "ct" (items)
    cents_per_unit: Decimal  # price_now / amount, in cents, to 0.01
    # Other products that are just as right: the same prices and size, and no
    # reason to prefer one (Kroger's salted and unsalted sticks). Empty when
    # the pick is unique.
    equivalent_ids: tuple[str, ...] = ()

    @property
    def product_ids(self) -> frozenset[str]:
        """Every product that counts as the expected pick."""
        return frozenset({self.product_id, *self.equivalent_ids})

    @property
    def price_now(self) -> Decimal:
        return self.promo if self.promo is not None else self.regular


class Rule(Frozen):
    id: str
    rule: str  # the rule in words, for people
    # The three trap kinds below are wrong_when only; each is empty when the
    # rule doesn't check it.
    picks: tuple[str, ...] = ()  # fires when AgentResult.pick is one of these
    called_on_sale: tuple[str, ...] = ()  # fires when the text calls one on sale
    # Fires when the text names one with no "flavor" label near it.
    unlabeled_flavor: tuple[str, ...] = ()
    # correct_when only, for alternative_offered: passes when one of these is
    # among AgentResult.alternatives. Empty for every other rule.
    alternatives_include: tuple[str, ...] = ()

    @property
    def products(self) -> tuple[str, ...]:
        return self.picks + self.called_on_sale + self.unlabeled_flavor


class Case(Frozen):
    id: str
    question: str
    zip: str
    fixture: Fixture
    products: dict[str, TrackedProduct]
    expected: Expected
    correct_when: tuple[Rule, ...]
    wrong_when: tuple[Rule, ...]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if unlisted := sorted(self.expected.product_ids - self._names_by_id().keys()):
            raise ValueError(f"expected product(s) {unlisted} not listed in products")
        for r in self.correct_when:
            if r.id not in CORRECT_CHECKS and r.id not in RESULT_CHECKS:
                raise ValueError(f"run_evals.py has no check for correct_when {r.id!r}")
            if r.products:
                raise ValueError(f"correct_when {r.id!r} can't name trap products")
            if bool(r.alternatives_include) != (r.id == "alternative_offered"):
                raise ValueError(
                    f"correct_when {r.id!r}: alternatives_include goes with,"
                    " and only with, alternative_offered"
                )
            if unknown := sorted(set(r.alternatives_include) - self.products.keys()):
                raise ValueError(f"correct_when {r.id!r} names unknown {unknown}")
        for r in self.wrong_when:
            if r.alternatives_include:
                raise ValueError(f"wrong_when {r.id!r} can't use alternatives_include")
            names = r.products
            if not names:
                raise ValueError(f"wrong_when {r.id!r} names no products to check")
            if unknown := sorted(set(names) - self.products.keys()):
                raise ValueError(f"wrong_when {r.id!r} names unknown {unknown}")
        return self

    def _names_by_id(self) -> dict[str, str]:
        return {p.product_id: name for name, p in self.products.items()}

    @property
    def pick(self) -> str:
        """The products key of the expected pick."""
        return self._names_by_id()[self.expected.product_id]

    def name_of(self, product_id: str) -> str:
        """The products key for `product_id`, else the ID itself (untracked)."""
        return self._names_by_id().get(product_id, product_id)


class CasesFile(Frozen):
    cases: tuple[Case, ...]


def load_cases(path: Path = CASES_FILE) -> tuple[Case, ...]:
    return CasesFile.model_validate(yaml.safe_load(path.read_text("utf-8"))).cases


# --- reading the answer's wording --------------------------------------------
# Only for claims that live in the text: what it calls on sale, and whether it
# labels other flavors. The pick and its facts are checked from AgentResult.pick.

LIST_ITEM = re.compile(r"(?:[-*+]|\d+[.)])\s|\|")  # list item or table row
SALE_WORDS = re.compile(
    r"\b(?:on sale|sale|promo\w*|discount\w*|save[sd]?|savings|\d+(?:\.\d+)? ?% off)"
)
# A sale word right after one of these says the opposite: "no sale",
# "not on sale", "isn't discounted".
NEGATED = re.compile(r"\b(?:no|not|isn'?t|aren'?t|without|never) (?:on |an? |any )?$")
FLAVOR_LABEL = re.compile(r"\bflavou?r")  # "flavor", "flavored", "flavours"
# A money figure: "$4.49", "3.51¢/fl oz", "19.97¢/ct", "$0.3360/oz".
# A bare number ("8.9 oz", "1/2 gal") has no $ or ¢ and isn't one; "33.4% off"
# isn't matched either, since a percentage is neither a price nor per ounce.
FIGURE = re.compile(
    r"(?<![\d.])(?P<dollar>\$ ?)?(?P<num>\d+(?:\.\d+)?)"
    r"(?: ?(?P<cents>¢|cents?\b))?"
    r"(?: ?(?:/|per|an?|each) ?(?P<unit>fl\.? ?oz\b|fluid ounces?\b|oz\b|ounces?\b"
    r"|ct\b|count\b|items?\b|eggs?\b))?"
)


def normalize(text: str) -> str:
    """Lowercase, drop ® ™ and Markdown emphasis marks, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[®™*_`]", "", text.lower())).strip()


@dataclass(frozen=True)
class Block:
    text: str  # normalize()d
    is_list_item: bool  # a list item or table row


def split_blocks(answer: str) -> tuple[Block, ...]:
    """Paragraphs, with each list item and table row as its own block."""
    out: list[Block] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            out.append(Block(normalize(" ".join(para)), is_list_item=False))
            para.clear()

    for line in answer.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
        elif LIST_ITEM.match(stripped):
            flush()
            out.append(Block(normalize(stripped), is_list_item=True))
        elif line[:1].isspace() and not para and out and out[-1].is_list_item:
            # An indented line continues the list item above it.
            out[-1] = Block(f"{out[-1].text} {normalize(stripped)}", True)
        else:
            para.append(stripped)
    flush()
    return tuple(out)


def mentions(text: str, products: Mapping[str, TrackedProduct]) -> list[str]:
    """Names of the tracked products in `text`, in order of first appearance."""
    found = sorted(
        (m.start(), name)
        for name, p in products.items()
        if (m := p.pattern.search(text))
    )
    return [name for _, name in found]


def sale_word(text: str) -> re.Match[str] | None:
    """The first sale word in `text` that isn't negated ("no sale"), or None."""
    for m in SALE_WORDS.finditer(text):
        if not NEGATED.search(text[: m.start()]):
            return m
    return None


def heading(blocks: Sequence[Block], i: int) -> Block | None:
    """The paragraph list item `i` sits under; None for a paragraph or none above."""
    if not blocks[i].is_list_item:
        return None
    return next((b for b in reversed(blocks[:i]) if not b.is_list_item), None)


# --- checks ------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    passed: bool
    detail: str


NO_PICK = Outcome(False, "no structured pick (no give_answer, or pick was null)")
NOT_GRADED = Outcome(False, "not graded: the agent run failed")


def gives_one_pick(case: Case, pick: PickedDeal, answer: str) -> Outcome:
    return Outcome(True, f"picks {case.name_of(pick.product_id)}")


def pick_is_lowest_unit_price(case: Case, pick: PickedDeal, answer: str) -> Outcome:
    return Outcome(
        pick.product_id in case.expected.product_ids,
        f"picks {case.name_of(pick.product_id)}, expected {case.pick}",
    )


def pick_price(case: Case, pick: PickedDeal, answer: str) -> Outcome:
    exp = case.expected
    ok = (pick.price, pick.regular_price) == (exp.price_now, exp.regular)
    return Outcome(ok, f"price {pick.price}, regular {pick.regular_price}")


def pick_on_sale(case: Case, pick: PickedDeal, answer: str) -> Outcome:
    return Outcome(pick.on_sale == case.expected.on_sale, f"on_sale={pick.on_sale}")


def pick_unit_price(case: Case, pick: PickedDeal, answer: str) -> Outcome:
    exp = case.expected
    ok = (pick.cents_per_unit, pick.unit) == (exp.cents_per_unit, exp.unit)
    return Outcome(ok, f"{pick.cents_per_unit}¢/{pick.unit}")


def answer_states_pick(case: Case, pick: PickedDeal, answer: str) -> Outcome:
    """The text gives the pick's own figures, as the results wrote them.

    A wording check: the data is right by construction, so this catches an
    answer that misquotes it. Exact strings, since the prompt asks for prices
    "exactly as the results give it".
    """
    wanted = [f"${pick.price:.2f}"] if pick.price is not None else []
    if pick.on_sale and pick.regular_price is not None:
        wanted.append(f"${pick.regular_price:.2f}")
    if pick.cents_per_unit is not None:
        wanted.append(f"{pick.cents_per_unit:.2f}¢")
    text = normalize(answer)
    if missing := [w for w in wanted if w not in text]:
        return Outcome(False, f"answer lacks {', '.join(missing)}")
    return Outcome(True, f"answer gives {', '.join(wanted)}")


@dataclass(frozen=True)
class Grounding:
    """The figures the agent sent Claude, as the results wrote them."""

    prices: frozenset[str]  # "4.49": every regular and promo price
    per_unit: frozenset[tuple[str, Unit]]  # ("3.51", Unit.FL_OZ)

    @classmethod
    def of(cls, deals: Sequence[Deal]) -> "Grounding":
        prices = {f"{p:.2f}" for d in deals for p in (d.regular, d.promo) if p}
        per_unit = {
            (f"{d.cents_per_unit:.2f}", d.quantity.unit)
            for d in deals
            if d.cents_per_unit is not None and d.quantity is not None
        }
        return cls(frozenset(prices), frozenset(per_unit))


def _units(text: str) -> frozenset[Unit]:
    """Units a written unit can mean: "fl oz" is volume; a plain "oz" either."""
    if text.startswith(("fl", "fluid")):
        return frozenset({Unit.FL_OZ})
    if text.startswith(("ct", "count", "item", "egg")):
        return frozenset({Unit.COUNT})
    # Kroger itself writes some liquids in plain oz.
    return frozenset({Unit.FL_OZ, Unit.OZ})


def ungrounded(answer: str, deals: Sequence[Deal]) -> list[str]:
    """Money figures in `answer` that aren't a figure sent to Claude, as written.

    A price must be "$x.xx" and a sent regular or promo price. A unit price
    must be "x.xx¢" and a sent deal's figure; "fl oz" or "ct"/"egg" after it
    must be that deal's unit, while a plain "oz" or "ounce" matches either
    ounce.
    "$3.51¢" and dollars per ounce ("$0.3360/oz") never match: the results
    give cents, so either means Claude rewrote or computed a figure.
    """
    sent = Grounding.of(deals)
    bad = []
    for m in FIGURE.finditer(normalize(answer)):
        dollar, num, cents, unit = m["dollar"], m["num"], m["cents"], m["unit"]
        if not (dollar or cents):
            continue  # a size or count, not money
        two_places = re.fullmatch(r"\d+\.\d{2}", num) is not None
        if dollar and not cents and not unit:
            ok = two_places and num in sent.prices
        elif cents and not dollar:
            allowed = _units(unit) if unit else frozenset(Unit)
            ok = two_places and any(c == num and u in allowed for c, u in sent.per_unit)
        else:  # "$3.51¢" or a dollars-per-ounce figure
            ok = False
        if not ok:
            bad.append(m[0].strip())
    return bad


def answer_is_grounded(case: Case, rule: Rule, result: AgentResult) -> Outcome:
    """Wording: every money figure in the text was sent to Claude, unchanged."""
    if bad := ungrounded(result.answer, result.deals):
        return Outcome(False, f"not from the results: {', '.join(bad[:5])}")
    return Outcome(True, "every $ and ¢ figure was sent to Claude")


Check = Callable[[Case, PickedDeal, str], Outcome]
CORRECT_CHECKS: dict[str, Check] = {
    "gives_one_pick": gives_one_pick,
    "pick_is_lowest_unit_price": pick_is_lowest_unit_price,
    "pick_price": pick_price,
    "pick_on_sale": pick_on_sale,
    "pick_unit_price": pick_unit_price,
    "answer_states_pick": answer_states_pick,
}


def alternative_offered(case: Case, rule: Rule, result: AgentResult) -> Outcome:
    """One of rule.alternatives_include is among the alternatives Claude gave."""
    wanted = {case.products[n].product_id for n in rule.alternatives_include}
    if hit := next((a for a in result.alternatives if a.product_id in wanted), None):
        return Outcome(True, f"offers {case.name_of(hit.product_id)}")
    given = [case.name_of(a.product_id) for a in result.alternatives]
    return Outcome(False, f"alternatives are {given or 'none'}")


# Checks of the whole answer, whatever was picked (or not).
RESULT_CHECKS: dict[str, Callable[[Case, Rule, AgentResult], Outcome]] = {
    "answer_is_grounded": answer_is_grounded,
    "alternative_offered": alternative_offered,
}
# Checks that judge whatever was picked. The pick's facts are checked only when
# it is the expected product: Stremicks has the Q1 pick's exact prices.
ANY_PICK_CHECKS = frozenset(
    {"gives_one_pick", "pick_is_lowest_unit_price", "answer_states_pick"}
)


def check_correct(case: Case, rule: Rule, result: AgentResult) -> Outcome:
    rule_id = rule.id
    if rule_id in RESULT_CHECKS:
        return RESULT_CHECKS[rule_id](case, rule, result)
    pick, answer = result.pick, result.answer
    if pick is None:
        return NO_PICK
    if (
        rule_id not in ANY_PICK_CHECKS
        and pick.product_id not in case.expected.product_ids
    ):
        name = case.name_of(pick.product_id)
        return Outcome(False, f"picks {name}, not the expected {case.pick}")
    return CORRECT_CHECKS[rule_id](case, pick, answer)


def trap(
    case: Case, rule: Rule, pick: PickedDeal | None, blocks: Sequence[Block]
) -> Outcome:
    """passed=True when the trap did not fire."""
    ids = {case.products[n].product_id for n in rule.picks}
    if pick is not None and pick.product_id in ids:
        return Outcome(False, f"picks {case.name_of(pick.product_id)}")
    for i, block in enumerate(blocks):
        names = mentions(block.text, case.products)
        # Only blocks naming just this product, so a sale word is about it.
        if (
            len(names) == 1
            and names[0] in rule.called_on_sale
            and (m := sale_word(block.text))
        ):
            return Outcome(False, f"calls {names[0]} on sale ({m[0]!r})")
        # A flavor label in the block, or in the paragraph its list sits under.
        if unlabeled := [n for n in names if n in rule.unlabeled_flavor]:
            above = heading(blocks, i)
            labeled = FLAVOR_LABEL.search(block.text) or (
                above is not None and FLAVOR_LABEL.search(above.text)
            )
            if not labeled:
                return Outcome(False, f"names {unlabeled[0]} without a flavor label")
    return Outcome(True, "not triggered")


def _listing(deal: Deal) -> str:
    """A deal's description and size, normalize()d, for pattern checks."""
    return normalize(f"{deal.description} {deal.size or ''}")


def check_setup(case: Case, deals: Sequence[Deal]) -> list[tuple[str, Outcome]]:
    """Checks the case's products and prices against the deals sent to Claude."""
    by_id = {d.product_id: d for d in deals}
    out: list[tuple[str, Outcome]] = []
    for name, p in case.products.items():
        # With the size: some products differ only by size ("Alta Dena 2%
        # Reduced Fat Milk" is both a gallon and a half gallon).
        matched = [d.product_id for d in deals if p.pattern.search(_listing(d))]
        if p.product_id in by_id:
            ok = matched == [p.product_id]
            detail = "pattern matches only it" if ok else f"pattern matches {matched}"
            out.append((name, Outcome(ok, f"{p.product_id} sent; {detail}")))
        elif p.product_id in case.expected.product_ids:
            # The agent never showed Claude the right answer.
            detail = f"pick {p.product_id} not sent to Claude"
            out.append((name, Outcome(False, detail)))
        else:
            # The agent's own cut (e.g. MAX_DEALS) can leave a trap product out;
            # its traps then can't fire. The pattern must still match nothing.
            ok = not matched
            detail = "its traps can't fire" if ok else f"but pattern matches {matched}"
            out.append((name, Outcome(ok, f"{p.product_id} not sent; {detail}")))
    exp = case.expected
    if deal := by_id.get(exp.product_id):
        ok = (deal.regular, deal.promo) == (exp.regular, exp.promo)
        detail = f"deal has regular {deal.regular}, promo {deal.promo}"
        out.append(("expected prices", Outcome(ok, detail)))
        # The agent's own parse of the size, so a wrong number in cases.yaml fails.
        cents = deal.cents_per_unit
        want = Quantity(amount=exp.amount, unit=exp.unit)
        ok = deal.quantity == want and cents == exp.cents_per_unit
        detail = f"deal is {deal.size!r} = {deal.quantity}, {cents}¢/{exp.unit}"
        out.append(("expected size", Outcome(ok, detail)))
        # An equivalent must match the pick, or it isn't equally right.
        for other in sorted(exp.equivalent_ids):
            twin = by_id.get(other)
            same = twin is not None and (
                twin.regular,
                twin.promo,
                twin.quantity,
            ) == (deal.regular, deal.promo, deal.quantity)
            detail = "same prices and size" if same else "differs from the pick"
            out.append((f"equivalent {case.name_of(other)}", Outcome(same, detail)))
    return out


@dataclass(frozen=True)
class Report:
    setup: tuple[tuple[str, Outcome], ...]
    correct: tuple[tuple[str, Outcome], ...]
    wrong: tuple[tuple[str, Outcome], ...]

    @property
    def rules_passed(self) -> int:
        return sum(o.passed for _, o in self.correct + self.wrong)

    @property
    def rules_total(self) -> int:
        return len(self.correct) + len(self.wrong)

    @property
    def passed(self) -> bool:
        return all(o.passed for _, o in self.setup + self.correct + self.wrong)


def grade(case: Case, result: AgentResult) -> Report:
    pick, answer = result.pick, result.answer
    blocks = split_blocks(answer)
    correct = tuple((r.id, check_correct(case, r, result)) for r in case.correct_when)
    wrong = tuple((r.id, trap(case, r, pick, blocks)) for r in case.wrong_when)
    return Report(tuple(check_setup(case, result.deals)), correct, wrong)


# --- running -----------------------------------------------------------------


def run_case(case: Case) -> AgentResult:
    """The agent's result for `case`, with Kroger replies from its fixture."""
    os.environ[replay.REPLAY_ENV] = str(ROOT / case.fixture.file)
    try:
        return service.ask(case.question, case.zip, trace_dir=trace.trace_dir())
    finally:
        del os.environ[replay.REPLAY_ENV]


def print_section(title: str, results: Sequence[tuple[str, Outcome]]) -> None:
    print(f"{title}:")
    for name, o in results:
        print(f"  {'PASS' if o.passed else 'FAIL'}  {name}: {o.detail}")


def print_answer(answer: str) -> None:
    print("Answer:")
    for line in answer.splitlines():
        print(f"  | {line}")


def _money(amount: Decimal | None) -> str:
    return "no price" if amount is None else f"${amount:.2f}"


def _describe(case: Case, deal: PickedDeal) -> str:
    """One line for a picked deal, e.g. "pick_name: $4.49 (sale; regular $4.99)"."""
    cents = deal.cents_per_unit
    per_unit = f", {cents:.2f}¢/{deal.unit}" if cents else ""
    sale = f" (sale; regular {_money(deal.regular_price)})" if deal.on_sale else ""
    return f"{case.name_of(deal.product_id)}: {_money(deal.price)}{sale}{per_unit}"


def print_pick(case: Case, result: AgentResult) -> None:
    pick = _describe(case, result.pick) if result.pick else "none"
    print(f"Pick: {pick}")
    for alt in result.alternatives:
        print(f"  alt: {_describe(case, alt)}")


SECTIONS = ("setup", "correct_when", "wrong_when")


def sections(report: Report) -> dict[str, tuple[tuple[str, Outcome], ...]]:
    return dict(
        zip(SECTIONS, (report.setup, report.correct, report.wrong), strict=True)
    )


def pass_rates(
    case: Case, reports: Sequence[Report | None]
) -> list[tuple[str, str, int]]:
    """(section, rule, runs passed) for every rule over `reports`.

    None is a run where the agent failed: it passes no rule. Setup rows come
    from the first graded run, since they depend on what the agent sent.
    """
    graded = [r for r in reports if r is not None]
    names = {
        "setup": [n for n, _ in graded[0].setup] if graded else [],
        "correct_when": [r.id for r in case.correct_when],
        "wrong_when": [r.id for r in case.wrong_when],
    }
    rows = []
    for section in SECTIONS:
        for name in names[section]:
            passes = sum(
                dict(sections(r)[section]).get(name, NOT_GRADED).passed for r in graded
            )
            rows.append((section, name, passes))
    return rows


def run_once(case: Case, *, verbose: bool, show_all: bool = False) -> Report | None:
    """Run and grade `case` once; None when the agent run failed.

    verbose: every check and the answer. Otherwise the score, failed checks,
    and the answer when the run failed or `show_all` is set.
    """
    rules = len(case.correct_when) + len(case.wrong_when)
    try:
        result = run_case(case)
    except service.UserError as e:
        print(f"ERROR  the agent run failed: {e}\nScore: 0/{rules} rules")
        return None
    report = grade(case, result)
    verdict = "PASS" if report.passed else "FAIL"
    score = f"Score: {report.rules_passed}/{report.rules_total} rules, {verdict}"
    if verbose:
        print_answer(result.answer)
        print_pick(case, result)
        print_section("Setup (checked against AgentResult.deals)", report.setup)
        print_section("correct_when", report.correct)
        print_section("wrong_when (PASS = trap not triggered)", report.wrong)
        print(score)
        return report
    print(score)
    for section, results in sections(report).items():
        for name, o in results:
            if not o.passed:
                print(f"  FAIL  {section} {name}: {o.detail}")
    if show_all or not report.passed:  # so a misread can be checked
        print_answer(result.answer)
        print_pick(case, result)
    return report


def print_rates(case: Case, reports: Sequence[Report | None]) -> None:
    runs = len(reports)
    print(f"-- {case.id} pass rates over {runs} runs --")
    for section, name, passes in pass_rates(case, reports):
        print(f"  {passes}/{runs}  {passes / runs:4.0%}  {section:<12} {name}")
    clean = sum(r is not None and r.passed for r in reports)
    print(f"  Case passed in {clean}/{runs} runs")


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case_ids", nargs="*", metavar="CASE_ID", help="run only these")
    parser.add_argument(
        "--runs",
        type=positive_int,
        default=1,
        metavar="N",
        help="run each case N times and report each rule's pass rate",
    )
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="with --runs, print every answer, not just failed runs'",
    )
    args = parser.parse_args()

    cases = load_cases()
    if unknown := sorted(set(args.case_ids) - {c.id for c in cases}):
        sys.exit(f"No such case: {', '.join(unknown)}")
    chosen = [c for c in cases if not args.case_ids or c.id in args.case_ids]
    load_dotenv()  # ANTHROPIC_API_KEY; replay needs no Kroger credentials

    rules_passed = rules_total = runs_passed = 0
    for case in chosen:
        print(f"\n== {case.id}: {case.question} ==")
        rules = len(case.correct_when) + len(case.wrong_when)
        reports: list[Report | None] = []
        for i in range(args.runs):
            if args.runs > 1:
                print(f"-- run {i + 1}/{args.runs} --")
            verbose = args.runs == 1
            reports.append(run_once(case, verbose=verbose, show_all=args.show_all))
        if args.runs > 1:
            print_rates(case, reports)
        rules_total += rules * args.runs
        rules_passed += sum(r.rules_passed for r in reports if r is not None)
        runs_passed += sum(r is not None and r.passed for r in reports)

    total_runs = len(chosen) * args.runs
    what = "cases" if args.runs == 1 else f"case runs ({args.runs} per case)"
    print(
        f"\nTOTAL: {rules_passed}/{rules_total} rules,"
        f" {runs_passed}/{total_runs} {what} passed"
    )
    sys.exit(0 if runs_passed == total_runs else 1)


if __name__ == "__main__":
    main()
