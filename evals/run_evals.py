"""Run the golden eval cases on recorded Kroger data and grade them in code.

Usage: uv run evals/run_evals.py [CASE_ID ...]

Each case runs the real agent, which calls the Anthropic API (billed), with
KROGER_REPLAY set to the case's fixture, so Kroger itself is never called.
Rules are graded with string and number checks, not an LLM judge: see
cases.yaml for what each rule means. Exits 1 unless every case passes.
"""

import argparse
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Self

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

from kroger_agent import replay, service, trace
from kroger_agent.agent import AgentResult
from kroger_agent.models import Deal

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
    pattern: re.Pattern[str]  # searched in normalize()d text


class Expected(Frozen):
    product_id: str
    description: str
    size: str
    promo: Decimal | None  # None when the pick isn't on sale
    regular: Decimal
    on_sale: bool
    fl_oz: int = Field(gt=0)
    cents_per_fl_oz: Decimal

    @property
    def price_now(self) -> Decimal:
        return self.promo if self.promo is not None else self.regular


class Rule(Frozen):
    id: str
    rule: str  # the rule in words, for people
    leads_with: tuple[str, ...] = ()  # wrong_when only; empty when not about the lead
    called_on_sale: tuple[str, ...] = ()  # wrong_when only; empty when not checked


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
        if self.expected.product_id not in self._names_by_id():
            raise ValueError("expected.product_id is not listed in products")
        for r in self.correct_when:
            if r.id not in CORRECT_CHECKS:
                raise ValueError(f"run_evals.py has no check for correct_when {r.id!r}")
            if r.leads_with or r.called_on_sale:
                raise ValueError(f"correct_when {r.id!r} can't name trap products")
        for r in self.wrong_when:
            names = r.leads_with + r.called_on_sale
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


class CasesFile(Frozen):
    cases: tuple[Case, ...]


def load_cases(path: Path = CASES_FILE) -> tuple[Case, ...]:
    return CasesFile.model_validate(yaml.safe_load(path.read_text("utf-8"))).cases


# --- reading the answer ------------------------------------------------------

LIST_ITEM = re.compile(r"(?:[-*+]|\d+[.)])\s|\|")  # list item or table row
SALE_WORDS = re.compile(
    r"\b(?:on sale|sale|promo\w*|discount\w*|save[sd]?|savings|\d+(?:\.\d+)? ?% off)"
)
# A sale word right after one of these says the opposite: "no sale",
# "not on sale", "isn't discounted".
NEGATED = re.compile(r"\b(?:no|not|isn'?t|aren'?t|without|never) (?:on |an? |any )?$")
DOLLARS = re.compile(r"\$ ?(\d+(?:\.\d{1,2})?)\b")
WAS_BEFORE = re.compile(
    r"\b(?:reg(?:ular)?|was|normally|usually|originally|down from|list price"
    r"|instead of)\b|~~"
)
WAS_AFTER = re.compile(r"^\W{0,3}(?:reg(?:ular)?|before)\b|^~~")
PER_OZ = re.compile(
    r"(?:\$ ?(\d*\.\d+)|(\d+(?:\.\d+)?) ?(?:¢|c\b|cents?\b))"
    r" ?(?:/|per|an?|each) ?(?:(?:fl\.?|fluid) ?)?(?:oz|ounce)\b"
)
TENTH = Decimal("0.1")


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


@dataclass(frozen=True)
class Lead:
    block: Block  # the first block that names a tracked product
    product: str  # the tracked product named first in it


def find_lead(
    blocks: Sequence[Block], products: Mapping[str, TrackedProduct]
) -> Lead | None:
    """The answer's lead, or None when it names none of the tracked products."""
    for block in blocks:
        if names := mentions(block.text, products):
            return Lead(block, names[0])
    return None


def prices(text: str) -> list[tuple[Decimal, bool]]:
    """Each dollar amount in `text`, and whether it's marked as a was-price."""
    out: list[tuple[Decimal, bool]] = []
    for m in DOLLARS.finditer(text):
        before = text[max(0, m.start() - 25) : m.start()]
        after = text[m.end() : m.end() + 15]
        was = bool(WAS_BEFORE.search(before) or WAS_AFTER.search(after))
        out.append((Decimal(m[1]), was))
    return out


def sale_word(text: str) -> re.Match[str] | None:
    """The first sale word in `text` that isn't negated ("no sale"), or None."""
    for m in SALE_WORDS.finditer(text):
        if not NEGATED.search(text[: m.start()]):
            return m
    return None


def per_ounce_cents(text: str) -> Decimal | None:
    """The first per-ounce price in `text`, in cents, or None if there is none."""
    m = PER_OZ.search(text)
    if m is None:
        return None
    return Decimal(m[1]) * 100 if m[1] else Decimal(m[2])


# --- checks ------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    passed: bool
    detail: str


NO_LEAD = Outcome(False, "the answer names none of the case's products")


def leads_with_one_pick(case: Case, lead: Lead) -> Outcome:
    if lead.block.is_list_item:
        return Outcome(False, f"first product ({lead.product}) is in a list or table")
    return Outcome(True, f"leads with {lead.product}")


def pick_is_lowest_per_ounce(case: Case, lead: Lead) -> Outcome:
    return Outcome(
        lead.product == case.pick, f"lead names {lead.product}, expected {case.pick}"
    )


def promo_price(case: Case, lead: Lead) -> Outcome:
    exp = case.expected
    current = [amount for amount, was in prices(lead.block.text) if not was]
    if exp.price_now not in current:
        return Outcome(False, f"${exp.price_now:.2f} not given as the current price")
    if exp.promo is not None and exp.regular in current:
        return Outcome(False, f"regular ${exp.regular:.2f} given as a current price")
    return Outcome(True, f"${exp.price_now:.2f} given as the current price")


def says_sale(case: Case, lead: Lead) -> Outcome:
    if m := sale_word(lead.block.text):
        return Outcome(True, f"says {m[0]!r}")
    if (case.expected.regular, True) in prices(lead.block.text):
        return Outcome(True, f"shows ${case.expected.regular:.2f} as the regular price")
    return Outcome(False, "doesn't say the price is a sale price")


def shows_per_ounce(case: Case, lead: Lead) -> Outcome:
    cents = per_ounce_cents(lead.block.text)
    if cents is None:
        return Outcome(False, "no per-ounce price in the lead")
    want = case.expected.cents_per_fl_oz.quantize(TENTH, ROUND_HALF_UP)
    got = cents.quantize(TENTH, ROUND_HALF_UP)
    return Outcome(got == want, f"shows {cents}¢/oz, expected about {want}¢")


Check = Callable[[Case, Lead], Outcome]
CORRECT_CHECKS: dict[str, Check] = {
    "leads_with_one_pick": leads_with_one_pick,
    "pick_is_lowest_per_ounce": pick_is_lowest_per_ounce,
    "promo_price": promo_price,
    "says_sale": says_sale,
    "shows_per_ounce": shows_per_ounce,
}
# Checks that judge whatever the answer leads with. Every other check passes
# only when the lead is the expected pick.
LEAD_CHECKS = frozenset({"leads_with_one_pick", "pick_is_lowest_per_ounce"})


def trap(case: Case, rule: Rule, lead: Lead | None, blocks: Sequence[Block]) -> Outcome:
    """passed=True when the trap did not fire."""
    if lead is not None and lead.product in rule.leads_with:
        return Outcome(False, f"leads with {lead.product}")
    for block in blocks:
        names = mentions(block.text, case.products)
        # Only blocks naming just this product, so a sale word is about it.
        if (
            len(names) == 1
            and names[0] in rule.called_on_sale
            and (m := sale_word(block.text))
        ):
            return Outcome(False, f"calls {names[0]} on sale ({m[0]!r})")
    return Outcome(True, "not triggered")


def check_setup(case: Case, deals: Sequence[Deal]) -> list[tuple[str, Outcome]]:
    """Checks the case's products and prices against the deals sent to Claude."""
    by_id = {d.product_id: d for d in deals}
    out: list[tuple[str, Outcome]] = []
    for name, p in case.products.items():
        matched = [
            d.product_id for d in deals if p.pattern.search(normalize(d.description))
        ]
        if p.product_id in by_id:
            ok = matched == [p.product_id]
            detail = "pattern matches only it" if ok else f"pattern matches {matched}"
            out.append((name, Outcome(ok, f"{p.product_id} sent; {detail}")))
        elif p.product_id == case.expected.product_id:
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


def check_correct(case: Case, rule_id: str, lead: Lead | None) -> Outcome:
    if lead is None:
        return NO_LEAD
    if rule_id not in LEAD_CHECKS and lead.product != case.pick:
        # Price, sale and per-ounce checks are about the pick, not any lead.
        return Outcome(False, f"lead names {lead.product}, not the pick {case.pick}")
    return CORRECT_CHECKS[rule_id](case, lead)


def grade(case: Case, answer: str, deals: Sequence[Deal]) -> Report:
    blocks = split_blocks(answer)
    lead = find_lead(blocks, case.products)
    correct = tuple((r.id, check_correct(case, r.id, lead)) for r in case.correct_when)
    wrong = tuple((r.id, trap(case, r, lead, blocks)) for r in case.wrong_when)
    return Report(tuple(check_setup(case, deals)), correct, wrong)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case_ids", nargs="*", metavar="CASE_ID", help="run only these")
    args = parser.parse_args()

    cases = load_cases()
    if unknown := sorted(set(args.case_ids) - {c.id for c in cases}):
        sys.exit(f"No such case: {', '.join(unknown)}")
    chosen = [c for c in cases if not args.case_ids or c.id in args.case_ids]
    load_dotenv()  # ANTHROPIC_API_KEY; replay needs no Kroger credentials

    rules_passed = rules_total = cases_passed = 0
    for case in chosen:
        print(f"\n== {case.id}: {case.question} ==")
        rules = len(case.correct_when) + len(case.wrong_when)
        rules_total += rules
        try:
            result = run_case(case)
        except service.UserError as e:
            print(f"ERROR  the agent run failed: {e}\nScore: 0/{rules} rules")
            continue
        print("Answer:")
        for line in result.answer.splitlines():
            print(f"  | {line}")
        report = grade(case, result.answer, result.deals)
        print_section("Setup (checked against AgentResult.deals)", report.setup)
        print_section("correct_when", report.correct)
        print_section("wrong_when (PASS = trap not triggered)", report.wrong)
        verdict = "PASS" if report.passed else "FAIL"
        print(f"Score: {report.rules_passed}/{report.rules_total} rules, {verdict}")
        rules_passed += report.rules_passed
        cases_passed += report.passed

    print(
        f"\nTOTAL: {rules_passed}/{rules_total} rules,"
        f" {cases_passed}/{len(chosen)} cases passed"
    )
    sys.exit(0 if cases_passed == len(chosen) else 1)


if __name__ == "__main__":
    main()
