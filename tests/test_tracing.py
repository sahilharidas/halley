"""Tracing: capture by running each method once with a symbolic t (D8), and what it rejects."""

from __future__ import annotations

import functools
from typing import Any, Protocol, TypedDict, cast

import numpy as np
import pytest

from halley import (
    BuildError,
    Column,
    Count,
    Factor,
    InputRule,
    Int,
    Invariant,
    Money,
    Product,
    ScenarioInput,
    Static,
    Table,
    build,
    sum_t,
    trace,
    var,
    where,
)
from halley.aggregation import NewGroup
from halley.ir import MpField, RunConst, VarRead, graph_hash, render, walk
from halley.products.annuity import CPILinkedAnnuity, LevelAnnuity
from halley.products.lifelib_basic_term import BasicTerm
from halley.products.term_assurance import TermAssurance
from models import SHARES, SIMPLE_SCHEMA, Attached, Fees, Growth, HalfFees, premium_share

TERM_ASSURANCE_HASH = "33e332cf057ec6340f79c6d88e0750a82d3b641608ce4a1c86d83e83d3bb5a14"
BASIC_TERM_HASH = "acc1e97143421b336d55ebb3c10b4a1fc17405a3e5a3992ff71f0929f383e1c0"


def test_reference_model_graph_hashes_are_pinned() -> None:
    """The graphs of the two reference models (D22, D23) do not change under engine work: a
    different hash here means every existing run of them gets a new run id (D21)."""
    assert graph_hash(trace(TermAssurance)) == TERM_ASSURANCE_HASH
    assert graph_hash(trace(BasicTerm)) == BASIC_TERM_HASH


def test_graph_captures_variables_offsets_and_boundaries() -> None:
    g = trace(Growth)
    assert list(g.variables) == ["x", "cf", "r", "ratio", "masked", "total", "r0", "cf_at_k"]
    x = g.variables["x"]
    assert x.has_time
    assert x.role == "in_force"
    assert isinstance(x.init, MpField)
    assert x.init.name == "pols_if_init"
    reads = [n for n in [x.expr, *x.expr.children()] if isinstance(n, VarRead)]
    assert reads
    assert reads[0].offset == -1
    r = g.variables["r"]
    assert render(r.terminal or r.expr) == "0"
    assert render(r.expr) == "((r(t+1) + cf(t+1)) * 0.5)"
    assert not g.variables["total"].has_time
    assert render(g.variables["cf_at_k"].expr) == "at(cf, mp.k)"
    assert g.horizon_field == "rem_m"
    assert g.variables["x"].loc.file.endswith("models.py")


def test_static_branches_disappear_from_the_graph() -> None:
    class Switched(Product):
        model_point = SIMPLE_SCHEMA
        has_loading: Static[bool] = False

        @var
        def premium(self, t: Int) -> Money:
            base = self.mp.pols_if_init * self.mp.premium
            if self.has_loading:
                return base * 1.1
            return base

    plain = trace(Switched)
    loaded = trace(Switched, {"has_loading": True})
    assert render(plain.variables["premium"].expr) == "(mp.pols_if_init * mp.premium)"
    assert render(loaded.variables["premium"].expr) == "((mp.pols_if_init * mp.premium) * 1.1)"
    assert graph_hash(plain) != graph_hash(loaded)
    assert plain.statics == {"has_loading": False}
    with pytest.raises(BuildError, match="no build-time parameter 'has_waiver'"):
        trace(Switched, {"has_waiver": True})


def test_a_build_time_parameter_holds_its_declared_type() -> None:
    """``Static[T]`` is checked against the value build() is given and the class's default: the
    string "False" is truthy and would build the other branch with the manifest recording a
    string, and a float or a bool where a month count is declared fails far from the
    parameter. A BuildError at the class names the parameter, its type and the value."""
    cases: tuple[tuple[type[Product], str, object, str], ...] = (
        (NewGroup, "discount_coverage_units", "False", "True or False"),
        (LevelAnnuity, "include_inv_exp", "False", "True or False"),
        (CPILinkedAnnuity, "cpi_lag_m", 3.0, "an integer"),
        (CPILinkedAnnuity, "cpi_lag_m", True, "an integer"),
        (CPILinkedAnnuity, "cpi_lag_m", np.int64(4), "an integer"),  # not a graph constant
    )
    for model, name, value, wanted in cases:
        kind = "bool" if wanted == "True or False" else "int"
        with pytest.raises(BuildError) as info:
            build(model, **cast(dict[str, Any], {name: value}))  # Any: build() also takes backend
        assert info.value.message == (
            f"build({model.__qualname__}, {name}=...): {name} is a build-time parameter declared "
            f"Static[{kind}], so its value is {wanted}, not {value!r} ({type(value).__name__})"
        )
        assert info.value.loc is not None
        assert info.value.loc.function == model.__qualname__
    assert build(CPILinkedAnnuity, cpi_lag_m=4).graph.statics["cpi_lag_m"] == 4

    class Defaulted(Product):
        model_point = SIMPLE_SCHEMA
        has_loading: Static[bool] = cast(Any, "no")

        @var
        def premium(self, t: Int) -> Money:
            return self.mp.premium * (1.1 if self.has_loading else 1.0)

    with pytest.raises(BuildError) as info:
        trace(Defaulted)
    assert info.value.message == (
        "test_a_build_time_parameter_holds_its_declared_type.<locals>.Defaulted.has_loading: "
        "has_loading is a build-time parameter declared Static[bool], so its value is True or "
        "False, not 'no' (str)"
    )
    assert trace(Defaulted, {"has_loading": True}).statics == {"has_loading": True}


class Loadings(TypedDict):
    """A TypedDict, which isinstance refuses."""

    premium: float


class Rated(Protocol):
    """A protocol that is not @runtime_checkable, which isinstance refuses."""

    rate: float


class RefusesChecks(type):
    """A metaclass that refuses every isinstance check against its classes."""

    def __instancecheck__(cls, instance: object) -> bool:
        raise TypeError(f"{cls.__name__} does not support isinstance()")


class Opaque(metaclass=RefusesChecks):
    """A class isinstance cannot check."""


class Plain:
    """A class isinstance checks."""


def test_a_build_time_parameter_isinstance_cannot_check_is_not_checked() -> None:
    """``Static[T]`` for a class ``T`` that isinstance raises for (``Any``, a TypedDict, a
    Protocol that is not @runtime_checkable, a class whose metaclass refuses) is not checked, as
    a ``T`` that is not a class is not, and ``Static[object]`` takes a bool too: such a parameter
    builds, as its default and as given to build(). A class isinstance can check still is."""

    class Configured(Product):
        model_point = SIMPLE_SCHEMA
        anything: Static[Any] = 1
        something: Static[object] = True
        loadings: Static[Loadings] = Loadings(premium=1.1)
        rated: Static[Rated] = cast(Any, None)
        opaque: Static[Opaque] = cast(Any, "opaque")

        @var
        def premium(self, t: Int) -> Money:
            return self.mp.pols_if_init * self.mp.premium * self.loadings["premium"]

    assert trace(Configured).statics == {
        "anything": 1,
        "something": True,
        "loadings": {"premium": 1.1},
        "rated": None,
        "opaque": "opaque",
    }
    given: dict[str, Any] = {  # Any: build() also takes backend
        "anything": "text",
        "something": None,
        "loadings": {"premium": 1.2},
        "rated": 0.05,
        "opaque": 3,
    }
    compiled = build(Configured, **given)
    assert compiled.graph.statics == given
    assert render(compiled.graph.variables["premium"].expr) == (
        "((mp.pols_if_init * mp.premium) * 1.2)"
    )

    class Kept(Product):
        model_point = SIMPLE_SCHEMA
        plain: Static[Plain] = Plain()

        @var
        def premium(self, t: Int) -> Money:
            return self.mp.pols_if_init * self.mp.premium

    assert isinstance(trace(Kept).statics["plain"], Plain)
    with pytest.raises(BuildError) as info:
        build(Kept, plain="plain")
    assert info.value.message == (
        f"build({Kept.__qualname__}, plain=...): plain is a build-time parameter declared "
        "Static[Plain], so its value is a Plain, not 'plain' (str)"
    )
    assert info.value.loc is not None
    assert info.value.loc.function == Kept.__qualname__
    assert info.value.loc.file.endswith("test_tracing.py")


def test_python_if_on_symbolic_value_names_where() -> None:
    class Bad(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            if t > 3:  # a data-dependent condition
                return self.mp.premium * 1.0
            return self.mp.premium * 0.0

    with pytest.raises(BuildError, match="where") as info:
        trace(Bad)
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("Bad.x")
    assert info.value.loc.file.endswith("test_tracing.py")


def test_min_and_max_on_symbolic_values_name_where() -> None:
    class Bad(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Int:
            return min(t, 5)  # pyright: ignore[reportReturnType, reportArgumentType]

    with pytest.raises(BuildError, match="where"):
        trace(Bad)


def test_time_offsets_must_be_constants() -> None:
    class Bad(Product):
        model_point = SIMPLE_SCHEMA

        @var(init=lambda mp: mp.pols_if_init)
        def x(self, t: Int) -> Count:
            return self.x(t - self.mp.k)

    with pytest.raises(BuildError, match="constant"):
        trace(Bad)

    class Absolute(Product):
        model_point = SIMPLE_SCHEMA

        @var(init=lambda mp: mp.pols_if_init)
        def x(self, t: Int) -> Count:
            return self.x(5)  # pyright: ignore[reportArgumentType]

    with pytest.raises(BuildError, match=r"at\(x, 5\)"):
        trace(Absolute)


def _offsets(model: type[Product], name: str) -> list[int]:
    return [n.offset for n in walk(trace(model).variables[name].expr) if isinstance(n, VarRead)]


def test_time_offsets_fold_add_and_sub_trees() -> None:
    """An add/sub tree over one ``t`` and integer constants is one constant offset."""
    lag_m = 3

    class Folded(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init

        @var
        def y(self, t: Int) -> Money:
            return (
                self.x((t - 3) - 12)
                + self.x(t - (lag_m + 12))
                + self.x(t + 1 - 1)
                + self.x(1 + t)
                + self.x((2 + t) - 1)
                + self.x(t - 3 + 1 - 1)
            )

    assert _offsets(Folded, "y") == [-15, -15, 0, 1, 1, -3]


@pytest.mark.parametrize(
    "case",
    ["t * 1", "t - (t - 1)", "t + 0.5", "t - mp.k", "-t + 2 * t"],
)
def test_time_offsets_that_are_not_one_t_plus_a_constant_are_rejected(case: str) -> None:
    class Bad(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init

        @var
        def y(self, t: Int) -> Money:
            if case == "t * 1":
                return self.x(t * 1)
            if case == "t - (t - 1)":
                return self.x(t - (t - 1))
            if case == "t + 0.5":
                return self.x(t + 0.5)  # type: ignore[operator]
            if case == "t - mp.k":
                return self.x(t - self.mp.k)
            return self.x(-t + 2 * t)

    with pytest.raises(BuildError, match="the time offset of x must be a constant") as info:
        trace(Bad)
    assert "lag()" in str(info.value)
    assert "at(x, k)" in str(info.value)
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("Bad.y")


def test_run_constants_are_read_as_self_run() -> None:
    class Dated(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def cal_year(self, t: Int) -> Int:
            return (self.run.m_val + t) // 12

        @var
        def months(self) -> Int:
            return self.run.horizon

    g = trace(Dated)
    assert render(g.variables["cal_year"].expr) == "((run.m_val + t) // 12)"
    assert isinstance(g.variables["months"].expr, RunConst)
    assert graph_hash(g) != graph_hash(trace(Growth))

    class Unknown(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self) -> Int:
            return self.run.valuation_year

    with pytest.raises(BuildError, match="the run has no constant 'valuation_year'") as info:
        trace(Unknown)
    assert "m_val, horizon" in str(info.value)
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("Unknown.x")


@pytest.mark.parametrize(
    "name",
    [
        "mp",
        "tables",
        "scen",
        "run",
        "model_point",
        "assumption_tables",
        "scenario_inputs",
        "input_rules",
        "outputs",
        "tolerance_scales",
        "invariants",
        "abstract",
    ],
)
def test_a_variable_may_not_take_an_accessor_or_class_attribute_name(name: str) -> None:
    """The tracer sets ``self.mp``, ``self.tables``, ``self.scen`` and ``self.run`` on the
    instance, where they would silently shadow a ``@var`` of the same name (``VarDef`` is a
    non-data descriptor), and ``Product`` reads ``outputs`` and its other class attributes by
    name; a variable so named is a build error at its definition. ``abstract`` too: the flag is
    tested with ``is True``, so a ``@var`` of that name is not mistaken for an abstract class."""

    @var
    def shadow(self: Product, t: Int) -> Int:
        return t + 1

    bad = cast(type[Product], type("Bad", (Product,), {"model_point": SIMPLE_SCHEMA, name: shadow}))
    with pytest.raises(BuildError, match=f"{name} is .*; rename the variable") as info:
        trace(bad)
    assert f"self.{name}" in str(info.value)
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("shadow")
    assert info.value.loc.file.endswith("test_tracing.py")


def test_abstract_classes_are_refused_and_the_flag_is_not_inherited() -> None:
    class Base(Product):
        abstract = True
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init

    class Concrete(Base):
        pass

    class AbstractAgain(Concrete):
        abstract = True

    with pytest.raises(BuildError, match="Base is abstract") as info:
        build(Base)
    assert info.value.loc is not None  # the error points at the class itself
    assert info.value.loc.file.endswith("test_tracing.py")
    assert info.value.loc.function.endswith("Base")
    assert render(build(Concrete).graph.variables["x"].expr) == "(mp.premium * mp.pols_if_init)"
    with pytest.raises(BuildError, match="AbstractAgain is abstract"):
        trace(AbstractAgain)


def test_invariants_and_input_rules_are_tuples_of_their_class() -> None:
    """A one-element tuple written without its comma arrives as the element itself; the build
    says so at the class rather than failing with a TypeError at the first iteration."""

    class NoComma(Product):
        model_point = SIMPLE_SCHEMA
        invariants = Invariant("x is x", lambda a: a.var("x"))  # type: ignore[assignment]

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init

    with pytest.raises(
        BuildError,
        match=r"NoComma\.invariants must be a tuple of Invariant \(a one-element tuple needs a "
        r"trailing comma\)",
    ) as info:
        trace(NoComma)
    assert info.value.loc is not None
    assert info.value.loc.file.endswith("test_tracing.py")
    assert info.value.loc.function.endswith("NoComma")

    class NoCommaRule(Product):
        model_point = SIMPLE_SCHEMA
        input_rules = InputRule("a horizon", lambda v: v.horizon > 0)  # type: ignore[assignment]

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init

    with pytest.raises(BuildError, match=r"NoCommaRule\.input_rules must be a tuple of InputRule"):
        trace(NoCommaRule)

    class WrongClass(Product):
        model_point = SIMPLE_SCHEMA
        invariants = (InputRule("a horizon", lambda v: v.horizon > 0),)  # type: ignore[assignment]

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init

    with pytest.raises(BuildError, match=r"WrongClass\.invariants must be a tuple of Invariant"):
        trace(WrongClass)


def test_tables_and_scenario_inputs_are_tuples_of_their_class() -> None:
    """The same slip in the inputs a model declares: one table or scenario input without its
    comma is refused at the class, not as a TypeError with no place."""

    class OneTable(Product):
        model_point = SIMPLE_SCHEMA
        assumption_tables = Table("t", keys=(), columns=(Column("c", "Factor"),))  # type: ignore[assignment]

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init

    with pytest.raises(
        BuildError, match=r"OneTable\.assumption_tables must be a tuple of Table"
    ) as info:
        trace(OneTable)
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("OneTable")

    class OneScenario(Product):
        model_point = SIMPLE_SCHEMA
        scenario_inputs = ScenarioInput("shock", "Factor")  # type: ignore[assignment]

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init

    with pytest.raises(
        BuildError, match=r"OneScenario\.scenario_inputs must be a tuple of ScenarioInput"
    ) as info:
        trace(OneScenario)
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("OneScenario")


def test_table_columns_that_share_a_generated_name_are_refused() -> None:
    """In the generated code a column is ``<table>__<column>``, so ``new__factor`` of table
    ``rates`` and ``factor`` of table ``rates__new`` would be read for each other."""

    class Clash(Product):
        model_point = SIMPLE_SCHEMA
        assumption_tables = (
            Table("rates", keys=(), columns=(Column("new__factor", "Factor"),)),
            Table("rates__new", keys=(), columns=(Column("factor", "Factor"),)),
        )

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init * self.tables.rates.new__factor

    with pytest.raises(
        BuildError,
        match=r"declares column new__factor of table rates and column factor of table rates__new, "
        r"which would both be rates__new__factor in the generated code; rename one of them",
    ) as info:
        trace(Clash)
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("Clash")

    class Apart(Clash):
        assumption_tables = (
            Table("rates", keys=(), columns=(Column("new__factor", "Factor"),)),
            Table("rates__new", keys=(), columns=(Column("new__factor", "Factor"),)),
        )

    trace(Apart)


def test_a_variable_has_the_name_of_its_class_attribute() -> None:
    """A formula reads a variable by a class attribute, so the attribute is the variable's name
    however the variable got there: with ``setattr``, which tells it nothing of its name; under
    two names in one class body; or in two classes under different names."""
    g = trace(Attached)
    assert list(g.variables) == ["total", *SHARES]
    assert [v.name for v in g.variables.values()] == list(g.variables)
    assert render(g.variables["total"].expr) == "((admin(t) + claims(t)) + sales(t))"
    for name, share in SHARES.items():
        assert render(g.variables[name].expr).endswith(f" * {share})")

    shared = premium_share(0.5)

    class First(Product):
        model_point = SIMPLE_SCHEMA
        early = shared
        late = early

        @var
        def x(self, t: Int) -> Money:
            return self.early(t) + self.late(t)

    class Second(Product):
        model_point = SIMPLE_SCHEMA
        other = shared

        @var
        def x(self, t: Int) -> Money:
            return self.other(t) * 2.0

    for _ in range(2):  # building one class leaves the other's names alone
        first, second = trace(First), trace(Second)
        assert list(first.variables) == ["early", "late", "x"]
        assert render(first.variables["x"].expr) == "(early(t) + late(t))"
        assert list(second.variables) == ["other", "x"]
        assert render(second.variables["x"].expr) == "(other(t) * 2.0)"

    class Dearer(Attached):
        pass

    Dearer.claims = premium_share(0.03)
    assert render(trace(Dearer).variables["claims"].expr).endswith(" * 0.03)")
    assert render(trace(Attached).variables["claims"].expr).endswith(" * 0.02)")

    class Spaced(Product):
        model_point = SIMPLE_SCHEMA

    setattr(Spaced, "two words", premium_share(0.1))
    with pytest.raises(
        BuildError, match=r"binds a @var to 'two words', which is not a name a variable can have"
    ) as info:
        trace(Spaced)
    assert info.value.loc is not None
    assert info.value.loc.function == "premium_share.<locals>.made"


class HalfOfParent(Fees):
    @var
    def fee(self, t: Int) -> Money:
        return super().fee(t) * 0.5


class ChangeFromParent(Fees):
    @var
    def fee(self, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init * 0.5

    @var
    def change(self, t: Int) -> Money:
        return self.fee(t) - super().fee(t)


class AfterParent(Fees):
    @var(init=100.0)
    def fund(self, t: Int) -> Money:
        return super().fund(t - 1) + self.fee(t) * 2.0


class TotalOfParent(Fees):
    @var
    def fee(self, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init * 0.5

    @var
    def total(self) -> Money:
        return sum_t(super().fee)


class TwiceParent(Fees):
    """Reads ``fee`` with ``super()`` and does not override it: the model's own ``fee``."""

    @var
    def twice(self, t: Int) -> Money:
        return super().fee(t) * 2.0


class TwiceHalf(TwiceParent):
    """Overrides it below the class that reads it."""

    @var
    def fee(self, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init * 0.5


@pytest.mark.parametrize(
    ("model", "read", "reader"),
    [
        (HalfOfParent, "fee", "HalfOfParent.fee"),
        (ChangeFromParent, "fee", "ChangeFromParent.change"),
        (AfterParent, "fund", "AfterParent.fund"),
        (TotalOfParent, "fee", "TotalOfParent.total"),
        (TwiceHalf, "fee", "TwiceParent.twice"),
    ],
)
def test_super_does_not_read_the_formula_a_model_overrides(
    model: type[Product], read: str, reader: str
) -> None:
    """A formula reads a variable by its name, so ``super().fee(t)`` in a model that overrides
    ``fee`` was the model's own ``fee``, without a word: ``self.fee(t) - super().fee(t)`` was 0. It
    is refused where it is read."""
    with pytest.raises(BuildError) as info:
        trace(model)
    assert info.value.message == (
        f"super().{read} is the {read} of Fees, and a formula of {model.__name__} can read only "
        f"its own {read}; keep the formula of Fees in a variable of another name ({read}_base = "
        f"Fees.{read} in the class body) and read that"
    )
    assert info.value.loc is not None
    assert info.value.loc.function == reader


def test_a_parents_formula_can_be_read() -> None:
    """With ``super()`` where the model does not override the variable, and otherwise under
    another name, which leaves the parent's own variables as they were."""
    assert render(trace(TwiceParent).variables["twice"].expr) == "(fee(t) * 2.0)"
    before = graph_hash(trace(Fees))
    g = trace(HalfFees)
    assert list(g.variables) == ["fee", "fund", "fee_base", "fund_base", "change"]
    assert render(g.variables["fee"].expr) == "(fee_base(t) * 0.5)"
    assert render(g.variables["fund_base"].expr) == "(fund(t-1) + fee(t))"
    assert render(g.variables["change"].expr) == "(fee(t) - fee_base(t))"
    assert graph_hash(trace(Fees)) == before

    class Halving(Growth):
        @var(init=lambda mp: mp.pols_if_init, role="in_force")
        def x(self, t: Int) -> Count:
            return super().x(t - 1) * 0.5

    # a copy of x would carry its role, which one variable may have, so none is suggested
    with pytest.raises(
        BuildError, match=r"keep the formula of Growth in a variable of another name and read that"
    ):
        trace(Halving)


class PlainFee(Fees):
    """An override that leaves out ``@var``."""

    def fee(self, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init * 0.5


class PlainHalf(Fees):
    """One that reads the parent's: the decorator is what it lacks first."""

    def fee(self, t: Int) -> Money:
        return super().fee(t) * 0.5


class BelowPlainFee(PlainFee):
    """Has it from its parent, and another variable of its own."""

    @var(init=0.0)
    def fund(self, t: Int) -> Money:
        return self.fund(t - 1) + self.fee(t)


class StaticFee(Fees):
    @staticmethod
    def fee(t: Int) -> Any:  # type: ignore[override]
        return 0.5


class NoFee(Fees):
    fee = None  # type: ignore[assignment]


class DoubleFee(Fees):
    @var
    def fee(self, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init * 2.0


class FeeHelper:
    """No relation of ``Fees``, with a method that has a variable's name."""

    def fee(self, t: Int) -> Any:
        return 0.5


class HelperThenFees(FeeHelper, Fees):  # type: ignore[misc]
    pass


class PlainThenDouble(PlainFee, DoubleFee):
    pass


class DoubleThenPlain(DoubleFee, PlainFee):
    """With the decorator on ``PlainFee.fee`` this would be the D9 conflict; without it the
    override was dropped."""


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize(
    ("model", "hides", "function"),
    [
        (PlainFee, "PlainFee", "PlainFee.fee"),
        (PlainHalf, "PlainHalf", "PlainHalf.fee"),
        (BelowPlainFee, "PlainFee", "PlainFee.fee"),
        (StaticFee, "StaticFee", "StaticFee.fee"),
        (NoFee, "NoFee", "NoFee"),  # no function, so the class
        (HelperThenFees, "FeeHelper", "FeeHelper.fee"),
        (PlainThenDouble, "PlainFee", "PlainFee.fee"),
        (DoubleThenPlain, "PlainFee", "PlainFee.fee"),
    ],
)
def test_an_override_that_is_not_a_var_is_refused(
    model: type[Product], hides: str, function: str, backend: str
) -> None:
    """The output ``fee`` was the parent's while every formula that read ``fee`` had the
    subclass's, without a word. The error is at what hides the variable."""
    with pytest.raises(BuildError) as info:
        build(model, backend=backend)
    assert info.value.message == (
        f"{hides}.fee hides the variable fee of Fees but is not a @var itself; make it a @var, "
        "or give it another name"
    )
    assert info.value.loc is not None
    assert info.value.loc.file.endswith("test_tracing.py")
    assert info.value.loc.function == function


def test_a_property_or_a_wrapped_function_is_refused_where_it_is_written() -> None:
    def fee(*_: Any) -> Any:
        return 0.5

    wrapped: list[Any] = [property(fee), classmethod(fee), functools.cache(fee)]
    for hiding in wrapped:
        model = cast(type[Product], type("Hiding", (Fees,), {"fee": hiding}))
        with pytest.raises(BuildError, match=r"Hiding\.fee hides the variable fee") as info:
            trace(model)
        assert info.value.loc is not None
        assert info.value.loc.function.endswith("<locals>.fee")


def test_a_method_that_hides_no_variable_is_a_helper() -> None:
    """A plain method over a plain method, a ``@var`` over one, a ``@var`` that settles what a
    plain override in between left open, and a helper that comes after the variable."""

    class Shares(Product):
        model_point = SIMPLE_SCHEMA

        def share(self, t: Int) -> Any:
            return 0.5

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init * self.share(t)

    class Quarter(Shares):
        def share(self, t: Int) -> Any:
            return 0.25

    class Variable(Quarter):
        @var
        def share(self, t: Int) -> Factor:
            return 1.0 / (t + 1)  # type: ignore[operator]

    class Settled(DoubleFee, PlainFee):
        @var
        def fee(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init * 4.0

    class FeesThenHelper(DoubleFee, FeeHelper):  # type: ignore[misc]
        pass

    base = "(mp.premium * mp.pols_if_init)"
    assert list(trace(Shares).variables) == ["x"]
    assert render(trace(Quarter).variables["x"].expr) == f"({base} * 0.25)"
    assert render(trace(Variable).variables["x"].expr) == f"({base} * share(t))"
    assert render(trace(Settled).variables["fee"].expr) == f"({base} * 4.0)"
    assert render(trace(FeesThenHelper).variables["fee"].expr) == f"({base} * 2.0)"


def test_a_build_time_parameter_may_not_have_a_variables_name() -> None:
    """The parameter hides the variable from every formula, as a plain attribute does: with a
    value given to ``build()`` the output was still the parent's variable."""

    class Given(Fees):
        fee: Static[float]  # type: ignore[assignment]

    class Default(Fees):
        fee: Static[float] = 0.5  # type: ignore[assignment]

    class Later(Product):
        model_point = SIMPLE_SCHEMA
        load: Static[float] = 0.5

    class Below(Later):
        @var
        def load(self, t: Int) -> Factor:  # type: ignore[override]
            return self.mp.k * 0.25

    for model, statics, parameter, variable in (
        (Given, {"fee": 0.5}, "Given.fee", "Fees"),
        (Given, {}, "Given.fee", "Fees"),
        (Default, {}, "Default.fee", "Fees"),
        (Below, {}, "Later.load", "Below"),
    ):
        with pytest.raises(BuildError) as info:
            trace(model, cast(dict[str, object], statics))
        at, _, name = info.value.message.partition(" is a build-time parameter, but ")
        assert at.endswith(parameter)
        assert name.startswith(f"{parameter.split('.')[1]} is a @var of ")
        assert name.endswith(f"{variable}; rename the parameter")
        assert info.value.loc is not None
        assert info.value.loc.function.endswith(parameter.split(".")[0])


def test_two_tables_or_scenario_inputs_of_one_name_are_refused() -> None:
    """The last of them would be used, and the bounds and rules of the other not checked."""
    share = Table("share", keys=(), columns=(Column("v", "Factor", ge=0, le=1),))
    unbounded = Table("share", keys=(), columns=(Column("v", "Factor"),))
    shock = ScenarioInput("shock", "Factor", le=1.0)

    class Shared(Product):
        model_point = SIMPLE_SCHEMA
        assumption_tables = (share, share)  # one declaration, listed twice
        scenario_inputs = (shock, shock)

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * self.mp.pols_if_init * self.tables.share.v

    trace(Shared)

    class TwoTables(Shared):
        assumption_tables = (share, unbounded)

    class TwoInputs(Shared):
        scenario_inputs = (shock, ScenarioInput("shock", "Factor"))

    class TwoCurves(NewGroup):
        scenario_inputs = (*NewGroup.scenario_inputs, ScenarioInput("p_l", "Factor"))

    for model, two in (
        (TwoTables, "tables named share"),
        (TwoInputs, "scenario inputs named shock"),
        (TwoCurves, "scenario inputs named p_l"),
    ):
        with pytest.raises(BuildError) as info:
            trace(model)
        assert info.value.message == (
            f"{model.__qualname__} declares two {two}; rename one of them, or leave out the one "
            "the other replaces"
        )
        assert info.value.loc is not None
        assert info.value.loc.function == model.__qualname__


def test_unknown_and_unreadable_fields() -> None:
    class Unknown(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            return self.mp.sum_assured * 1.0

    with pytest.raises(BuildError, match="no field 'sum_assured'"):
        trace(Unknown)

    class NoTables(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            return self.tables.rates["i"] * 1.0

    with pytest.raises(BuildError, match="declares no assumption table"):
        trace(NoTables)


def test_missing_unit_annotation_is_an_error() -> None:
    class NoUnit(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int):  # type: ignore[no-untyped-def]
            return self.mp.premium

    with pytest.raises(BuildError, match="declares no unit"):
        trace(NoUnit)


def test_variant_conflicts_follow_d9() -> None:
    class Base(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * 1.0

    class A(Base):
        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * 2.0

    class B(Base):
        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * 3.0

    class Conflict(A, B):
        pass

    class Resolved(A, B):
        @var
        def x(self, t: Int) -> Money:
            return self.mp.premium * 4.0

    with pytest.raises(BuildError, match="two definitions of x"):
        trace(Conflict)
    assert render(trace(Resolved).variables["x"].expr) == "(mp.premium * 4.0)"
    assert render(trace(A).variables["x"].expr) == "(mp.premium * 2.0)"


def test_user_exceptions_point_at_the_model_line() -> None:
    class Broken(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            helper: dict[str, Any] = {}
            return helper["missing"] * self.mp.premium

    with pytest.raises(BuildError, match="KeyError") as info:
        trace(Broken)
    assert info.value.loc is not None
    assert info.value.loc.file.endswith("test_tracing.py")


def test_where_with_python_bool_condition_is_a_constant() -> None:
    class Const(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Money:
            return where(True, self.mp.premium * self.mp.pols_if_init, 0)

    compiled = build(Const)
    assert "np.where(True" in compiled.source
