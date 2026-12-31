# pyright: basic
"""Small models and inputs the engine tests share."""

from __future__ import annotations

import datetime as dt
import functools
from collections.abc import Callable
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pyarrow as pa

from halley import (
    Aggregation,
    Annual,
    Basis,
    Column,
    CompiledModel,
    Count,
    CoverageUnits,
    Factor,
    Field,
    GroupSum,
    InputRule,
    Int,
    Key,
    Money,
    MoneyPerPolicy,
    Monthly,
    Prob,
    Product,
    Rate,
    RunResult,
    RunSettings,
    ScenarioInput,
    ScenarioRule,
    Schema,
    Table,
    TableRule,
    ann_fwd,
    ann_spot,
    as_cu,
    at,
    build,
    fwd_rate,
    pv_month,
    run,
    sum_t,
    to_monthly,
    to_monthly_prob,
    var,
    where,
)
from halley.authoring import exp, int_field, log, maximum, minimum, sqrt
from halley.authoring.contracts import PROFIT_BUCKETS, group_schema

VAL = dt.date(2027, 1, 1)

SIMPLE_SCHEMA = Schema(
    fields=(
        Field("policy_id", "string", unique=True),
        int_field("k", ge=0, le=1000),
        Field("premium", "number", "MoneyPerPolicy", gt=0),
        Field("pols_if_init", "number", "Count", gt=0),
        int_field("rem_m", ge=1, le=1000),
    ),
    horizon="rem_m",
)


def simple_model_points(n: int = 3, rem_m: int = 12) -> Any:
    ids = [f"S{i:02d}" for i in range(n)]
    return pa.table(
        {
            "policy_id": pa.array(ids, pa.string()),
            "k": pa.array([2 + i for i in range(n)], pa.int32()),
            "premium": pa.array([10.0 * (i + 1) for i in range(n)], pa.float64()),
            "pols_if_init": pa.array([1.0 + i for i in range(n)], pa.float64()),
            "rem_m": pa.array([rem_m] * n, pa.int32()),
        }
    )


class Growth(Product):
    """A forward recursion, a backward recursion, a masked division, a sum and fixed reads."""

    model_point = SIMPLE_SCHEMA

    @var(init=lambda mp: mp.pols_if_init, role="in_force")
    def x(self, t: Int) -> Count:
        return self.x(t - 1) * 0.99

    @var
    def cf(self, t: Int) -> Money:
        return self.x(t - 1) * self.mp.premium

    @var(terminal=0)
    def r(self, t: Int) -> Money:
        return (self.r(t + 1) + self.cf(t + 1)) * 0.5

    @var
    def ratio(self, t: Int) -> MoneyPerPolicy:
        return where(self.x(t) > 0, self.r(t) / self.x(t), 0)

    @var
    def masked(self, t: Int) -> Factor:
        return where(t > 2, 1.0 / (t - 2), 0.0)

    @var
    def total(self) -> Money:
        return sum_t(self.cf)

    @var
    def r0(self) -> Money:
        return at(self.r, 0)

    @var
    def cf_at_k(self) -> Money:
        return at(self.cf, self.mp.k)


class Inverted(Growth):
    """``~`` of comparisons between plain numbers: of ``t`` and of a run constant inside a
    forward recursion and of a run constant in a variable without a time dimension, where the
    NumPy backend's generated code holds Python bools (``~True`` is -2, which is true), and of
    ``t`` in whole mode, where it holds an array. ``stepped`` and ``whole`` are 1.0 up to month
    9 and 0.0 after it; ``short`` is 0.0 over a horizon of more than 5 months."""

    @var(init=0.0)
    def stepped(self, t: Int) -> Factor:
        return self.stepped(t - 1) * 0 + where(~(t > 9) & ~(self.run.horizon < t), 1.0, 0.0)

    @var
    def whole(self, t: Int) -> Factor:
        return where(~(t > 9), 1.0, 0.0)  # type: ignore[return-value] - literals take the unit

    @var
    def short(self) -> Factor:
        return where(~(self.run.horizon > 5), 1.0, 0.0)  # type: ignore[return-value]


class IntPowers(Product):
    """An integer literal raised to an Int power, which the checker makes a Factor: over the
    month column (whole mode), inside a forward recursion (where ``t`` is a Python int), to a
    negative exponent, from a negative base, from a base built of integer literals alone in both
    modes, and in a variable without a time dimension. Over 70 months ``2 ** t`` and ``3 ** t``
    pass 2**63, where NumPy's int64 power wraps without a word. The same base to a literal power
    is a plain number to the checker."""

    model_point = SIMPLE_SCHEMA

    @var
    def whole(self, t: Int) -> Factor:
        return 2**t  # type: ignore[operator] - an int literal to an Int power

    @var(init=1.0)
    def stepped(self, t: Int) -> Factor:
        return self.stepped(t - 1) * 0 + 2**t  # type: ignore[operator]

    @var
    def halves(self, t: Int) -> Factor:
        return 2 ** (-t)  # type: ignore[operator]

    @var
    def signs(self, t: Int) -> Factor:
        return (-2) ** t  # type: ignore[operator]

    @var
    def chosen(self, t: Int) -> Factor:
        return where(t > 3, 3, 2) ** t  # type: ignore[operator]

    @var(init=1.0)
    def chosen_stepped(self, t: Int) -> Factor:
        return self.chosen_stepped(t - 1) * 0 + where(t > 3, 3, 2) ** t  # type: ignore[operator]

    @var
    def fixed(self, t: Int) -> Factor:
        return where(t > 3, 3, 2) ** 70  # type: ignore[return-value]

    @var(init=1.0)
    def fixed_stepped(self, t: Int) -> Factor:
        return self.fixed_stepped(t - 1) * 0 + where(t > 3, 3, 2) ** 70

    @var
    def fixed_inverse(self, t: Int) -> Factor:
        return where(t > 3, 3, 2) ** -2  # type: ignore[return-value]

    @var
    def scalar(self) -> Factor:
        return 2**self.run.horizon  # type: ignore[operator]


def int_powers_expected(name: str, t: int) -> float:
    """What :class:`IntPowers` stores for ``name`` at month ``t``: the float power."""
    if name in ("whole", "stepped"):
        return 2.0**t
    if name == "halves":
        return 2.0**-t
    if name == "signs":
        return (-2.0) ** t
    exponent = {"fixed": 70, "fixed_stepped": 70, "fixed_inverse": -2}.get(name, t)
    return (3.0 if t > 3 else 2.0) ** exponent


class Indexed(Product):
    """Scenario inputs: a discount curve read at t and t-1, a CPI path read three months back
    and at month 0, so the loader must find history rows."""

    model_point = SIMPLE_SCHEMA
    scenario_inputs = (ScenarioInput("df", "Factor"), ScenarioInput("cpi", "Factor"))

    @var(domain="state")
    def df(self, t: Int) -> Factor:
        return self.scen.df(t)

    @var
    def v(self, t: Int) -> Factor:
        return self.df(t) / self.df(t - 1)

    @var
    def esc(self, t: Int) -> Factor:
        return self.scen.cpi(t - 3) / self.scen.cpi.at(0)

    @var(init=lambda mp: mp.premium, timing="start")
    def ann_pp(self, t: Int) -> MoneyPerPolicy:
        return self.ann_pp(t - 1) * self.esc(t)

    @var
    def pay(self, t: Int) -> Money:
        return self.mp.pols_if_init * self.ann_pp(t)


class Expensed(Product):
    """A backward component of two members, the annuity's ``{bel, inv_exp}``: the reserve reads
    next month's investment expense, which is charged on the closing reserve of its own month.
    ``inv_exp`` carries no terminal; its formula reaches ``H``, where the backend evaluates it
    before the loop steps both members back together. The reserve's terminal is a year's premium
    per life, not zero, so that ``inv_exp(H)`` is non-zero and ``bel(H - 1)`` depends on the
    pre-loop having run."""

    model_point = SIMPLE_SCHEMA

    @var(init=lambda mp: mp.pols_if_init)
    def x(self, t: Int) -> Count:
        return self.x(t - 1) * 0.99

    @var(timing="start")
    def cf(self, t: Int) -> Money:
        return self.x(t - 1) * self.mp.premium

    @var
    def v_m(self) -> Factor:
        return 1.04 ** (-1 / 12)

    @var
    def v(self, t: Int) -> Factor:
        return self.v_m()

    @var
    def ie_m(self) -> Rate[Monthly]:
        return to_monthly(0.012)

    @var(terminal=lambda mp: mp.pols_if_init * mp.premium)
    def bel(self, t: Int) -> Money:
        return (pv_month(self.cf, t + 1, self.v) + pv_month(self.inv_exp, t + 1, self.v)) + (
            self.v(t + 1) * self.bel(t + 1)
        )

    @var(timing="end")
    def inv_exp(self, t: Int) -> Money:
        return self.ie_m() * self.bel(t)


MARGIN = Table("margin", keys=(), columns=(Column("share", "Factor", ge=0, le=1),))


class Margin(Product):
    """Boundary values computed from other variables (the M7 shape): ``csm`` starts at
    ``csm_0``, a scalar formed from the premium, a fixed month of the backward ``fcf`` and a
    table value; ``lc`` starts at ``at(fcf, 0)``, a backward variable outside its component."""

    model_point = SIMPLE_SCHEMA
    assumption_tables = (MARGIN,)

    @var(init=lambda mp: mp.pols_if_init)
    def x(self, t: Int) -> Count:
        return self.x(t - 1) * 0.99

    @var
    def cf(self, t: Int) -> Money:
        return self.x(t - 1) * self.mp.premium

    @var(terminal=0)
    def fcf(self, t: Int) -> Money:
        return (self.fcf(t + 1) + self.cf(t + 1)) * 0.9

    @var
    def premium_total(self) -> Money:
        return self.mp.pols_if_init * self.mp.premium

    @var
    def csm_0(self) -> Money:
        return (self.premium_total() - at(self.fcf, 0)) * self.tables.margin.share

    @var(init=lambda g: g.csm_0())
    def csm(self, t: Int) -> Money:
        return self.csm(t - 1) * 0.95

    @var(init=lambda g: at(g.fcf, 0))
    def lc(self, t: Int) -> Money:
        return self.lc(t - 1) * 0.9


def margin_table(share: float = 0.5) -> Any:
    return pa.table({"share": pa.array([share], pa.float64())})


def scenario_file(
    name: str,
    u_lo: int,
    u_hi: int,
    n_scen: int,
    fn: Callable[[int, int], float],
    month_column: str = "t",
) -> Any:
    """A long-format scenario file: ``scenario``, the month column (``t`` or ``u``) and the
    value column ``name``, covering months ``u_lo..u_hi`` for every scenario."""
    rows_s: list[int] = []
    rows_u: list[int] = []
    rows_x: list[float] = []
    for s in range(n_scen):
        for u in range(u_lo, u_hi + 1):
            rows_s.append(s)
            rows_u.append(u)
            rows_x.append(float(fn(s, u)))
    return pa.table(
        {
            "scenario": pa.array(rows_s, pa.int32()),
            month_column: pa.array(rows_u, pa.int32()),
            name: pa.array(rows_x, pa.float64()),
        }
    )


def run_growth(tmp_path: Path, **settings: Any) -> RunResult:
    compiled = build(Growth)
    return run(
        compiled,
        model_points=simple_model_points(),
        settings=RunSettings(valuation_date=VAL, **settings),
        run_dir=tmp_path / "growth",
    )


def closed_form_growth(x0: float, premium: float, horizon: int) -> dict[str, np.ndarray]:
    """What ``Growth`` computes, written independently with plain floats."""
    x = np.array([x0 * 0.99**t for t in range(horizon + 1)])
    cf = np.zeros(horizon + 1)
    for t in range(1, horizon + 1):
        cf[t] = x[t - 1] * premium
    r = np.zeros(horizon + 1)
    for t in range(horizon - 1, -1, -1):
        r[t] = (r[t + 1] + cf[t + 1]) * 0.5
    return {"x": x, "cf": cf, "r": r}


def closed_form_expensed(x0: float, premium: float, horizon: int) -> dict[str, np.ndarray]:
    """What ``Expensed`` computes, written independently with plain floats: the reserve ends at
    a year's premium per life, the investment expense at ``H`` is its formula on that terminal,
    then both recursions step back, the reserve first because the expense of a month is charged
    on that month's reserve."""
    v = 1.04 ** (-1 / 12)
    ie = ((1 + 0.012) ** (1 / 12)) - 1
    x = np.array([x0 * 0.99**t for t in range(horizon + 1)])
    cf = np.zeros(horizon + 1)
    for t in range(1, horizon + 1):
        cf[t] = x[t - 1] * premium
    bel = np.zeros(horizon + 1)
    inv_exp = np.zeros(horizon + 1)
    bel[horizon] = x0 * premium
    inv_exp[horizon] = ie * bel[horizon]
    for t in range(horizon - 1, -1, -1):
        bel[t] = (cf[t + 1] + inv_exp[t + 1] * v) + v * bel[t + 1]
        if t >= 1:
            inv_exp[t] = ie * bel[t]
    return {"x": x, "cf": cf, "bel": bel, "inv_exp": inv_exp}


# ------------------------------------------------------------------- input contracts (A3)

MORT_RULED = Table(
    "mort",
    keys=(Key("sex", enum=("M", "F")), Key("age", lo=20, hi=25)),
    columns=(Column("q", "Prob[Annual]"),),
    doc="A mortality table that must close at its last age",
    metadata=("base_year",),
    rules=(
        TableRule("q(., 25) = 1", lambda v: v.at("q", age=25) == 1.0, "the table closes at 25"),
    ),
)
PARAMS = Table(
    "params",
    keys=(),
    columns=(Column("alpha", "Factor", ge=0.5, le=1), Column("z_alpha", "Factor")),
    rules=(
        TableRule(
            "z_alpha = inv_cdf(alpha)",
            lambda v: abs(float(v.z_alpha) - NormalDist().inv_cdf(float(v.alpha))) <= 1e-12,
        ),
    ),
)
DF_INPUT = ScenarioInput(
    "df",
    "Factor",
    gt=0,
    le=2,
    column="rf_df",
    covers=(0, "H"),
    rules=(
        ScenarioRule("df(s, 0) = 1", lambda v: v.at(0) == 1.0, "a discount factor starts at 1"),
    ),
)
CPI_INPUT = ScenarioInput(
    "cpi",
    "Index",
    gt=0,
    covers=(-14, "H"),
    rules=(
        ScenarioRule(
            "history identical across scenarios",
            lambda v: np.where(v.months[:, None] <= 0, v.values == v.values[:, :1], True),
        ),
    ),
)


class Ruled(Product):
    """Tables with required metadata and rules (one keyed, one keyless), scenario inputs with a
    renamed value column, bounds, coverage beyond the months read and rules, and input rules
    across all of them."""

    model_point = SIMPLE_SCHEMA
    assumption_tables = (MORT_RULED, PARAMS)
    scenario_inputs = (DF_INPUT, CPI_INPUT)
    input_rules = (
        InputRule(
            "base_year is the valuation year",
            lambda v: int(v.tables["mort"].metadata["base_year"]) == v.valuation_date.year,
        ),
        InputRule(
            "q * alpha <= 1 on the grid",
            lambda v: v.tables["mort"].q * v.tables["params"].alpha <= 1,
        ),
        InputRule(
            "the cpi file reaches the horizon",
            lambda v: v.scenarios["cpi"].u_max >= v.horizon,
        ),
        InputRule(
            "every k is at most the horizon",
            lambda v: v.model_points.k <= v.horizon,
            "a fixed month read at k",
        ),
        InputRule(
            "the valuation month is the run constant",
            lambda v: v.valuation_month == 12 * v.valuation_date.year + v.valuation_date.month - 1,
        ),
    )

    @var
    def q(self, t: Int) -> Prob[Annual]:
        return self.tables.mort["M", where(t < 5, 20 + t, 25)]

    @var
    def alpha(self) -> Factor:
        return self.tables.params.alpha

    @var(domain="state")
    def df(self, t: Int) -> Factor:
        return self.scen.df(t)

    @var
    def esc(self, t: Int) -> Factor:
        return self.scen.cpi(t - 3) / self.scen.cpi(t - 15)

    @var
    def x(self, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init * self.df(t) * self.esc(t) * self.alpha()


def ruled_tables(
    base_year: str | None = "2027", q_last: float = 1.0, z_alpha: float | None = None
) -> dict[str, Any]:
    """The tables ``Ruled`` reads, with ``halley.*`` metadata on the mortality table and a bare
    ``version`` on the parameter table."""
    rows = [
        {"sex": s, "age": a, "q": q_last if a == 25 else 0.01 * (a - 19)}
        for s in ("M", "F")
        for a in range(20, 26)
    ]
    meta = {b"halley.version": b"ruled-0.1"}
    if base_year is not None:
        meta[b"halley.base_year"] = base_year.encode()
    mort = pa.Table.from_pylist(rows).replace_schema_metadata(meta)
    z = NormalDist().inv_cdf(0.75) if z_alpha is None else z_alpha
    params = pa.table(
        {"alpha": pa.array([0.75], pa.float64()), "z_alpha": pa.array([z], pa.float64())}
    ).replace_schema_metadata({b"version": b"params-7"})
    return {"mort": mort, "params": params}


def ruled_scenarios(
    horizon: int = 12,
    n_scen: int = 2,
    df0: float = 1.0,
    cpi_lo: int = -14,
    cpi_hi: int | None = None,
    history_shift: float = 0.0,
) -> dict[str, Any]:
    """The scenario files ``Ruled`` reads: the discount file with a ``t`` month column and the
    value column ``rf_df``, the CPI file with a ``u`` month column."""
    df = scenario_file(
        "rf_df", 0, horizon, n_scen, lambda s, u: df0 if u == 0 else (0.99 - 0.01 * s) ** u
    )

    def cpi_at(s: int, u: int) -> float:
        if u > 0:
            return 100.0 * (1.002 + 0.001 * s) ** u
        return 100.0 * 1.002**u + history_shift * s

    cpi = scenario_file(
        "cpi", cpi_lo, horizon if cpi_hi is None else cpi_hi, n_scen, cpi_at, month_column="u"
    )
    return {"df": df, "cpi": cpi}


def run_ruled(
    tmp_path: Path,
    tables: dict[str, Any] | None = None,
    scenarios: dict[str, Any] | None = None,
    **settings: Any,
) -> RunResult:
    return run(
        build(Ruled),
        model_points=simple_model_points(),
        tables=ruled_tables() if tables is None else tables,
        scenarios=ruled_scenarios() if scenarios is None else scenarios,
        settings=RunSettings(valuation_date=VAL, **settings),
        run_dir=tmp_path / "ruled",
    )


GROUP_SCHEMA = Schema(
    fields=(
        Field("group_id", "string", unique=True),
        Field("pols_if_init", "number", "Count", gt=0),
        int_field("rem_m", ge=1, le=1000),
    ),
    horizon="rem_m",
    id_field="group_id",
)


class Grouped(Product):
    """A schema whose id field is not ``policy_id``: the outputs are keyed on it."""

    model_point = GROUP_SCHEMA

    @var(init=lambda mp: mp.pols_if_init, role="in_force")
    def x(self, t: Int) -> Count:
        return self.x(t - 1) * 0.9

    @var
    def total(self) -> Count:
        return sum_t(self.x)


def group_model_points(n: int = 2, rem_m: int = 6) -> Any:
    return pa.table(
        {
            "group_id": pa.array([f"G{i}" for i in range(n)], pa.string()),
            "pols_if_init": pa.array([10.0 * (i + 1) for i in range(n)], pa.float64()),
            "rem_m": pa.array([rem_m] * n, pa.int32()),
        }
    )


# ------------------------------------------------------------ a non-literal exponent (B0r)

POWER_DEN = 100_000
"""The denominator of ``Powered.x``: month values ``(t + j) / POWER_DEN``."""

POWER_SCHEMA = Schema(
    fields=(
        Field("policy_id", "string", unique=True),
        int_field("k", ge=-1, le=3),
        int_field("j", ge=1, le=100 * POWER_DEN),
        int_field("rem_m", ge=1, le=1000),
    ),
    horizon="rem_m",
)


class Powered(Product):
    """A model point field as an exponent, ``x(t) ** self.mp.k``, outside a recursive component
    (``whole``, emitted ``V_x[1:H+1] ** M_k``) and inside one (``term``, emitted
    ``V_x[t] ** m_k``, summed by ``acc``). Whether NumPy takes its reciprocal or square fast
    path for k = -1 or 2 there depends on the shapes of the batch, not on the formula."""

    model_point = POWER_SCHEMA

    @var
    def x(self, t: Int) -> Factor:
        return (t + self.mp.j) / POWER_DEN

    @var
    def whole(self, t: Int) -> Factor:
        return self.x(t) ** self.mp.k

    @var(init=0.0)
    def acc(self, t: Int) -> Factor:
        return self.acc(t - 1) + self.term(t)

    @var
    def term(self, t: Int) -> Factor:
        # a member of acc's component: the power is evaluated month by month
        return where(self.acc(t - 1) >= 0, self.x(t) ** self.mp.k, 0.0)


def powered_model_points(js: list[int], ks: list[int], rem_m: int = 12) -> Any:
    """``POWER_SCHEMA`` model points ``K0, K1, ...``, one per offset ``j`` and exponent ``k``."""
    n = len(js)
    return pa.table(
        {
            "policy_id": pa.array([f"K{i}" for i in range(n)], pa.string()),
            "k": pa.array(ks, pa.int32()),
            "j": pa.array(js, pa.int32()),
            "rem_m": pa.array([rem_m] * n, pa.int32()),
        }
    )


# ------------------------------------------------------------ the aggregation stage (B1)


class Covered(Product):
    """A projection whose outputs a stage sums: coverage units (a month quantity), fulfilment
    cash flows (a backward state, so its domain starts at t = 0), a small expense and the
    premium (a scalar). A scenario input scales the claims, so a run may carry several
    scenarios."""

    model_point = SIMPLE_SCHEMA
    scenario_inputs = (ScenarioInput("shock", "Factor"),)
    outputs = ("x", "cf", "cu", "fcf", "fee", "premium_total")

    @var(init=lambda mp: mp.pols_if_init, role="in_force")
    def x(self, t: Int) -> Count:
        return self.x(t - 1) * 0.98

    @var
    def cf(self, t: Int) -> Money:
        return (self.x(t - 1) * self.mp.premium) * self.scen.shock(t)

    @var
    def cu(self, t: Int) -> CoverageUnits:
        return as_cu(self.x(t - 1) * self.mp.premium)

    @var(terminal=0)
    def fcf(self, t: Int) -> Money:
        return (self.fcf(t + 1) + self.cf(t + 1)) * 0.995

    @var
    def fee(self, t: Int) -> Money:
        """Small beside fcf and cf, so that how three group totals are grouped shows."""
        return (self.x(t - 1) * self.mp.premium) * 0.0137

    @var
    def premium_total(self) -> Money:
        return (self.mp.pols_if_init * self.mp.premium) * 14.0


def covered_points(
    prefix: str, n: int = 3, rem_m: int = 12, scale: float = 1.0, ids: list[str] | None = None
) -> Any:
    """``SIMPLE_SCHEMA`` model points ``<prefix>00, <prefix>01, ...`` (or ``ids``) for
    ``Covered``."""
    names = ids if ids is not None else [f"{prefix}{i:02d}" for i in range(n)]
    n = len(names)
    return pa.table(
        {
            "policy_id": pa.array(names, pa.string()),
            "k": pa.array([2 + i for i in range(n)], pa.int32()),
            "premium": pa.array([scale * (10.0 + 3.0 * i) for i in range(n)], pa.float64()),
            "pols_if_init": pa.array([1.0 + 0.5 * i for i in range(n)], pa.float64()),
            "rem_m": pa.array([rem_m] * n, pa.int32()),
        }
    )


@functools.cache
def compiled_covered() -> CompiledModel:
    return build(Covered)


def run_covered(
    tmp_path: Path,
    name: str,
    points: Any,
    shocks: tuple[float, ...] = (1.0,),
    valuation_date: dt.date = VAL,
    **settings: Any,
) -> RunResult:
    """One ``Covered`` run, one scenario per shock (constant over the months; the file reaches
    month 60, so a run may set a longer horizon)."""
    shock = scenario_file("shock", 0, 60, len(shocks), lambda s, u: shocks[s])
    return run(
        compiled_covered(),
        model_points=points,
        scenarios={"shock": shock},
        settings=RunSettings(valuation_date=valuation_date, **settings),
        run_dir=tmp_path / name,
    )


STAGE_SCHEMA = Schema(
    fields=(
        Field("group_id", "string", unique=True),
        Field("j", "number", "Rate[Monthly]", ge=0, le=0.1),
    ),
    id_field="group_id",
)

MEMBERS = {"G0": ["B01", "A00", "A02"], "G1": ["A01", "B00", "B02"]}
"""Two groups across two class runs (``A..`` and ``B..``), members listed out of order."""


def stage_groups(ids: tuple[str, ...] = ("G1", "G0"), j: tuple[float, ...] = (0.004, 0.002)) -> Any:
    """The stage's model points: one row per group, listed out of order."""
    return pa.table(
        {"group_id": pa.array(list(ids), pa.string()), "j": pa.array(list(j), pa.float64())}
    )


class Release(Aggregation):
    """A toy CSM roll-forward (design section 9's ``CsmRollForward`` in miniature): a backward
    recursion over a group series (``cu_next``) feeds the forward ones (``csm``, ``lc``), whose
    inits are scalars formed from a scalar series and a fixed month of another."""

    model_point = STAGE_SCHEMA
    bases = (Basis("cur"),)
    series = (
        GroupSum("cu_g", "cur", "cu", "CoverageUnits"),
        GroupSum("fcf_g", "cur", "fcf", "Money", start=0),
        GroupSum("p_g", "cur", "premium_total", "Money", time=False),
    )

    @var
    def d(self) -> Factor:
        return 1.0 / (1 + self.group.j)

    @var(terminal=0)
    def cu_next(self, t: Int) -> CoverageUnits:
        return self.series.cu_g(t + 1) + self.d() * self.cu_next(t + 1)

    @var
    def units(self, t: Int) -> CoverageUnits:
        return self.series.cu_g(t) + self.cu_next(t)

    @var
    def csm_0(self) -> Money:
        gap = self.series.p_g() - self.series.fcf_g.at(0)
        return where(gap > 0, gap, 0.0)

    @var
    def lc_0(self) -> Money:
        gap = self.series.fcf_g.at(0) - self.series.p_g()
        return where(gap > 0, gap, 0.0)

    @var
    def acc(self, t: Int) -> Money:
        return self.group.j * self.csm(t - 1)

    @var
    def release(self, t: Int) -> Money:
        u = self.units(t)
        pre = self.csm(t - 1) + self.acc(t)
        return where(u > 0, pre * (self.series.cu_g(t) / where(u > 0, u, 1.0)), pre)

    @var(init=lambda g: g.csm_0())
    def csm(self, t: Int) -> Money:
        return (self.csm(t - 1) + self.acc(t)) - self.release(t)

    @var(init=lambda g: g.lc_0())
    def lc(self, t: Int) -> Money:
        f0 = self.series.fcf_g(t - 1)
        return where(f0 > 0, self.lc(t - 1) * (self.series.fcf_g(t) / where(f0 > 0, f0, 1.0)), 0.0)


def closed_form_release(
    cu_g: list[float], fcf_g: list[float], p_g: float, j: float
) -> dict[str, list[float]]:
    """What ``Release`` computes for one group and scenario, written independently with plain
    floats in the model's grouping, from the group series."""
    horizon = len(cu_g) - 1
    d = 1.0 / (1 + j)
    cu_next = [0.0] * (horizon + 1)
    for t in range(horizon - 1, -1, -1):
        cu_next[t] = cu_g[t + 1] + d * cu_next[t + 1]
    units = [0.0] + [cu_g[t] + cu_next[t] for t in range(1, horizon + 1)]
    gap = p_g - fcf_g[0]
    csm = [gap if gap > 0 else 0.0] + [0.0] * horizon
    lc = [-gap if -gap > 0 else 0.0] + [0.0] * horizon
    acc = [0.0] * (horizon + 1)
    release = [0.0] * (horizon + 1)
    for t in range(1, horizon + 1):
        acc[t] = j * csm[t - 1]
        pre = csm[t - 1] + acc[t]
        u = units[t]
        release[t] = pre * (cu_g[t] / u) if u > 0 else pre
        csm[t] = (csm[t - 1] + acc[t]) - release[t]
        f0 = fcf_g[t - 1]
        lc[t] = lc[t - 1] * (fcf_g[t] / f0) if f0 > 0 else 0.0
    return {
        "cu_next": cu_next,
        "units": units,
        "acc": acc,
        "release": release,
        "csm": csm,
        "lc": lc,
    }


def release_bases(
    tmp_path: Path, shocks: tuple[float, ...] = (1.0,), **settings: Any
) -> dict[str, Any]:
    """The ``cur`` basis of ``Release``: two class runs with disjoint policies."""
    a = run_covered(tmp_path, f"class-a-{len(shocks)}", covered_points("A"), shocks, **settings)
    b = run_covered(
        tmp_path, f"class-b-{len(shocks)}", covered_points("B", scale=1.5), shocks, **settings
    )
    return {"cur": [a, b]}


def run_stage(
    tmp_path: Path,
    stage: type[Aggregation],
    series: dict[str, Any],
    name: str = "stage",
    groups: Any = None,
    scenarios: dict[str, Any] | None = None,
    valuation_date: dt.date = VAL,
    **settings: Any,
) -> RunResult:
    return run(
        build(stage),
        model_points=stage_groups() if groups is None else groups,
        scenarios=scenarios,
        series=series,
        settings=RunSettings(valuation_date=valuation_date, **settings),
        run_dir=tmp_path / name,
    )


# ------------------------------------------------------------ aggregation runs (B2)

V_REC = dt.date(2025, 12, 31)
"""The toy group's recognition date (in-force 3.1's)."""

V_NOW = dt.date(2026, 12, 31)
"""A valuation date a year later: ``tau = tau0 = 12``."""

MEMBER_SCHEMA = Schema(
    fields=(
        int_field("policy_id", ge=1, unique=True),
        Field("portfolio", "string"),
        int_field("cohort", ge=1900, le=2200),
        Field("profit_bucket", "enum", enum=PROFIT_BUCKETS),
        Field("issue_date", "date"),
        Field("premium", "number", "MoneyPerPolicy", gt=0),
        Field("pols_if_init", "number", "Count", gt=0),
        int_field("rem_m", ge=1, le=1000),
    ),
    horizon="rem_m",
)

EXPENSE = Table("expense", keys=(), columns=(Column("maint", "MoneyPerPolicy", ge=0),))
ILP = Table("ilp", keys=(), columns=(Column("ilp", "Factor", ge=0, le=0.5),))
RA_PARAM = Table("ra_param", keys=(), columns=(Column("alpha", "Prob"),))


class Member(Product):
    """A projection of a group's members (design section 9's class runs in miniature): its
    model points carry the group key and the issue date; the discount curve, the CPI path and
    the illiquidity table are its financial inputs, the expense and RA tables its
    non-financial ones."""

    model_point = MEMBER_SCHEMA
    assumption_tables = (EXPENSE, ILP, RA_PARAM)
    scenario_inputs = (
        ScenarioInput("rf_df", "Factor", gt=0),
        ScenarioInput("cpi", "Index", gt=0),
    )
    outputs = ("x", "cf", "cu", "fcf", "premium_total")

    @var(init=lambda mp: mp.pols_if_init, role="in_force")
    def x(self, t: Int) -> Count:
        return self.x(t - 1) * 0.98

    @var
    def esc(self, t: Int) -> Factor:
        return self.scen.cpi(t - 1) / self.scen.cpi.at(0)

    @var
    def cf(self, t: Int) -> Money:
        return self.x(t - 1) * ((self.mp.premium * self.esc(t)) + self.tables.expense.maint)

    @var
    def cu(self, t: Int) -> CoverageUnits:
        return as_cu(self.x(t - 1) * self.mp.premium)

    @var(domain="state")
    def df(self, t: Int) -> Factor:
        return self.scen.rf_df(t) * (1 - self.tables.ilp.ilp)

    @var(terminal=0)
    def fcf(self, t: Int) -> Money:
        return (self.fcf(t + 1) + self.cf(t + 1)) * (self.df(t + 1) / self.df(t))

    @var
    def premium_total(self) -> Money:
        return (self.mp.pols_if_init * self.mp.premium) * 30.0


@functools.cache
def compiled_member() -> CompiledModel:
    return build(Member)


def member_points(
    ids: list[int],
    *,
    issue: dt.date = V_REC,
    cohort: int = 2025,
    bucket: str = "OTHER",
    rem_m: int = 24,
    scale: float = 1.0,
    cohorts: dict[int, int] | None = None,
    issues: dict[int, dt.date] | None = None,
) -> Any:
    """``MEMBER_SCHEMA`` model points of portfolio ``IA``; ``cohorts`` and ``issues`` override
    the cohort or the issue date of single policies."""
    cohorts = cohorts or {}
    issues = issues or {}
    return pa.table(
        {
            "policy_id": pa.array(ids, pa.int64()),
            "portfolio": pa.array(["IA"] * len(ids), pa.string()).dictionary_encode(),
            "cohort": pa.array([cohorts.get(i, cohort) for i in ids], pa.int16()),
            "profit_bucket": pa.array([bucket] * len(ids), pa.string()),
            "issue_date": pa.array([issues.get(i, issue) for i in ids], pa.date32()),
            "premium": pa.array([scale * (10.0 + 0.5 * (i % 7)) for i in ids], pa.float64()),
            "pols_if_init": pa.array([1.0 + 0.25 * (i % 5) for i in ids], pa.float64()),
            "rem_m": pa.array([rem_m] * len(ids), pa.int32()),
        }
    )


def keyless(column: str, value: float, **metadata: str) -> Any:
    """A one-row table with ``halley.<key>`` schema metadata."""
    table = pa.table({column: pa.array([value], pa.float64())})
    return table.replace_schema_metadata({f"halley.{k}": v for k, v in metadata.items()})


def _with_metadata(table: Any, meta: dict[str, str] | None) -> Any:
    return table.replace_schema_metadata({f"halley.{k}": v for k, v in (meta or {}).items()})


def curve(
    rate: float,
    n_scen: int = 1,
    column: str = "rf_df",
    u_hi: int = 60,
    meta: dict[str, str] | None = None,
) -> Any:
    """A discount curve ``exp(-rate * t / 12)`` (scenario ``s`` adds ``s / 100`` to the rate),
    months ``0..u_hi``, with ``halley.<key>`` schema metadata from ``meta``."""
    table = scenario_file(
        column, 0, u_hi, n_scen, lambda s, u: float(np.exp(-(rate + s / 100) * u / 12))
    )
    return _with_metadata(table, meta)


def cpi_path(
    growth: float, n_scen: int = 1, u_hi: int = 60, meta: dict[str, str] | None = None
) -> Any:
    """A CPI path ``100 * (1 + growth) ** (u / 12)``, months ``0..u_hi``."""
    table = scenario_file(
        "cpi", 0, u_hi, n_scen, lambda s, u: 100.0 * (1 + growth + s / 100) ** (u / 12)
    )
    return _with_metadata(table, meta)


def run_member(
    run_dir: Path,
    points: Any,
    *,
    rf_df: Any,
    cpi: Any,
    expense: Any,
    ilp: Any,
    ra_param: Any,
    valuation_date: dt.date,
    horizon: int,
    **settings: Any,
) -> RunResult:
    """One ``Member`` class run: every run of a basis takes the same horizon; ``settings`` adds
    to the ``RunSettings`` (a batch size, a number of workers)."""
    return run(
        compiled_member(),
        model_points=points,
        tables={"expense": expense, "ilp": ilp, "ra_param": ra_param},
        scenarios={"rf_df": rf_df, "cpi": cpi},
        settings=RunSettings(valuation_date=valuation_date, horizon=horizon, **settings),
        run_dir=run_dir,
    )


def group_row(**fields: Any) -> Any:
    """A groups file of one row (in-force 3.3): group ``IA-2025-OTHER``, recognised at
    ``V_REC``, with the stage's own field ``j``; ``fields`` adds or overrides columns (a value
    of ``None`` drops the column; a list gives several rows)."""
    row: dict[str, Any] = {
        "portfolio": "IA",
        "cohort": 2025,
        "profit_bucket": "OTHER",
        "recognition_date": V_REC,
        "j": 0.002,
    }
    row.update(fields)
    types = {"cohort": pa.int16(), "j": pa.float64()}
    columns: dict[str, Any] = {}
    for name, value in row.items():
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        if isinstance(values[0], dt.date):
            columns[name] = pa.array(values, pa.date32())
        else:
            columns[name] = pa.array(values, types.get(name))
    return pa.table(columns)


RECOGNISE_OUTPUTS = ("csm", "lc", "release", "cu_next", "csm_0", "lc_0", "fcf_g", "p_g")
ROLL_OUTPUTS = (*RECOGNISE_OUTPUTS, "delta", "aoc", "lock", "months")


class Recognise(Release):
    """A toy recognition stage (design section 9's ``NewGroup`` in miniature) on the group
    schema of in-force 3.3: ``Release``'s roll-forward, storing the series it closes on so that
    a later in-force stage reads them from this run."""

    model_point = group_schema(Field("j", "number", "Rate[Monthly]", ge=0, le=0.1))
    outputs = RECOGNISE_OUTPUTS

    @var(domain="state")
    def fcf_g(self, t: Int) -> Money:
        return self.series.fcf_g(t)

    @var
    def p_g(self) -> Money:
        return self.series.p_g()


class Roll(Recognise):
    """A toy in-force stage (``InForceGroup`` in miniature): bases ``old``, ``new`` and ``cur``,
    the previous run's quantities as derived group fields, the locked-in curve ``p_l`` as its
    own scenario input, and the locked-in hashes on the groups file."""

    model_point = group_schema(
        Field("j", "number", "Rate[Monthly]", ge=0, le=0.1), previous=True, locked_in=True
    )
    bases = (Basis("old"), Basis("new"), Basis("cur"))
    series = (
        *Release.series[:2],
        GroupSum("fcf_old", "old", "fcf", "Money", start=0),
        GroupSum("fcf_new", "new", "fcf", "Money", start=0),
    )
    scenario_inputs = (ScenarioInput("p_l", "Factor", gt=0, column="rf_df"),)
    outputs = ROLL_OUTPUTS

    @var
    def delta(self) -> Money:
        return self.series.fcf_new.at(0) - self.series.fcf_old.at(0)

    @var
    def csm_0(self) -> Money:
        gap = (self.group.csm_prev - self.group.lc_prev) - self.delta()
        return where(gap > 0, gap, 0.0)

    @var
    def lc_0(self) -> Money:
        gap = self.delta() - (self.group.csm_prev - self.group.lc_prev)
        return where(gap > 0, gap, 0.0)

    @var
    def p_g(self) -> Money:
        return self.group.p_g_prev

    @var
    def aoc(self) -> Money:
        return (self.group.f_prev_tau - self.group.f_prev_0) + self.group.lc_prev_tau

    @var(domain="state")
    def lock(self, t: Int) -> Factor:
        return self.scen.p_l(t)

    @var
    def months(self) -> Int:
        return (self.group.tau0 - self.group.tau) + (self.group.i_acc + self.group.i_rec)


# ----------------------------------------- formulas an earlier Halley computed wrongly

REGIONS = ("NORTH", "EAST", "SOUTH")
REGION_SCHEMA = Schema(
    fields=(
        Field("policy_id", "string", unique=True),
        Field("home", "enum", enum=REGIONS),
        Field("mail", "enum", enum=REGIONS),
        Field("garage", "enum", enum=("SOUTH", "NORTH")),
        Field("branch", "enum", enum=("WEST", "SOUTH")),
        int_field("rem_m", ge=1, le=1000),
    ),
    horizon="rem_m",
)


class Regions(Product):
    """Enum fields compared with each other. ``mail`` lists the values of ``home`` in its order;
    ``garage`` lists two of them in another order, and ``branch`` one of them after a value of
    its own."""

    model_point = REGION_SCHEMA

    @var
    def at_home(self) -> Factor:
        return where(self.mp.home == self.mp.garage, 1.0, 0.0)  # type: ignore[return-value] - literals

    @var
    def away(self) -> Factor:
        return where(self.mp.home != self.mp.garage, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def same_list(self) -> Factor:
        return where(self.mp.home == self.mp.mail, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def moved(self, t: Int) -> Factor:
        region = where(t > 2, self.mp.branch, self.mp.home)
        return where(region == self.mp.garage, 1.0, 0.0)  # type: ignore[return-value]

    @var(init=0.0)
    def months_away(self, t: Int) -> Factor:
        return self.months_away(t - 1) + where(self.mp.home != self.mp.garage, 1.0, 0.0)


def region_points() -> Any:
    return pa.table(
        {
            "policy_id": ["R0", "R1", "R2", "R3"],
            "home": ["NORTH", "SOUTH", "NORTH", "EAST"],
            "mail": ["NORTH", "NORTH", "SOUTH", "EAST"],
            "garage": ["NORTH", "SOUTH", "SOUTH", "NORTH"],
            "branch": ["SOUTH", "WEST", "SOUTH", "WEST"],
            "rem_m": pa.array([4] * 4, pa.int32()),
        }
    )


class Flows(Product):
    """The two sums of a flow that another variable reads at ``t - 1``: the flow declared a
    state, from t = 0, and a month quantity that returns it, from t = 1."""

    model_point = SIMPLE_SCHEMA

    @var(domain="state")
    def flow(self, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init

    @var
    def flow_m(self, t: Int) -> Money:
        return self.flow(t)

    @var
    def last_month(self, t: Int) -> Money:
        return self.flow(t - 1)

    @var
    def from_0(self) -> Money:
        return sum_t(self.flow)

    @var
    def from_1(self) -> Money:
        return sum_t(self.flow_m)


def premium_share(share: float) -> Any:
    """A variable made by a function, to attach to a class under a name of its own."""

    @var
    def made(self: Any, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init * share

    return made


class Attached(Product):
    """Three variables made by one function and attached in a loop."""

    model_point = SIMPLE_SCHEMA
    admin: Any
    claims: Any
    sales: Any

    @var
    def total(self, t: Int) -> Money:
        return self.admin(t) + self.claims(t) + self.sales(t)


SHARES = {"admin": 0.01, "claims": 0.02, "sales": 0.04}
for _name, _share in SHARES.items():
    setattr(Attached, _name, premium_share(_share))


class Fees(Product):
    model_point = SIMPLE_SCHEMA

    @var
    def fee(self, t: Int) -> Money:
        return self.mp.premium * self.mp.pols_if_init

    @var(init=100.0)
    def fund(self, t: Int) -> Money:
        return self.fund(t - 1) + self.fee(t)


class HalfFees(Fees):
    """Two overrides that read the parent's formulas, each kept under a name of its own. The
    parent's formula of ``fund`` reads this model's ``fund`` and ``fee``."""

    fee_base = Fees.fee
    fund_base = Fees.fund

    @var
    def fee(self, t: Int) -> Money:
        return self.fee_base(t) * 0.5

    @var(init=100.0)
    def fund(self, t: Int) -> Money:
        return self.fund_base(t) * 1.5

    @var
    def change(self, t: Int) -> Money:
        return self.fee(t) - self.fee_base(t)


def k_points(*ks: int, rem_m: int = 6) -> Any:
    """:func:`simple_model_points` with these values of ``k``, which may be 0."""
    points = simple_model_points(len(ks), rem_m)
    return points.set_column(points.schema.get_field_index("k"), "k", pa.array(ks, pa.int32()))


class Guarded(Product):
    """Divisions by zero, and powers and logarithms without a value, that no value comes from: in
    the branch ``where()`` discards, beside an operand of ``&`` or ``|`` that settles the result,
    and of two plain numbers in a recursion (``t - 2`` at t = 2), where Python would raise an
    exception or give a complex number."""

    model_point = SIMPLE_SCHEMA

    @var
    def phase(self, t: Int) -> Int:
        return where(self.mp.k > 0, t % self.mp.k, -1)

    @var
    def due(self, t: Int) -> Factor:
        k = self.mp.k
        return where((k > 0) & (t % k == 0) & (t // k <= 2), 1.0, 0.0)  # type: ignore[return-value]

    @var
    def free(self, t: Int) -> Factor:
        return where((t // self.mp.k > 1) | ~(self.mp.k > 0), 1.0, 0.0)  # type: ignore[return-value]

    @var(init=0)
    def shares(self, t: Int) -> Int:
        return self.shares(t - 1) + where(t > 2, 12 // (t - 2), 0)  # type: ignore[operator]

    @var
    def each(self, t: Int) -> MoneyPerPolicy:
        return where(self.mp.k > 0, self.mp.premium / self.mp.k, 0.0)

    @var
    def dear(self, t: Int) -> Factor:
        return where((self.mp.k > 0) & (12.0 / self.mp.k > 5.0), 1.0, 0.0)  # type: ignore[return-value]

    @var
    def cheap(self, t: Int) -> Factor:
        return where((12.0 / self.mp.k < 5.0) | ~(self.mp.k > 0), 1.0, 0.0)  # type: ignore[return-value]

    @var(init=0.0)
    def paid(self, t: Int) -> Factor:
        return self.paid(t - 1) + where(t > 2, 12.0 / (t - 2), 0.0)

    @var(init=0.0)
    def spot(self, t: Int) -> Rate[Annual]:
        return where(t > 2, ann_spot(0.5, t - 2), self.spot(t - 1))

    @var(init=0.0)
    def spot_once(self, t: Int) -> Rate[Annual]:
        return where(t == 4, ann_spot(1.0 * (t - 2), t), self.spot_once(t - 1))  # type: ignore[operator]

    @var
    def inverse(self, t: Int) -> Factor:
        return where(self.mp.k > 0, (1.0 * self.mp.k) ** -1, 0.0)

    @var(init=0.0)
    def halved(self, t: Int) -> Factor:
        return where(t > 4, (2.0 * (t - 4)) ** -1, self.halved(t - 1))  # type: ignore[operator]

    @var(init=0.0)
    def huge(self, t: Int) -> Factor:
        return self.huge(t - 1) + where(t > 9, (1e200 * t) ** t, 1.0)  # type: ignore[operator]

    @var(init=0.0)
    def rooted(self, t: Int) -> Factor:
        return self.rooted(t - 1) + where(t > 4, (1.0 * (t - 5)) ** 0.5, 0.0)  # type: ignore[operator]

    @var
    def settled(self, t: Int) -> Factor:
        k = self.mp.k
        return where((k > 0) & (log(1.0 * (k - 1)) < 0.5), 1.0, 0.0)  # type: ignore[return-value]

    @var
    def nested(self, t: Int) -> Factor:
        k = self.mp.k
        return where(k > 0, where(sqrt(1.0 * (k - 1)) > 1.2, 1.0, 2.0), 3.0)  # type: ignore[return-value]

    @var
    def asked(self, t: Int) -> Factor:
        x = log(1.0 * (self.mp.k - 1))
        return where(x != x, -1.0, 1.0)  # type: ignore[return-value]

    @var
    def missing(self, t: Int) -> Factor:
        x = log(1.0 * self.mp.k) ** 0.7
        return where(x != x, -1.0, 1.0)  # type: ignore[return-value]


class Infinite(Product):
    """Infinities from ``log(0.0)`` and from results too large for a float. Beside an ordinary
    number each is what it stands for, so for a ``k`` of 0 and 1 every variable is right."""

    model_point = SIMPLE_SCHEMA

    @var
    def lapsed(self, t: Int) -> Factor:
        return 1.0 / (1.0 + exp(1000.0 * self.mp.k))

    @var
    def force(self, t: Int) -> Factor:
        return minimum(-log(1.0 * self.mp.k), 5.0)

    @var
    def above(self, t: Int) -> Factor:
        return where(exp(1000.0 * self.mp.k) > 3.0, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def capped(self, t: Int) -> Factor:
        return minimum((1e200 * self.mp.k) ** 2, 9.0)

    @var
    def squared(self, t: Int) -> Factor:
        return minimum(log(1.0 * self.mp.k) ** where(self.mp.k < 5, 2.0, 0.5), 9.0)

    @var(domain="state")
    def survival(self, t: Int) -> Factor:
        return exp(-exp(1.5 * log(t / 12)))


RATE = Table("rate", keys=(Key("n", lo=0, hi=12),), columns=(Column("v", "Factor"),))


def rate_table() -> Any:
    return pa.table({"n": pa.array(range(13), pa.int64()), "v": [n / 8 for n in range(13)]})


class KeyedByK(Product):
    """A table key and an ``at()`` month that divide by zero in the branch ``where()`` discards:
    both backends read them at 0."""

    model_point = SIMPLE_SCHEMA
    assumption_tables = (RATE,)

    @var
    def whole(self, t: Int) -> Factor:
        return where(self.mp.k > 0, self.tables.rate[12 // self.mp.k], 0.5)

    @var(init=0.0)
    def stepped(self, t: Int) -> Factor:
        return self.stepped(t - 1) + where(t > 2, self.tables.rate[t % (t - 2)], 0.25)

    @var
    def month(self, t: Int) -> Factor:
        return where(self.mp.k > 0, at(self.stepped, t % self.mp.k), 0.0)


KEYED_BY_K = {
    "whole": [[0.0] + [0.5] * 6, [0.0] + [0.75] * 6, [0.0] + [0.5] * 6],
    "stepped": [[0.0, 0.25, 0.5, 0.5, 0.5, 0.75, 1.0]] * 3,
    "month": [[0.0] * 7, [0.0, 0.25, 0.0, 0.25, 0.0, 0.25, 0.0], [0.0, 0.25, 0.5] * 2 + [0.0]],
}
"""What :class:`KeyedByK` stores for a ``k`` of 0, 2 and 3 over six months."""


class PhaseByK(Product):
    model_point = SIMPLE_SCHEMA

    @var
    def phase(self, t: Int) -> Int:
        return t % self.mp.k


class DueByK(Product):
    """The 0 that a division by zero gives, hidden by the comparisons that read it."""

    model_point = SIMPLE_SCHEMA

    @var
    def due(self, t: Int) -> Factor:
        return where((t % self.mp.k == 0) | (t // self.mp.k < 1), 1.0, 0.0)  # type: ignore[return-value]


class SharedStep(Product):
    """No policy axis: the divisor is 0 at t = 3 for every policy."""

    model_point = SIMPLE_SCHEMA

    @var
    def n(self, t: Int) -> Int:
        return 12 // (t - 3)  # type: ignore[operator]


class SteppedByK(Product):
    """A recursion, which stops at the first month a divisor is 0."""

    model_point = SIMPLE_SCHEMA

    @var(init=0)
    def n(self, t: Int) -> Int:
        return self.n(t - 1) + t % (self.mp.k - t)


class SteppedPlain(Product):
    """Two plain numbers in a recursion: ``t`` is a Python int there."""

    model_point = SIMPLE_SCHEMA

    @var(init=0)
    def n(self, t: Int) -> Int:
        return self.n(t - 1) + 12 % (t - 3)  # type: ignore[operator]


class StartByK(Product):
    """A division in an ``init``."""

    model_point = SIMPLE_SCHEMA

    @var(init=lambda mp: mp.rem_m // mp.k)
    def n(self, t: Int) -> Int:
        return self.n(t - 1) + 1


class HiddenByK(Product):
    """The infinity that a ``/`` by zero gives, turned into an ordinary number by the formula
    that reads it. Each variable divides by zero for a ``k`` of its own."""

    model_point = SIMPLE_SCHEMA

    @var
    def capped(self, t: Int) -> MoneyPerPolicy:
        return minimum(self.mp.premium / self.mp.k, self.mp.premium)

    @var
    def floored(self, t: Int) -> MoneyPerPolicy:
        return maximum(-self.mp.premium / (self.mp.k - 1), -self.mp.premium)

    @var
    def compared(self, t: Int) -> Factor:
        return where(1.0 / (self.mp.k - 2) > 0.5, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def inverted(self, t: Int) -> Factor:
        return 1.0 / (1.0 / (self.mp.k - 3))

    @var
    def decayed(self, t: Int) -> Factor:
        return exp(-1.0 / (self.mp.k - 4))

    @var
    def forward(self, t: Int) -> Rate[Monthly]:
        return minimum(fwd_rate(1.0, 1.0 * (self.mp.k - 5)), 1.0)

    @var
    def forward_annual(self, t: Int) -> Rate[Annual]:
        return minimum(ann_fwd(1.0, 1.0 * (self.mp.k - 6)), 1.0)

    @var
    def spot(self, t: Int) -> Rate[Annual]:
        return ann_spot(1.0, self.mp.k - 7)  # 1 ** -inf is 1


class SharedRatio(Product):
    """The infinity itself, stored."""

    model_point = SIMPLE_SCHEMA

    @var
    def x(self, t: Int) -> Factor:
        return 1.0 / (t - 3)  # type: ignore[operator]


class SteppedRatio(Product):
    """Two plain numbers in a recursion, where Python refuses to divide and Numba does not."""

    model_point = SIMPLE_SCHEMA

    @var(init=0.0)
    def x(self, t: Int) -> Factor:
        return self.x(t - 1) + minimum(1.0 / (t - 3), 1.0)  # type: ignore[operator]


class RunRatio(Product):
    """Two plain numbers in a variable without a time dimension, at a horizon of 6."""

    model_point = SIMPLE_SCHEMA

    @var
    def x(self) -> Factor:
        return minimum(1.0 / (self.run.horizon - 6), 1.0)


class PoweredByK(Product):
    """The infinity that zero to a negative power gives, turned into an ordinary number by the
    formula that reads it. Each variable raises a zero for a ``k`` of its own."""

    model_point = SIMPLE_SCHEMA

    @var
    def counted(self, t: Int) -> Factor:
        return minimum(0.0 ** (self.mp.k - 1), 1.0)  # type: ignore[operator]

    @var
    def capped(self, t: Int) -> Factor:
        return minimum((1.0 * (self.mp.k - 1)) ** -1, 1.0)

    @var
    def compared(self, t: Int) -> Factor:
        return where((1.0 * (self.mp.k - 2)) ** (-t) > 0.5, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def chosen(self, t: Int) -> Factor:
        return minimum(where(self.mp.k == 3, 0, 10) ** -1, 1.0)  # type: ignore[return-value]

    @var
    def spot(self, t: Int) -> Rate[Annual]:
        return minimum(ann_spot(1.0 * (self.mp.k - 4), 12), 1.0)

    @var
    def spot_by_month(self, t: Int) -> Rate[Annual]:
        return minimum(ann_spot(where(self.mp.k == 5, 0.0, 1.0), t), 1.0)


class SteppedByPower(Product):
    """A recursion, which stops at the first month a zero is raised."""

    model_point = SIMPLE_SCHEMA

    @var(init=0.0)
    def x(self, t: Int) -> Factor:
        return self.x(t - 1) + minimum((1.0 * (self.mp.k - t)) ** -1, 1.0)


class SteppedPower(Product):
    """Two plain numbers in a recursion, where Python refuses the power and Numba does not."""

    model_point = SIMPLE_SCHEMA

    @var(init=0.0)
    def x(self, t: Int) -> Factor:
        return self.x(t - 1) + minimum((1.0 * (t - 3)) ** -1, 1.0)  # type: ignore[operator]


class RunPower(Product):
    """Two plain numbers in a variable without a time dimension, at a horizon of 6."""

    model_point = SIMPLE_SCHEMA

    @var
    def x(self) -> Factor:
        return minimum((1.0 * (self.run.horizon - 6)) ** -1, 1.0)  # type: ignore[operator]


ZERO_DIVISORS: list[tuple[type[Product], tuple[int, ...], str, str]] = [
    (PhaseByK, (0, 2, 0), "phase", "phase divides by zero in (t % mp.k); policies S00, S02"),
    (
        DueByK,
        (3, 0),
        "due",
        "due divides by zero in (t % mp.k) or (t // mp.k); policies S01",
    ),
    (SharedStep, (1, 1), "n", "n divides by zero in (12 // (t - 3)); policies S00, S01"),
    (SteppedByK, (4, 2, 5), "n", "n divides by zero in (t % (mp.k - t)); policies S01"),
    (SteppedPlain, (1, 1), "n", "n divides by zero in (12 % (t - 3))"),
    (StartByK, (2, 0), "n", "n divides by zero in (mp.rem_m // mp.k); policies S01"),
    (HiddenByK, (0, 9), "capped", "capped divides by zero in (mp.premium / mp.k); policies S00"),
    (
        HiddenByK,
        (9, 1),
        "floored",
        "floored divides by zero in ((-mp.premium) / (mp.k - 1)); policies S01",
    ),
    (HiddenByK, (2, 9), "compared", "compared divides by zero in (1.0 / (mp.k - 2)); policies S00"),
    (
        HiddenByK,
        (9, 3),
        "inverted",
        "inverted divides by zero in (1.0 / (1.0 / (mp.k - 3))) or (1.0 / (mp.k - 3)); "
        "policies S01",
    ),
    (HiddenByK, (4, 9), "decayed", "decayed divides by zero in (-1.0 / (mp.k - 4)); policies S00"),
    (
        HiddenByK,
        (9, 5),
        "forward",
        "forward divides by zero in fwd_rate(1.0, (1.0 * (mp.k - 5))); policies S01",
    ),
    (
        HiddenByK,
        (6, 9),
        "forward_annual",
        "forward_annual divides by zero in ann_fwd(1.0, (1.0 * (mp.k - 6))); policies S00",
    ),
    (
        HiddenByK,
        (9, 7),
        "spot",
        "spot divides by zero in ann_spot(1.0, (mp.k - 7)); policies S01",
    ),
    (SharedRatio, (1, 1), "x", "x divides by zero in (1.0 / (t - 3)); policies S00, S01"),
    (SteppedRatio, (1, 1), "x", "x divides by zero in (1.0 / (t - 3))"),
    (RunRatio, (1, 1), "x", "x divides by zero in (1.0 / (run.horizon - 6))"),
    (
        PoweredByK,
        (0, 9),
        "counted",
        "counted divides by zero in (0.0 ** (mp.k - 1)); policies S00",
    ),
    (
        PoweredByK,
        (9, 1),
        "capped",
        "capped divides by zero in ((1.0 * (mp.k - 1)) ** -1); policies S01",
    ),
    (
        PoweredByK,
        (2, 9),
        "compared",
        "compared divides by zero in ((1.0 * (mp.k - 2)) ** (-t)) or compares a NaN in "
        "(((1.0 * (mp.k - 2)) ** (-t)) > 0.5); policies S00",
    ),
    (
        PoweredByK,
        (9, 3),
        "chosen",
        "chosen divides by zero in (where((mp.k == 3), 0, 10) ** -1); policies S01",
    ),
    (
        PoweredByK,
        (4, 9),
        "spot",
        "spot divides by zero in ann_spot((1.0 * (mp.k - 4)), 12); policies S00",
    ),
    (
        PoweredByK,
        (9, 5),
        "spot_by_month",
        "spot_by_month divides by zero in ann_spot(where((mp.k == 5), 0.0, 1.0), t); policies S01",
    ),
    (
        SteppedByPower,
        (4, 2, 5),
        "x",
        "x divides by zero in ((1.0 * (mp.k - t)) ** -1); policies S01",
    ),
    (SteppedPower, (1, 1), "x", "x divides by zero in ((1.0 * (t - 3)) ** -1)"),
    (RunPower, (1, 1), "x", "x divides by zero in ((1.0 * (run.horizon - 6)) ** -1)"),
]
"""A model, its policies' ``k``, the variable that fails and the whole message."""


class NanByK(Product):
    """A NaN read by a comparison, which is then false whatever it asks (``!=`` is true). Each
    variable meets one for a ``k`` of its own."""

    model_point = SIMPLE_SCHEMA

    def sign(self, k: int) -> Factor:
        return where(self.mp.k == k, -1.0, 1.0)  # type: ignore[return-value]

    @var
    def logged(self, t: Int) -> Factor:
        return where(log(self.sign(0)) < 0.5, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def rooted(self, t: Int) -> Factor:
        return where(self.sign(1) ** 0.5 >= 0.0, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def cancelled(self, t: Int) -> Factor:
        big = exp(-1000.0 * self.sign(2))
        return where(big - big == 0.0, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def unequal(self, t: Int) -> Factor:
        return where(1.0 * self.mp.k != sqrt(self.sign(3)), 1.0, 0.0)  # type: ignore[return-value]


class BothByK(Product):
    """Two operands of ``&`` without a value. The false that each gives would settle the other."""

    model_point = SIMPLE_SCHEMA

    @var
    def x(self, t: Int) -> Factor:
        k = self.mp.k
        return where((log(1.0 * (k - 1)) < 9.0) & (1.0 / k < 5.0), 1.0, 0.0)  # type: ignore[return-value]


class RootByK(Product):
    """A fractional power of minus infinity, ``log(0.0)``, has no value, like one of any negative
    number. C's pow gives plus infinity, or 0 for a negative power."""

    model_point = SIMPLE_SCHEMA

    def low(self, k: int) -> Factor:
        return log(where(self.mp.k == k, 0.0, 2.0))

    @var
    def halved(self, t: Int) -> Factor:
        return minimum(self.low(0) ** 0.5, 5.0)

    @var
    def raised(self, t: Int) -> Factor:
        return where(self.low(1) ** 0.7 > 3.0, 1.0, 0.0)  # type: ignore[return-value]

    @var
    def inverse(self, t: Int) -> Factor:
        return self.low(2) ** where(self.mp.k == 2, -0.5, 1.0)


class RatesByK(Product):
    """The same in the functions that raise to a fractional power: C's pow gives a spot rate of -1,
    and a monthly rate and probability of plus and minus infinity."""

    model_point = SIMPLE_SCHEMA

    def low(self, k: int) -> Factor:
        return log(where(self.mp.k == k, 0.0, 2.0))

    @var
    def r(self, t: Int) -> Rate[Annual]:
        return 0.1  # type: ignore[return-value]

    @var
    def q(self, t: Int) -> Prob[Annual]:
        return 0.1  # type: ignore[return-value]

    @var
    def spot(self, t: Int) -> Rate[Annual]:
        return ann_spot(self.low(0), 24)

    @var
    def monthly(self, t: Int) -> Rate[Monthly]:
        return minimum(to_monthly(self.r(t) * self.low(1)), 5.0)

    @var
    def below(self, t: Int) -> Factor:
        q = to_monthly_prob(self.q(t) * -self.low(2))
        return where(q < 0.0, 1.0, 0.0)  # type: ignore[return-value]


class SteppedLow(Product):
    """The same of two plain numbers in a recursion, at t = 1."""

    model_point = SIMPLE_SCHEMA

    @var(init=0.0)
    def x(self, t: Int) -> Factor:
        return self.x(t - 1) + minimum(log(1.0 * (t - 1)) ** 0.5, 5.0)  # type: ignore[operator]


class SteppedSpot(Product):
    """And in ``ann_spot``."""

    model_point = SIMPLE_SCHEMA

    @var(init=0.0)
    def x(self, t: Int) -> Rate[Annual]:
        return where(t > 1, self.x(t - 1), ann_spot(log(1.0 * (t - 1)), 24))  # type: ignore[operator]


class SteppedNan(Product):
    """Two plain numbers in a recursion, where Python's power is a complex number."""

    model_point = SIMPLE_SCHEMA

    @var(init=0.0)
    def x(self, t: Int) -> Factor:
        root = (1.0 * (t - 3)) ** 0.5  # type: ignore[operator]
        return self.x(t - 1) + where(root < 9.0, 1.0, 0.0)


class SteppedRoot(Product):
    """The same power stored: the NumPy backend kept the real part of the complex number."""

    model_point = SIMPLE_SCHEMA

    @var(init=0.0)
    def x(self, t: Int) -> Factor:
        return self.x(t - 1) * 0.0 + minimum((1.0 * (t - 3)) ** 0.5, 1.5)  # type: ignore[operator]


NANS: list[tuple[type[Product], tuple[int, ...], str, str]] = [
    (
        NanByK,
        (0, 9),
        "logged",
        "logged compares a NaN in (log(where((mp.k == 0), -1.0, 1.0)) < 0.5); policies S00",
    ),
    (
        NanByK,
        (9, 1),
        "rooted",
        "rooted compares a NaN in ((where((mp.k == 1), -1.0, 1.0) ** 0.5) >= 0.0); policies S01",
    ),
    (
        NanByK,
        (2, 9),
        "cancelled",
        "cancelled compares a NaN in ((exp((-1000.0 * where((mp.k == 2), -1.0, 1.0))) - "
        "exp((-1000.0 * where((mp.k == 2), -1.0, 1.0)))) == 0.0); policies S00",
    ),
    (
        NanByK,
        (9, 3),
        "unequal",
        "unequal compares a NaN in ((1.0 * mp.k) != sqrt(where((mp.k == 3), -1.0, 1.0))); "
        "policies S01",
    ),
    (
        BothByK,
        (0, 2),
        "x",
        "x divides by zero in (1.0 / mp.k) or compares a NaN in "
        "(log((1.0 * (mp.k - 1))) < 9.0); policies S00",
    ),
    (
        RootByK,
        (0, 9),
        "halved",
        "halved is not finite (NaN or infinity) at some month; policies S00",
    ),
    (
        RootByK,
        (9, 1),
        "raised",
        "raised compares a NaN in ((log(where((mp.k == 1), 0.0, 2.0)) ** 0.7) > 3.0); policies S01",
    ),
    (
        RootByK,
        (2, 9),
        "inverse",
        "inverse is not finite (NaN or infinity) at some month; policies S00",
    ),
    *[
        (RatesByK, ks, name, f"{name} is not finite (NaN or infinity) at some month; policies S00")
        for ks, name in (((0, 9), "spot"), ((1, 9), "monthly"))
    ],
    (
        RatesByK,
        (2, 9),
        "below",
        "below compares a NaN in (to_monthly_prob((q(t) * (-log(where((mp.k == 2), 0.0, 2.0)))))"
        " < 0.0); policies S00",
    ),
    *[
        (model, (1, 1), "x", "x is not finite (NaN or infinity) at some month; policies S00, S01")
        for model in (SteppedLow, SteppedSpot)
    ],
    (SteppedNan, (1, 1), "x", "x compares a NaN in (((1.0 * (t - 3)) ** 0.5) < 9.0)"),
    (
        SteppedRoot,
        (1, 1),
        "x",
        "x is not finite (NaN or infinity) at some month; policies S00, S01",
    ),
]
"""As :data:`ZERO_DIVISORS`, for a NaN that no division gives."""
