# pyright: basic
"""The NumPy reference backend: closed forms, domains, reruns, run directories, scenarios and
the run-time checks."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halley import (
    BuildError,
    Column,
    Count,
    Factor,
    Int,
    LoadError,
    Money,
    Monthly,
    Prob,
    Product,
    RunError,
    RunResult,
    RunSettings,
    Static,
    Table,
    at,
    build,
    load_run,
    run,
    var,
)
from halley.authoring import exp
from halley.products.term_assurance import VALUATION_DATE, TermAssurance
from halley.runtime import recompute, within
from halley.runtime.run import backend_identity
from models import (
    NANS,
    POWER_DEN,
    SHARES,
    SIMPLE_SCHEMA,
    VAL,
    ZERO_DIVISORS,
    Attached,
    Expensed,
    Flows,
    Growth,
    Guarded,
    HalfFees,
    Indexed,
    Infinite,
    IntPowers,
    Inverted,
    Margin,
    Powered,
    Regions,
    closed_form_expensed,
    closed_form_growth,
    int_powers_expected,
    k_points,
    margin_table,
    powered_model_points,
    region_points,
    run_growth,
    scenario_file,
    simple_model_points,
)


def test_growth_matches_closed_forms(tmp_path: Path) -> None:
    res = run_growth(tmp_path)
    assert (res.H, res.n_policies, res.n_scenarios) == (12, 3, 1)
    for i, pid in enumerate(res.ids):
        x0, prem = 1.0 + i, 10.0 * (i + 1)
        want = closed_form_growth(x0, prem, 12)
        np.testing.assert_allclose(res.lane("x", pid), want["x"], rtol=1e-12, atol=0)
        assert res.lane("cf", pid)[0] == 0.0  # a month quantity is stored as 0 at t = 0
        np.testing.assert_allclose(res.lane("cf", pid)[1:], want["cf"][1:], rtol=1e-12)
        np.testing.assert_allclose(res.lane("r", pid), want["r"], rtol=1e-12)
        assert res.lane("r0", pid)[0] == res.lane("r", pid)[0]
        assert res.lane("total", pid)[0] == pytest.approx(want["cf"][1:].sum(), rel=1e-12)
        assert res.lane("cf_at_k", pid)[0] == res.lane("cf", pid)[2 + i]
        np.testing.assert_allclose(
            res.lane("ratio", pid)[1:], (want["r"] / want["x"])[1:], rtol=1e-12
        )
    masked = res.var("masked")[:, 0, 0]
    assert list(masked[:5]) == [0.0, 0.0, 0.0, 1.0, 0.5]


def test_domains_follow_the_demand_rule() -> None:
    g = build(Growth).graph
    starts = {name: v.start for name, v in g.variables.items()}
    assert starts == {
        "x": 0,  # init
        "cf": 1,  # reads x(t-1): a month quantity
        "r": 0,  # terminal
        "ratio": 1,
        "masked": 1,
        "total": 0,  # no time dimension
        "r0": 0,
        "cf_at_k": 0,
    }


def test_rerun_is_bit_identical_d19(tmp_path: Path) -> None:
    a = run_growth(tmp_path / "a")
    b = run_growth(tmp_path / "b")
    assert a.run_id == b.run_id
    for name in a.arrays:
        assert np.array_equal(a.arrays[name], b.arrays[name]), name
    strip = {"created_at"}
    assert {k: v for k, v in a.manifest.items() if k not in strip} == {
        k: v for k, v in b.manifest.items() if k not in strip
    }


def test_batches_do_not_change_results(tmp_path: Path) -> None:
    whole = run_growth(tmp_path / "whole")
    single = run_growth(tmp_path / "single", batch_size=1)
    for name in whole.arrays:
        assert within(single.var(name), whole.var(name), 1.0).all(), name


def _power_offset(k: int, lo: int, horizon: int = 12) -> int:
    """The first offset ``j >= lo`` for which a month value ``(t + j) / POWER_DEN``, t in
    ``1..horizon``, raised to ``k`` differs in the last place between NumPy's fast path and
    libm's pow; skips when this libm offers none."""
    for j in range(lo, lo + 200_000):
        for t in range(1, horizon + 1):
            x = (t + j) / POWER_DEN
            if (np.array([x]) ** float(k)).item() != x ** float(k):
                return j
    pytest.skip(f"this libm's pow(x, {k}) equals NumPy's fast path on every probed month value")


def test_a_non_literal_exponent_agrees_across_batchings_d5(tmp_path: Path) -> None:
    """``x(t) ** self.mp.k`` with k = -1 and 2, outside a recursive component and inside one.
    NumPy decides its fast path for an array exponent from the shapes of the batch (see
    ``value_kind``), so a batch of one policy and a batch of three may differ in the last place.
    Each of those policies has a month value on which the fast path and libm's pow differ, so
    the comparison is not vacuous. The rule is the annuity specification's: reruns of the same
    batching are bit-identical (D19), another batching agrees within 1e-12 relative (D5)."""
    ks = [-1, 2, 3]
    js = [_power_offset(-1, 60_000), _power_offset(2, 70_000), 80_000]
    compiled = build(Powered)
    assert "(V_x[1:H+1] ** M_k)" in compiled.source
    assert "(V_x[t] ** m_k)" in compiled.source
    runs: dict[tuple[int, int], Any] = {}
    for batch_size in (1, 3):
        for rerun in (0, 1):
            runs[batch_size, rerun] = run(
                compiled,
                model_points=powered_model_points(js, ks),
                settings=RunSettings(valuation_date=VAL, batch_size=batch_size),
                run_dir=tmp_path / f"batch-{batch_size}-{rerun}",
            )
    for batch_size in (1, 3):
        a, b = runs[batch_size, 0], runs[batch_size, 1]
        assert a.run_id == b.run_id
        assert a.manifest["outputs"]["monthly_sha256"] == b.manifest["outputs"]["monthly_sha256"]
        for name in a.arrays:
            assert np.array_equal(a.arrays[name], b.arrays[name]), (batch_size, name)
    one, three = runs[1, 0], runs[3, 0]
    assert set(one.arrays) == {"x", "whole", "acc", "term"}
    for name in one.arrays:
        np.testing.assert_allclose(one.var(name), three.var(name), rtol=1e-12, atol=0, err_msg=name)
    # the batch of three takes libm's pow for the array exponent, and so does the interpreter:
    # mirroring the fast path for an array exponent would break the agreement on K0 and K1
    for pid in ("K0", "K1"):
        for name in ("whole", "term"):
            lane = three.lane(name, pid)
            for t in range(1, three.H + 1):
                assert recompute(three, pid, name, t) == lane[t], (pid, name, t)


def test_run_directory_holds_inputs_code_outputs_and_manifest(tmp_path: Path) -> None:
    res = run_growth(tmp_path)
    d = res.run_dir
    for rel in (
        "manifest.json",
        "generated/numpy_backend.py",
        "inputs/model_points.parquet",
        "outputs/monthly.parquet",
        "outputs/scalars.parquet",
        "invariants.json",
    ):
        assert (d / rel).exists(), rel
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["output_schema"] == 1
    assert manifest["backend"]["name"] == "numpy"
    assert manifest["ir_sha256"] == res.compiled.ir_hash  # type: ignore[union-attr]
    copied = hashlib.sha256((d / "inputs/model_points.parquet").read_bytes()).hexdigest()
    assert manifest["inputs"]["model_points"]["sha256"] == copied
    assert manifest["inputs"]["model_points"]["path"] is None  # given in memory
    assert manifest["inputs"]["model_points"]["metadata"] == {}
    assert manifest["dimensions"] == {"policies": 3, "scenarios": 1, "months": 13, "horizon": 12}
    assert manifest["outputs"]["kind"] == "projection"
    assert manifest["outputs"]["id_field"] == "policy_id"
    assert manifest["outputs"]["variables"]["x"] == {
        "time": True,
        "unit": "Count",
        "start": 0,
        "role": "in_force",
    }
    assert manifest["outputs"]["variables"]["cf"]["start"] == 1
    for name in ("monthly", "scalars"):
        digest = hashlib.sha256((d / f"outputs/{name}.parquet").read_bytes()).hexdigest()
        assert manifest["outputs"][f"{name}_sha256"] == digest
    assert "def run_batch(inp, H):" in (d / "generated/numpy_backend.py").read_text()
    back = load_run(d)
    assert back.run_id == res.run_id
    assert list(back.ids) == list(res.ids)
    for name in res.arrays:
        assert np.array_equal(back.var(name), res.var(name)), name
    with pytest.raises(LoadError, match="already holds a run"):
        run_growth(tmp_path)


def test_scenarios_broadcast_and_need_history(tmp_path: Path) -> None:
    compiled = build(Indexed)
    horizon = 12
    df = scenario_file("df", 0, horizon, 2, lambda s, u: (0.99 if s == 0 else 0.98) ** u)
    cpi = scenario_file("cpi", -3, horizon, 2, lambda s, u: 100.0 * (1.002 + 0.001 * s) ** u)
    res = run(
        compiled,
        model_points=simple_model_points(rem_m=horizon),
        scenarios={"df": df, "cpi": cpi},
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "indexed",
    )
    assert res.n_scenarios == 2
    assert res.var("v").shape == (horizon + 1, 3, 2)
    assert res.arrays["v"].shape == (horizon + 1, 1, 2)  # no policy dimension
    assert res.arrays["pay"].shape == (horizon + 1, 3, 2)
    for s, g in ((0, 1.002), (1, 1.003)):
        esc = res.var("esc")[1:, 0, s]
        np.testing.assert_allclose(esc, [g ** (t - 3) for t in range(1, horizon + 1)], rtol=1e-12)
        v = res.var("v")[1:, 0, s]
        np.testing.assert_allclose(v, [0.99 if s == 0 else 0.98] * horizon, rtol=1e-12)
        ann = res.var("ann_pp")[:, 1, s]
        assert ann[0] == 20.0
        np.testing.assert_allclose(ann[1:], 20.0 * np.cumprod(esc), rtol=1e-12)
    short = scenario_file("cpi", -1, horizon, 2, lambda s, u: 100.0)
    with pytest.raises(LoadError, match="reads months -2 to 9 but the file covers -1 to 12"):
        run(
            compiled,
            model_points=simple_model_points(rem_m=horizon),
            scenarios={"df": df, "cpi": short},
            settings=RunSettings(valuation_date=VAL),
            run_dir=tmp_path / "short",
        )
    uneven = scenario_file("df", 0, horizon, 3, lambda s, u: 1.0)
    with pytest.raises(LoadError, match="disagree on the number of scenarios"):
        run(
            compiled,
            model_points=simple_model_points(rem_m=horizon),
            scenarios={"df": uneven, "cpi": cpi},
            settings=RunSettings(valuation_date=VAL),
            run_dir=tmp_path / "uneven",
        )


def test_probability_range_is_checked_at_run_time(tmp_path: Path) -> None:
    class BadProb(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def q(self, t: Int) -> Prob[Monthly]:
            return -0.5 + 0.0  # type: ignore[return-value]

        @var
        def x(self, t: Int) -> Count:
            return self.mp.pols_if_init * self.q(t)

    with pytest.raises(RunError, match="q is a probability") as info:
        run(
            build(BadProb),
            model_points=simple_model_points(),
            settings=RunSettings(valuation_date=VAL),
            run_dir=tmp_path / "prob",
        )
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("BadProb.q")


def test_lookup_keys_outside_a_table_fail_naming_the_policies(
    reference_sources: dict[str, Any], tmp_path: Path
) -> None:
    class Old(TermAssurance):
        @var
        def age(self, t: Int) -> Int:
            return self.mp.age_at_entry + self.dur_y(t) + 100

    with pytest.raises(RunError, match=r"key age of table mort_table .* P01") as info:
        run(
            build(Old),
            model_points=reference_sources["model_points"],
            tables=reference_sources["tables"],
            settings=RunSettings(valuation_date=VALUATION_DATE),
            run_dir=tmp_path / "old",
        )
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("q_ann")


def test_non_finite_results_fail(tmp_path: Path) -> None:
    class Inf(Product):
        model_point = SIMPLE_SCHEMA

        @var
        def x(self, t: Int) -> Factor:
            return exp(1000.0 * self.mp.k)

    with pytest.raises(RunError, match="x is not finite"):
        run(
            build(Inf),
            model_points=simple_model_points(),
            settings=RunSettings(valuation_date=VAL),
            run_dir=tmp_path / "inf",
        )


def test_fixed_month_outside_the_horizon_fails(tmp_path: Path) -> None:
    class Late(Growth):
        @var
        def late(self) -> Money:
            return at(self.cf, 50)

    with pytest.raises(RunError, match=r"at\(cf, 50\) is outside the domain of cf, months 1..12"):
        run(
            build(Late),
            model_points=simple_model_points(),
            settings=RunSettings(valuation_date=VAL),
            run_dir=tmp_path / "late",
        )


def test_enum_fields_are_compared_by_value(tmp_path: Path) -> None:
    """``==`` and ``!=`` of two enum fields compare their values, not each value's position in
    its own field's list, in whole mode, in a recursion and between the fields of a
    ``where()``. The interpreter compares strings, and agrees."""
    compiled = build(Regions)
    res = run(
        compiled,
        model_points=region_points(),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "regions",
    )
    want = {  # R0 to R3
        "at_home": [[1.0], [1.0], [0.0], [0.0]],
        "away": [[0.0], [0.0], [1.0], [1.0]],
        "same_list": [[1.0], [0.0], [0.0], [1.0]],
        # the home's region against the garage's to month 2, the branch's after
        "moved": [[0.0, 1.0, 1.0, 0.0, 0.0]] * 2 + [[0.0, 0.0, 0.0, 1.0, 1.0], [0.0] * 5],
        "months_away": [[0.0] * 5] * 2 + [[0.0, 1.0, 2.0, 3.0, 4.0]] * 2,
    }
    for name, lanes in want.items():
        for pid, lane in zip(res.ids, lanes, strict=True):
            assert res.lane(name, pid).tolist() == lane, (name, pid)
            again = [recompute(res, pid, name, t) for t in range(len(lane))]
            assert again == lane, (name, pid)
    assert "(M_home == M_mail)" in compiled.source  # one list, one order: as they are stored


def test_the_two_sums_of_a_flow_another_variable_reads(tmp_path: Path) -> None:
    """A flow of 10, 40 and 90 a month over six months: 7 of them from t = 0, 6 from t = 1."""
    res = run(
        build(Flows),
        model_points=simple_model_points(rem_m=6),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "flows",
    )
    assert [res.lane("from_0", p)[0] for p in res.ids] == [70.0, 280.0, 630.0]
    assert [res.lane("from_1", p)[0] for p in res.ids] == [60.0, 240.0, 540.0]


def test_variables_attached_in_a_loop_are_variables_of_their_own(tmp_path: Path) -> None:
    """1%, 2% and 4% of 10, 40 and 90: 7% in all."""
    res = run(
        build(Attached),
        model_points=simple_model_points(),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "attached",
    )
    for pid, amount in zip(res.ids, (10.0, 40.0, 90.0), strict=True):
        for name, share in SHARES.items():
            assert res.lane(name, pid).tolist() == [0.0] + [amount * share] * 12, (name, pid)
        assert res.lane("total", pid)[1:] == pytest.approx([amount * 0.07] * 12)


def test_a_parents_formula_under_another_name(tmp_path: Path) -> None:
    """An override reads the parent's formula from a variable of another name. The formula reads
    the variables of the model that has it, so ``fund_base`` starts each month from this model's
    ``fund``."""
    res = run(
        build(HalfFees),
        model_points=simple_model_points(1, rem_m=3),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "half",
    )
    want = {
        "fee_base": [0.0, 10.0, 10.0, 10.0],
        "fee": [0.0, 5.0, 5.0, 5.0],
        "change": [0.0, -5.0, -5.0, -5.0],
        "fund_base": [100.0, 105.0, 162.5, 248.75],
        "fund": [100.0, 157.5, 243.75, 373.125],
    }
    assert {name: res.lane(name, "S00").tolist() for name in want} == want


@pytest.mark.parametrize(
    ("model", "ks", "variable", "message"),
    ZERO_DIVISORS,
    ids=[f"{case[0].__name__}.{case[2]}" for case in ZERO_DIVISORS],
)
def test_a_division_by_zero_stops_the_run(
    model: type[Product], ks: tuple[int, ...], variable: str, message: str, tmp_path: Path
) -> None:
    """``//`` and ``%`` by zero give 0 in NumPy, which nothing after them can tell from a right
    0, and ``/`` and zero to a negative power an infinity, which a comparison or ``minimum()``
    hides: the run stops with the variable, the division and the policies, of the first month
    that fails inside a recursion. A divisor without a lane axis names no policies there."""
    assert_stops(model, ks, variable, message, tmp_path)


@pytest.mark.parametrize(
    ("model", "ks", "variable", "message"),
    NANS,
    ids=[f"{case[0].__name__}.{case[2]}" for case in NANS],
)
def test_a_nan_stops_the_run(
    model: type[Product], ks: tuple[int, ...], variable: str, message: str, tmp_path: Path
) -> None:
    """A comparison with a NaN is false whatever it asks, and nothing after it can tell: the run
    stops at the comparison. A NaN that no comparison reads is stopped where it is stored."""
    assert_stops(model, ks, variable, message, tmp_path)


def assert_stops(
    model: type[Product], ks: tuple[int, ...], variable: str, message: str, tmp_path: Path
) -> None:
    with pytest.raises(RunError) as info:
        run(
            build(model),
            model_points=k_points(*ks),
            settings=RunSettings(valuation_date=VAL),
            run_dir=tmp_path / "run",
        )
    assert info.value.message == message
    assert info.value.loc is not None
    assert info.value.loc.function == f"{model.__qualname__}.{variable}"


def test_a_division_by_zero_that_is_discarded_does_not_count(tmp_path: Path) -> None:
    """k = 0, 2 and 3 over six months, and a division by ``t - 2`` from month 3."""
    res = run(
        build(Guarded),
        model_points=k_points(0, 2, 3),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "guarded",
    )
    want = {
        "phase": [[0, -1, -1, -1, -1, -1, -1], [0, 1, 0, 1, 0, 1, 0], [0, 1, 2, 0, 1, 2, 0]],
        "due": [[0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0, 1]],
        "free": [[0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 1]],
        "shares": [[0, 0, 0, 12, 18, 22, 25]] * 3,
        "each": [[0] * 7, [0] + [10] * 6, [0] + [10] * 6],
        "dear": [[0] * 7, [0] + [1] * 6, [0] * 7],
        "cheap": [[0] + [1] * 6, [0] * 7, [0] + [1] * 6],
        "paid": [[0, 0, 0, 12, 18, 22, 25]] * 3,
        "spot": [[0, 0, 0, 4095, 63, 15, 7]] * 3,
        "spot_once": [[0, 0, 0, 0, -0.875, -0.875, -0.875]] * 3,
        "inverse": [[0] * 7, [0] + [1 / 2] * 6, [0] + [1 / 3] * 6],
        "halved": [[0, 0, 0, 0, 0, 0.5, 0.25]] * 3,
        "huge": [[0, 1, 2, 3, 4, 5, 6]] * 3,
        "rooted": [[0, 0, 0, 0, 0, 0, 1]] * 3,
        "settled": [[0] * 7, [0] + [1] * 6, [0] * 7],
        "nested": [[0] + [3] * 6, [0] + [2] * 6, [0] + [1] * 6],
        "asked": [[0] + [-1] * 6, [0] + [1] * 6, [0] + [1] * 6],
        "missing": [[0] + [-1] * 6, [0] + [1] * 6, [0] + [1] * 6],
    }
    for name, lanes in want.items():
        for pid, lane in zip(res.ids, lanes, strict=True):
            assert res.lane(name, pid).tolist() == lane, (name, pid)
            assert [recompute(res, pid, name, t) for t in range(7)] == lane, (name, pid)


def test_an_infinity_counts_as_the_number_it_stands_for(tmp_path: Path) -> None:
    """``log(0.0)`` and a result too large for a float give an infinity, which compares with an
    ordinary number, caps and divides as they would, so the run goes on and is right."""
    res = run(
        build(Infinite),
        model_points=k_points(0, 1),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "infinite",
    )
    want = {
        "lapsed": (0.5, 0.0),
        "force": (5.0, 0.0),
        "above": (0.0, 1.0),
        "capped": (0.0, 9.0),
        "squared": (9.0, 0.0),
    }
    for name, values in want.items():
        for pid, value in zip(res.ids, values, strict=True):
            assert res.lane(name, pid)[1:].tolist() == [value] * 6, (name, pid)
    survival = [math.exp(-((t / 12) ** 1.5)) for t in range(7)]
    assert res.lane("survival", "S00").tolist() == pytest.approx(survival, rel=1e-14)
    for pid in res.ids:
        for name in (*want, "survival"):
            for t in range(7):
                assert recompute(res, pid, name, t) == res.lane(name, pid)[t], (name, pid, t)


def test_a_table_named_path_stays_in_the_run_identity(tmp_path: Path) -> None:
    """The run identity drops each input's own ``path`` string and nothing else (D21: a run is
    addressed by what it read): a table named ``path`` keeps its hash in the identity, so
    different bytes give different run ids and the same bytes at two paths give one."""
    share = Table("path", keys=(), columns=(Column("share", "Factor", ge=0, le=1),))

    class Pathed(Growth):
        assumption_tables = (share,)

        @var
        def shared(self) -> Money:
            return self.total() * self.tables.path.share

    compiled = build(Pathed)

    def go(name: str, value: float, where: str = "a") -> Any:
        d = tmp_path / where
        d.mkdir(exist_ok=True)
        pq.write_table(pa.table({"share": pa.array([value], pa.float64())}), d / f"{name}.parquet")
        return run(
            compiled,
            model_points=simple_model_points(),
            tables={"path": d / f"{name}.parquet"},
            settings=RunSettings(valuation_date=VAL),
            run_dir=tmp_path / f"run-{name}-{where}",
        )

    half, seventy = go("half", 0.5), go("seventy", 0.7)
    assert half.run_id != seventy.run_id
    assert (
        half.manifest["inputs"]["tables"]["path"]["sha256"]
        != seventy.manifest["inputs"]["tables"]["path"]["sha256"]
    )
    moved = go("half", 0.5, where="b")
    assert moved.run_id == half.run_id
    assert (
        moved.manifest["inputs"]["tables"]["path"]["path"]
        != half.manifest["inputs"]["tables"]["path"]["path"]
    )


def test_run_constants_come_from_the_valuation_date_and_horizon(tmp_path: Path) -> None:
    class Dated(Growth):
        @var
        def cal_year(self, t: Int) -> Int:
            return (self.run.m_val + t) // 12

        @var
        def m_val(self) -> Int:
            return self.run.m_val

        @var
        def months(self) -> Int:
            return self.run.horizon

    compiled = build(Dated)
    assert "R_m_val = inp['run.m_val']" in compiled.source
    assert "R_horizon = H" in compiled.source
    assert "V_cal_year[1:H+1] = ((R_m_val + _t[1:H+1]) // 12)" in compiled.source
    res = run(
        compiled,
        model_points=simple_model_points(),
        settings=RunSettings(valuation_date=VAL),  # 2027-01-01
        run_dir=tmp_path / "dated",
    )
    assert res.arrays["m_val"].shape == (1, 1, 1)
    assert res.lane("m_val", "S00")[0] == 12 * 2027 + 1 - 1
    assert res.lane("months", "S00")[0] == 12
    assert list(res.lane("cal_year", "S00")[1:]) == [2027] * 11 + [2028]
    assert res.arrays["cal_year"].dtype == np.int64
    longer = run(
        compiled,
        model_points=simple_model_points(),
        settings=RunSettings(valuation_date=VAL.replace(month=11), horizon=20),
        run_dir=tmp_path / "longer",
    )
    assert longer.lane("m_val", "S00")[0] == 12 * 2027 + 11 - 1
    assert longer.lane("months", "S00")[0] == 20
    assert longer.run_id != res.run_id


def test_a_backward_component_of_two_members_steps_from_the_horizon(tmp_path: Path) -> None:
    """The annuity's {bel, inv_exp} (design section 4): the member without a terminal is
    evaluated at t = H before the loop, in same-period order after the terminal it reads, and
    both members then step back together with the existing start guards."""
    compiled = build(Expensed)
    source = compiled.source
    terminal = source.index("V_bel[H] = (M_pols_if_init * M_premium)")
    pre = source.index("V_inv_exp[H] = (V_ie_m[0] * V_bel[t])")
    loop = source.index("for t in range(H - 1, -1, -1):")
    assert terminal < pre < loop
    assert "t = H\n" in source[terminal:pre]
    assert (
        "V_bel[t] = ((V_cf[t+1] + (V_inv_exp[t+1] * V_v[t+1])) + (V_v[t+1] * V_bel[t+1]))"
        in source[loop:]
    )
    assert "if t >= 1:\n                V_inv_exp[t] = (V_ie_m[0] * V_bel[t])" in source[loop:]
    res = run(
        compiled,
        model_points=simple_model_points(),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "expensed",
    )
    for i, pid in enumerate(res.ids):
        want = closed_form_expensed(1.0 + i, 10.0 * (i + 1), res.H)
        bel, inv_exp, cf = res.lane("bel", pid), res.lane("inv_exp", pid), res.lane("cf", pid)
        ie, v = res.lane("ie_m", pid)[0], res.lane("v", pid)[res.H]
        np.testing.assert_allclose(bel, want["bel"], rtol=1e-12, atol=0)
        np.testing.assert_allclose(inv_exp, want["inv_exp"], rtol=1e-12, atol=0)
        assert bel[res.H] == (1.0 + i) * (10.0 * (i + 1))  # the terminal: a year's premium
        assert inv_exp[res.H] == ie * bel[res.H] != 0.0  # the formula at H, on the terminal
        # the pre-loop value feeds the last step; had it not run, bel(H-1) would be cf + v bel
        assert bel[res.H - 1] == (cf[res.H] + inv_exp[res.H] * v) + v * bel[res.H]
        assert bel[res.H - 1] != cf[res.H] + v * bel[res.H]
        assert inv_exp[0] == 0.0  # a month quantity
        assert inv_exp[1] == ie * bel[1]
        for name in ("bel", "inv_exp"):
            for t in range(res.H + 1):
                assert recompute(res, pid, name, t) == res.lane(name, pid)[t], (name, t)


def test_boundary_values_from_variables_are_computed_before_the_recursion(
    tmp_path: Path,
) -> None:
    """``csm`` starts at the scalar ``csm_0`` and ``lc`` at ``at(fcf, 0)`` (design section 5):
    the generated code assigns both inits after the variables they read and before the loops."""
    compiled = build(Margin)
    source = compiled.source
    fcf_loop = source.index("for t in range(H - 1, -1, -1):")
    csm_0 = source.index("V_csm_0[...] = ((V_premium_total - _at(V_fcf, 0, H, 0, 'fcf', 'csm_0'")
    csm_init = source.index("V_csm[0] = V_csm_0")
    lc_init = source.index("V_lc[0] = _at(V_fcf, 0, H, 0, 'fcf', 'lc', 'Margin.<lambda>")
    assert fcf_loop < csm_0 < csm_init
    assert fcf_loop < lc_init
    res = run(
        compiled,
        model_points=simple_model_points(),
        tables={"margin": margin_table(0.5)},
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "margin",
    )
    for i, pid in enumerate(res.ids):
        fcf0 = res.lane("fcf", pid)[0]
        want_csm_0 = ((1.0 + i) * (10.0 * (i + 1)) - fcf0) * 0.5
        assert res.lane("csm_0", pid)[0] == want_csm_0
        assert res.lane("csm", pid)[0] == want_csm_0
        assert res.lane("csm", pid)[1] == want_csm_0 * 0.95
        assert res.lane("lc", pid)[0] == fcf0
        assert res.lane("lc", pid)[1] == fcf0 * 0.9
        assert recompute(res, pid, "csm", 0) == want_csm_0
        assert recompute(res, pid, "lc", 0) == fcf0
    assert res.arrays["csm_0"].shape == (1, 3, 1)


def test_the_interpreter_agrees_with_the_generated_code(tmp_path: Path) -> None:
    res = run_growth(tmp_path)
    for pid in res.ids:
        for name in ("x", "cf", "r", "ratio", "masked"):
            for t in (0, 1, 5, 11, 12):
                assert recompute(res, pid, name, t) == res.lane(name, pid)[t], (pid, name, t)
        for name in ("total", "r0", "cf_at_k"):
            assert recompute(res, pid, name, 0) == res.lane(name, pid)[0], (pid, name)


def test_not_is_logical_whatever_the_generated_code_holds(tmp_path: Path) -> None:
    """``~`` of a Bool is logical not: inside a recursion ``t > 9`` and ``self.run.horizon <
    t`` are Python bools, as is ``self.run.horizon > 5`` in a variable without a time
    dimension, and Python's ``~True`` is -2, which ``where`` takes as true. The interpreter
    agrees with every stored value."""
    res = run(
        build(Inverted),
        model_points=simple_model_points(),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "run",
    )
    early = [0.0] + [1.0 if t <= 9 else 0.0 for t in range(1, 13)]  # 0.0 at t = 0: the init
    assert list(res.lane("stepped", "S00")) == early  # and a domain from t = 1
    assert list(res.lane("whole", "S00")) == early
    assert res.lane("short", "S00")[0] == 0.0
    for pid in res.ids:
        for t in range(13):
            for name in ("stepped", "whole"):
                assert recompute(res, pid, name, t) == res.lane(name, pid)[t], (pid, name, t)
        assert recompute(res, pid, "short", 0) == res.lane("short", pid)[0]


def test_an_integer_literal_to_an_int_power_is_a_float_power(tmp_path: Path) -> None:
    """``2 ** t`` is a Factor, raised as a float: NumPy's int64 power wrapped past 2**63
    (``2 ** 63`` was -9.2e18 and ``2 ** 64`` 0.0 over the month column) and refused a negative
    exponent, and ``-2 ** t``, as the generated code spelled ``(-2) ** t``, was ``-(2 ** t)``.
    ``where(c, 3, 2) ** 70`` wrapped in the same way. Whole mode, a recursion, a base of literals
    and a variable without a time dimension; the interpreter agrees with every stored value."""
    res = run(
        build(IntPowers),
        model_points=simple_model_points(rem_m=70),
        settings=RunSettings(valuation_date=VAL),
        run_dir=tmp_path / "run",
    )
    graph = res.graph
    assert graph is not None
    names = ("whole", "stepped", "halves", "signs", "chosen", "chosen_stepped")
    names += ("fixed", "fixed_stepped", "fixed_inverse")
    for pid in res.ids:
        for name in names:
            lane = res.lane(name, pid)
            for t in range(graph.variables[name].formula_range[0], 71):
                assert lane[t] == pytest.approx(int_powers_expected(name, t), rel=1e-15)
                assert recompute(res, pid, name, t) == lane[t], (pid, name, t)
        assert res.lane("scalar", pid)[0] == 2.0**70 == recompute(res, pid, "scalar", 0)
    assert res.lane("whole", "S00")[63:65].tolist() == [2.0**63, 2.0**64]
    assert res.lane("signs", "S00")[63] == -(2.0**63)


def test_outputs_can_be_restricted_at_run_time(tmp_path: Path) -> None:
    res = run_growth(tmp_path, outputs=("r", "total"))
    assert set(res.manifest["outputs"]["variables"]) == {"r", "total"}
    back = load_run(res.run_dir)
    assert set(back.arrays) == {"r", "total"}
    assert set(res.arrays) > {"r", "total"}  # the session keeps every variable for explain


class Ahead(Growth):
    """``at(x, t + 1)`` reaches month H + 1 at t = H for every policy: the failing mask has a
    month axis and no policy axis."""

    @var
    def ahead(self, t: Int) -> Count:
        return at(self.x, t + 1)


def test_an_at_that_fails_for_every_lane_names_every_lane(tmp_path: Path) -> None:
    """The message names the failing policies at every batch size, not only in a batch of one,
    where the mask's single lane happened to match the batch."""
    compiled = build(Ahead)
    for batch_size, named in ((1, "S00"), (2, "S00, S01"), (3, "S00, S01, S02")):
        with pytest.raises(
            RunError,
            match=rf"at\(x, \.\.\.\) reads a month outside the domain of x, months 0\.\.12; "
            rf"policies {named}\n  at Ahead\.ahead",
        ):
            run(
                compiled,
                model_points=simple_model_points(),
                settings=RunSettings(valuation_date=VAL, batch_size=batch_size),
                run_dir=tmp_path / f"ahead-{batch_size}",
            )


# ------------------------------------------------------------------------------ backends

PINNED_RUN_ID = "e3424e4c0b6f252f"
"""The reference case's run id (the ``term_run`` fixture) on NumPy 2.5.4, recorded before
backends could be chosen (M6 D1)."""


def test_the_numpy_backends_run_ids_do_not_move(term_run: RunResult) -> None:
    """A NumPy run's identity names the backend and the NumPy version, as before the Numba
    backend existed, so run ids made before it stay valid; the reference case's id is pinned
    at the NumPy version it was recorded with."""
    backend = term_run.manifest["backend"]
    assert backend["name"] == "numpy"
    assert backend_identity("numpy", backend) == {"name": "numpy", "numpy": np.__version__}
    if np.__version__ != "2.5.4":
        pytest.skip(f"the pinned run id was recorded with NumPy 2.5.4, not {np.__version__}")
    assert term_run.run_id == PINNED_RUN_ID


def test_the_default_test_run_holds_the_numba_backend_to_this_one() -> None:
    """D16: every backend is tested against the NumPy one, so the default ``pytest`` run, the
    gate a change passes, selects the Numba backend's differentials; ``-m "not numba"`` leaves
    them out only when asked."""
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    options = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["pytest"]
    assert "numba" not in options["ini_options"]["addopts"]
    assert any(m.startswith("numba:") for m in options["ini_options"]["markers"])


def test_an_unknown_backend_is_a_build_error() -> None:
    with pytest.raises(
        BuildError, match=r"^there is no backend 'jax'; the backends are: numba, numpy$"
    ):
        build(Growth, backend="jax")


def test_the_numba_backend_without_numba_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "numba", None)  # import numba now raises ImportError
    with pytest.raises(
        BuildError,
        match=r"^the Numba backend needs numba, which is not installed: "
        r"pip install halley\[numba\]$",
    ):
        build(Growth, backend="numba")


def test_a_build_time_parameter_may_not_be_named_backend() -> None:
    """``backend`` is build()'s own argument, so a ``Static`` of that name could never be set:
    a BuildError at the class, as a variable named like an accessor is."""

    class Switched(Growth):
        backend: Static[str] = "fast"

    with pytest.raises(
        BuildError,
        match=r"Switched\.backend is a build-time parameter, but backend is build\(\)'s own "
        r"argument",
    ) as info:
        build(Switched)
    assert info.value.loc is not None
    assert info.value.loc.function.endswith("Switched")
    assert Path(info.value.loc.file) == Path(__file__)
