"""Tests of the infrastructure sector (TRIPI v2.321 port)."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import prism
import pytest
import xarray as xr

from imagematerials.factory import ModelFactory, Sector
from imagematerials.infrastructure.ce import cascade_parameters, ce_cascade, ce_check_balance, ramp
from imagematerials.infrastructure.dsm import cohort_survival, period_survival, stock_driven, survival_table
from imagematerials.infrastructure.model import InfrastructureEndOfLife, InfrastructureStocks
from imagematerials.preprocessing import get_preprocessing_data

RAW = Path("data", "raw")
IMAGE = RAW / "image" / "SSP2_baseline"
CE = RAW / "circular_economy_scenarios"


def _simulate(sector, start, end):
    tl = prism.Timeline(start, end, 1)
    model = (ModelFactory([sector], tl).add(InfrastructureStocks, sector.name)
             .add(InfrastructureEndOfLife, sector.name).finish())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        model.simulate(tl)
    return model


# ------------------------------------------------------------------ survival and stock model
def test_period_survival_equals_cohort_survival_for_constant_parameters():
    years = list(range(2000, 2061))
    shape, scale = np.full(len(years), 2.5), np.full(len(years), 40.0)
    np.testing.assert_allclose(period_survival("weibull", shape, scale, years, 2025),
                               cohort_survival("weibull", shape, scale), rtol=1e-12, atol=1e-15)


def test_period_survival_extends_existing_cohorts():
    years = list(range(2000, 2061))
    mean = np.where(np.array(years) < 2025, 30.0, 45.0)
    per = survival_table("foldnorm", mean, 0.2 * mean, years, existing_stock_extension=True, t0=2025)
    coh = survival_table("foldnorm", mean, 0.2 * mean, years, existing_stock_extension=False)
    c = 0      # a cohort built in 2000 survives longer when the extension covers existing stock
    assert per[50, c] > coh[50, c]
    np.testing.assert_array_equal(per[:25, :25], coh[:25, :25])   # history unchanged


def _synthetic_sector(stock, sf, smoothing=1):
    years = list(range(2000, 2000 + stock.shape[0]))
    regions, types, mats = ["CAN", "USA"], ["road", "obsolete_road"], ["aggregate", "steel"]
    nT = len(years)
    st = xr.DataArray(stock, dims=("time", "Region", "Type"),
                      coords={"time": years, "Region": regions, "Type": types})
    surv = xr.DataArray(np.stack([sf, sf]), dims=("Type", "time", "Cohort"),
                        coords={"Type": types, "time": years, "Cohort": years})
    mi = xr.DataArray(np.ones((nT, 2, 2, 2)), dims=("Cohort", "Region", "Type", "material"),
                      coords={"Cohort": years, "Region": regions, "Type": types, "material": mats})
    zero = xr.zeros_like(st)
    settings = {"obsolete_of": {"road": "obsolete_road"}, "active_types": ["road"],
                "material_flow_smoothing": smoothing, "scenario": "test", "history_anchor": None,
                "unit_by_type": {"road": "km2", "obsolete_road": "km2"},
                "ce": {"collection": 0.99, "first_year": 2001, "reuse_target": None, "reuse_ramp": (2025, 2050),
                       "recycling_target": None, "recycling_ramp": (2025, 2050),
                       "rates": [{"material": "aggregate", "theta_BL": 0.0, "phi_BL": 0.078,
                                  "downcycle_route": "out_of_system", "value_class": "local"},
                                 {"material": "steel", "theta_BL": 0.0363, "phi_BL": 0.8258,
                                  "downcycle_route": "out_of_system", "value_class": "global"}]}}
    return Sector("infrastructure", {"stocks": st, "survival": surv, "material_intensities": mi,
                                     "permanent_aggregate_stock": zero, "permanent_aggregate_inflow": zero,
                                     "infrastructure_settings": settings})


def test_stock_model_equals_reference_with_negative_inflow_correction():
    road = np.concatenate([np.linspace(0, 100, 21), np.linspace(100, 40, 20)])   # rises, then falls fast
    obsolete = np.concatenate([np.zeros(21), np.linspace(0, 30, 20)])
    stock = np.stack([np.stack([road, obsolete], axis=-1), np.stack([road * 2, obsolete * 2], axis=-1)], axis=1)
    sf = cohort_survival("weibull", np.full(41, 2.0), np.full(41, 15.0))
    model = _simulate(_synthetic_sector(stock, sf), 2000, 2040)
    d = model.infrastructure
    for r, reg in enumerate(["CAN", "USA"]):
        for k, typ in enumerate(["road", "obsolete_road"]):
            s_c, o_c, i = stock_driven(stock[:, r, k], sf)
            np.testing.assert_allclose(d["inflow"].sel(Region=reg, Type=typ), i, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(d["stock"].sel(Region=reg, Type=typ), s_c.sum(axis=1), rtol=1e-10, atol=1e-10)
            gross = d["outflow"].sel(Region=reg, Type=typ) + d["to_obsolete"].sel(Region=reg, Type=typ)
            np.testing.assert_allclose(gross, o_c.sum(axis=1), rtol=1e-10, atol=1e-10)
    # the stock follows the falling target exactly (negative-inflow correction)
    np.testing.assert_allclose(d["stock"].sel(Region="CAN", Type="road"), road, rtol=1e-10, atol=1e-10)


# ------------------------------------------------------------------ end-of-life cascade
def test_cascade_rates_and_balance():
    rates = pd.DataFrame([{"material": "concrete", "theta_BL": 0.0, "phi_BL": 0.0, "downcycle_route": "aggregate",
                           "value_class": "local"},
                          {"material": "aggregate", "theta_BL": 0.0, "phi_BL": 0.078,
                           "downcycle_route": "out_of_system", "value_class": "local"},
                          {"material": "steel", "theta_BL": 0.0363, "phi_BL": 0.8258,
                           "downcycle_route": "out_of_system", "value_class": "global"}]).set_index("material")
    years = np.arange(2020, 2061)
    par = cascade_parameters(years, 3, rates, recycling_target={"concrete": 0.37}, recycling_ramp=(2025, 2050))
    np.testing.assert_allclose(par["concrete"]["recycling"][:, 0], 0.37 * ramp(years, 2025, 2050))
    np.testing.assert_allclose(par["steel"]["reuse"], 0.0363)          # no 'slow': reuse stays at baseline
    rng = np.random.default_rng(1)
    D = {m: rng.uniform(0, 1e9, (len(years), 3)) for m in rates.index}
    S = {m: rng.uniform(0, 1e9, (len(years), 3)) for m in rates.index}
    flows, _ = ce_cascade(D, S, par, mode="sequential")
    ce_check_balance(flows, par)
    # year by year (as the prism model runs) equals all years at once
    for t in (0, 20, 40):
        p1 = {m: {k: (v[t:t + 1] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in par[m].items()}
              for m in par}
        f1, _ = ce_cascade({m: D[m][t:t + 1] for m in D}, {m: S[m][t:t + 1] for m in S}, p1, mode="sequential")
        for lab in ("virgin", "recycled_local", "downcycled_in", "imported"):
            for m in D:
                np.testing.assert_allclose(f1[lab][m][0], flows[lab][m][t], rtol=1e-12, atol=1e-6)


# ------------------------------------------------------------------ full sector
@pytest.fixture(scope="module")
def base_run():
    sec = get_preprocessing_data("infrastructure", RAW, IMAGE, circular_economy_data_file=CE / "base",
                                 resource_efficiency_flags_file=CE / "base")
    return sec, _simulate(sec, 1971, 2100)


def test_sector_preprocessing(base_run):
    sec, _ = base_run
    p = sec.prep_data
    # 71 in-service elements and 65 obsolete counterparts (roads 30, bridges/tunnels 32, rail 3)
    assert dict(p["stocks"].sizes) == {"time": 190, "Region": 26, "Type": 136}
    assert len(p["infrastructure_settings"]["active_types"]) == 71
    assert not np.isnan(p["stocks"].values).any()
    assert float(p["stocks"].sel(time=2024).sum()) > 0


def test_permanent_aggregate(base_run):
    sec, _ = base_run
    stock = sec.prep_data["permanent_aggregate_stock"]
    inflow = sec.prep_data["permanent_aggregate_inflow"]
    s = stock.values
    assert (np.diff(s, axis=0) >= -1e-6).all()            # never decreases (no false drops)
    assert np.abs(s[0]).max() == 0                         # historic tail from 0 in 1911
    np.testing.assert_allclose(s[1:] - s[:-1], inflow.values[1:], rtol=1e-9, atol=1e-3)
    total = inflow.sum(("Region", "Type"))
    assert float(total.sel(time=1971)) < 2 * float(total.sel(time=1972))   # no 1971 spike


def test_road_steel_counted_once(base_run):
    sec, _ = base_run
    mi = sec.prep_data["material_intensities"]
    # roads take their steel only from the 'metal' share of the paving data; bridges keep their own
    road = mi.sel(Type="urban_primary_paved", material="steel", Cohort=2020).values
    assert np.nanmax(road) > 0
    # v2.321 doubled this intensity; the port must not (value from Materials-paving x intensity)
    from imagematerials.infrastructure.physical import PhysicalSettings, read_static_inputs
    st = read_static_inputs(RAW / "infrastructure" / "standard_data", "SSP2", PhysicalSettings())
    shares = st["materials_shares"]
    row = shares[(shares["Road_type"].str[:3] == "pri") & (shares["Region_type"].str[:3] == "urb")
                 & (shares["Paving_type"].str[:3] == "pav")].iloc[:, 3:]
    row.index = row.index.str.split("_").str[-1]
    mat = st["mat_int"].loc[2.0]
    metal_mi = mat[mat["material"] == "metal"].drop(columns="material").values[0]
    regions = list(st["region_load"].columns)
    order = sorted(regions)
    # paving share by region name, intensity by position (as in TRIPI), kg/m2 -> kg/km2
    expected = row.loc["metal"][order].to_numpy(float) * metal_mi.astype(float) * 1e6
    got = mi.sel(Type="urban_primary_paved", material="steel", Cohort=2020)
    from imagematerials.constants import IMAGE_REGIONS
    code = dict(zip(regions, IMAGE_REGIONS))
    got = np.array([float(got.sel(Region=code[r])) for r in order])
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_mass_balance(base_run):
    _, model = base_run
    d = model.infrastructure
    act = d["infrastructure_settings"]["active_types"]
    years = list(range(1972, 2101))
    st = d["stock"].sel(Type=act)
    dst = st.sel(time=years).values - st.sel(time=[y - 1 for y in years]).values
    flow = (d["inflow"] - d["outflow"] - d["to_obsolete"]).sel(Type=act, time=years).values
    np.testing.assert_allclose(dst.sum(axis=(1, 2)), flow.sum(axis=(1, 2)), rtol=1e-9)
    ms = d["stock_by_cohort_materials"].sel(Type=act)
    ms = np.asarray(ms.data.magnitude)
    dms = ms[[y - 1911 for y in years]] - ms[[y - 1912 for y in years]]
    mflow = (d["inflow_materials_all"] - d["outflow_materials_all"]).sel(Type=act, time=years).values \
        - np.asarray(d["to_obsolete_materials"].sel(Type=act, time=years).data.magnitude)
    np.testing.assert_allclose(dms.sum(axis=(1, 2, 3)), mflow.sum(axis=(1, 2, 3)), rtol=1e-9)
    ce = d["ce_flows"]
    np.testing.assert_allclose(
        ce.sel(flow="demand").sum(), (ce.sel(flow=["reuse", "recycled_local", "downcycled_in", "imported",
                                                   "virgin"]).sum()), rtol=1e-12)


def test_strategies_start_in_2025(base_run):
    sec_base, model_base = base_run
    # full_ce: denser cities, longer lifetimes, more reuse and more recycling
    sec = get_preprocessing_data("infrastructure", RAW, IMAGE, circular_economy_data_file=CE / "full_ce",
                                 resource_efficiency_flags_file=CE / "full_ce")
    s = sec.prep_data["infrastructure_settings"]
    assert s["history_anchor"] == "SSP2_baseline"
    assert s["physical"]["slowing_existing"] and s["physical"]["urban_area_file"] != "urban-area.xlsx"
    assert s["ce"]["reuse_target"] and s["ce"]["recycling_target"]
    hist = list(range(1911, 2025))
    xr.testing.assert_allclose(sec.prep_data["stocks"].sel(time=hist), sec_base.prep_data["stocks"].sel(time=hist),
                               rtol=1e-12)
    model = _simulate(sec, 1971, 2100)
    a, b = model.infrastructure, model_base.infrastructure
    hist = list(range(1971, 2025))
    xr.testing.assert_allclose(a["inflow_materials_all"].sel(time=hist), b["inflow_materials_all"].sel(time=hist),
                               rtol=1e-10)
    # every lever acts after 2024: denser cities and longer lifetimes lower demand, closing lowers virgin use
    dem = lambda m: float(m["ce_flows"].sel(flow="demand", time=range(2025, 2101)).sum())   # noqa: E731
    vir = lambda m: float(m["ce_flows"].sel(flow="virgin", time=range(2025, 2101)).sum())   # noqa: E731
    assert dem(a) < dem(b)
    assert vir(a) / dem(a) < vir(b) / dem(b)
