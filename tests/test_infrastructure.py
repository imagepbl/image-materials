"""Infrastructure stock and material accounting."""
from pathlib import Path

import numpy as np
import prism
import pytest

from imagematerials.factory import ModelFactory
from imagematerials.infrastructure.model import InfrastructureEndOfLife, InfrastructureStocks
from imagematerials.preprocessing import get_preprocessing_data

RAW = Path("data", "raw")
IMAGE = RAW / "image" / "SSP2_baseline"
CE = RAW / "circular_economy_scenarios"


def _simulate(sector, start, end):
    tl = prism.Timeline(start, end, 1)
    model = (ModelFactory([sector], tl).add(InfrastructureStocks, sector.name)
             .add(InfrastructureEndOfLife, sector.name).finish())
    model.simulate(tl)
    return model


@pytest.fixture(scope="module")
def base_run():
    sec = get_preprocessing_data("infrastructure", RAW, IMAGE, circular_economy_data_file=CE / "base",
                                 resource_efficiency_flags_file=CE / "base")
    return sec, _simulate(sec, 1971, 2100)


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


def test_mass_balance(base_run):
    _, model = base_run
    d = model.infrastructure
    act = d["infrastructure_settings"]["active_types"]
    years = list(range(1972, 2101))
    st = d["stock"].sel(Type=act)
    dst = st.sel(time=years).values - st.sel(time=[y - 1 for y in years]).values
    flow = (d["inflow"] - d["outflow"] - d["to_obsolete"]).sel(Type=act, time=years).values
    np.testing.assert_allclose(dst, flow, rtol=1e-9, atol=1e-7)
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
