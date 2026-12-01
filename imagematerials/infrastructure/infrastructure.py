# -*- coding: utf-8 -*-
"""Stand-alone run and report of the infrastructure sector (TRIPI v2.321).

Inside the combined model the sector is added like the others::

    sec = get_preprocessing_data("infrastructure", base_dir, climate_dir, ce_dirs)
    factory.add(InfrastructureStocks, "infrastructure").add(InfrastructureEndOfLife, "infrastructure")

This module runs it on its own and exports the results::

    python -m imagematerials.infrastructure.infrastructure \
        --image data/raw/image/SSP2_baseline --ce base --out output/infrastructure
"""
import argparse
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import prism
import xarray as xr

from imagematerials.factory import ModelFactory, Sector
from imagematerials.infrastructure.constants import END_YEAR, FIRST_YEAR_GRID, element_group
from imagematerials.infrastructure.model import InfrastructureEndOfLife, InfrastructureStocks
from imagematerials.infrastructure.preprocessing import get_preprocessing_data_infrastructure
from imagematerials.util import read_circular_economy_config, read_climate_policy_config

REPO = Path(__file__).resolve().parents[2]
DATA_RAW = REPO / "data" / "raw"


def get_sector(base_dir: Path = DATA_RAW,
               climate_policy_scenario_dir: Optional[Path] = None,
               circular_economy_scenario_dirs: Optional[dict] = None) -> Sector:
    """Preprocess the infrastructure sector for one IMAGE scenario and set of CE strategies."""
    base_dir = Path(base_dir)
    if climate_policy_scenario_dir is None:
        climate_policy_scenario_dir = base_dir / "image" / "SSP2_baseline"
    if circular_economy_scenario_dirs is None:
        circular_economy_scenario_dirs = {"base": base_dir / "circular_economy_scenarios" / "base"}
    prep = get_preprocessing_data_infrastructure(
        base_dir, read_climate_policy_config(climate_policy_scenario_dir),
        read_circular_economy_config(circular_economy_scenario_dirs))
    return Sector("infrastructure", prep)


def run_infrastructure_simulation(sector: Optional[Sector] = None, year_start: int = FIRST_YEAR_GRID,
                                  year_end: int = END_YEAR, **kwargs):
    """Simulate the infrastructure sector on its own.

    Returns the model; its data are in ``model.infrastructure`` (a dict of arrays).
    """
    if sector is None:
        sector = get_sector(**kwargs)
    timeline = prism.Timeline(year_start, year_end, 1)
    model = (ModelFactory([sector], timeline)
             .add(InfrastructureStocks, "infrastructure")
             .add(InfrastructureEndOfLife, "infrastructure")
             .finish())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        model.simulate(timeline)
    return model


def _plain(da: xr.DataArray) -> xr.DataArray:
    data = da.data.magnitude if hasattr(da.data, "magnitude") else da.data
    return xr.DataArray(np.asarray(data, dtype=float), dims=da.dims, coords=da.coords)


def results_dataset(data: dict, year_start: int = 1971) -> xr.Dataset:
    """Products, materials and end-of-life flows of a run as one Dataset (years >= year_start).

    Products are in km2 (roads, parking) or km (bridges, tunnels, rail), see the variable
    attribute ``unit_by_type``; materials and end-of-life flows in kg.
    """
    years = [y for y in data["stock"].coords["Time"].values if y >= year_start]
    ds = xr.Dataset({
        "product_stock": data["stock"].sel(Time=years),
        "product_inflow": data["inflow"].sel(Time=years),
        "product_outflow": data["outflow"].sel(Time=years),
        "product_to_obsolete": data["to_obsolete"].sel(Time=years),
        "material_stock": _plain(data["stock_by_cohort_materials"]).sel(Time=years),
        "material_inflow": data["inflow_materials_all"].sel(Time=years),
        "material_outflow": data["outflow_materials_all"].sel(Time=years),
        "material_to_obsolete": _plain(data["to_obsolete_materials"]).sel(Time=years),
        "eol_flows": data["ce_flows"].sel(Time=[y for y in years if y in data["ce_flows"].Time]),
    })
    unit_by_type = data["infrastructure_settings"]["unit_by_type"]
    for v in ("product_stock", "product_inflow", "product_outflow", "product_to_obsolete"):
        ds[v].attrs = {"units": "km2 or km (see unit_by_type)"}
    for v in ("material_stock", "material_inflow", "material_outflow", "material_to_obsolete", "eol_flows"):
        ds[v].attrs = {"units": "kg"}
    ds.attrs = {
        "model": "TRIPI v2.321 infrastructure module of IMAGE-Materials",
        "scenario": data["infrastructure_settings"]["scenario"],
        "history_anchor": str(data["infrastructure_settings"]["history_anchor"]),
        "unit_by_type": "; ".join(f"{k}={v}" for k, v in unit_by_type.items()),
        "notes": ("outflow excludes the transfer of in-service infrastructure to the obsolete (hibernating) "
                  "stock, which is reported as to_obsolete; material inflow of obsolete types is 0 (a "
                  "transfer, not demand); material flows are trailing moving averages over "
                  f"{data['infrastructure_settings']['material_flow_smoothing']} years; road material stock "
                  "and inflow include the permanent road-base aggregate"),
    }
    return ds


def summary_tables(ds: xr.Dataset) -> dict:
    """Global totals by element group (products) and by material (materials, end of life)."""
    groups = [element_group(str(t)) for t in ds.Type.values]
    active = [not str(t).startswith("obsolete_") for t in ds.Type.values]
    out = {}
    g = xr.DataArray(groups, dims="Type", coords={"Type": ds.Type})
    for v in ("product_stock", "product_inflow", "product_outflow"):
        a = ds[v].where(xr.DataArray(active, dims="Type", coords={"Type": ds.Type}), 0)
        out[v] = a.sum("Region").groupby(g).sum().to_pandas()
    for v in ("material_stock", "material_inflow", "material_outflow"):
        out[v + "_Mt"] = (ds[v].sum(("Region", "Type")) / 1e9).to_pandas()
    eol = ds["eol_flows"].sum(("Region", "material")) / 1e9
    out["eol_flows_Mt"] = eol.to_pandas().T
    return out


def export_infrastructure_report(model, output_dir) -> Path:
    """Write the run to ``infrastructure_results.nc`` and ``infrastructure_summary.xlsx``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = results_dataset(model.infrastructure)
    nc = output_dir / "infrastructure_results.nc"
    ds.to_netcdf(nc, engine="netcdf4")
    with pd.ExcelWriter(output_dir / "infrastructure_summary.xlsx") as xl:
        for name, df in summary_tables(ds).items():
            df.to_excel(xl, sheet_name=name[:31])
    return nc


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the infrastructure sector on its own.")
    p.add_argument("--data", default=str(DATA_RAW), help="data/raw folder")
    p.add_argument("--image", default=str(DATA_RAW / "image" / "SSP2_baseline"), help="IMAGE scenario folder")
    p.add_argument("--ce", default="base", help="circular-economy strategies, comma separated (e.g. base,slow)")
    p.add_argument("--out", default=str(REPO / "data" / "output" / "infrastructure"), help="output folder")
    a = p.parse_args(argv)
    base = Path(a.data)
    ce = {s: base / "circular_economy_scenarios" / s for s in a.ce.split(",") if s}
    model = run_infrastructure_simulation(base_dir=base, climate_policy_scenario_dir=Path(a.image),
                                          circular_economy_scenario_dirs=ce)
    print(f"written: {export_infrastructure_report(model, a.out)}")


if __name__ == "__main__":
    main()
