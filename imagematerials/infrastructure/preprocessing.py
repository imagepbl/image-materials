# -*- coding: utf-8 -*-
"""Preprocessing of the infrastructure sector (TRIPI v2.321).

:func:`get_preprocessing_data_infrastructure` reads the IMAGE scenario (passenger-km,
tonne-km, GDP per capita, urban and rural population), the infrastructure data in
``data/raw/infrastructure/standard_data`` and the circular-economy flags and data of the
scenario, and returns the dictionary that
:class:`~imagematerials.infrastructure.model.InfrastructureStocks` and
:class:`~imagematerials.infrastructure.model.InfrastructureEndOfLife` consume.

Circular-economy levers (``data/raw/circular_economy_scenarios/<scenario>/``):

======================================  ===================================================
flag (resource_efficiency_flags.toml)   data (circular_economy_data.toml)
======================================  ===================================================
always used                             ``[infrastructure.General]``: history anchoring,
                                        material-flow smoothing, permanent aggregate share,
                                        end-of-life collection, first year and ramp years
``[infrastructure] FlagUrbanDensity``   ``[infrastructure.FlagUrbanDensity]``: denser cities
``[infrastructure] FlagLifetimeExtension``  ``[infrastructure.FlagLifetimeExtension]``: longer
                                        lifetimes (rail file, road and bridge Weibull class
                                        shift, also existing stock)
``[end_of_life] FlagLifetimeExtension``  ``[end_of_life.FlagLifetimeExtension.infrastructure
                                        .eol_reuse_rate_2060]``: reuse targets
``[end_of_life] FlagRecycling``          ``[end_of_life.FlagRecycling.infrastructure
                                        .eol_recycling_rate_2060]``: high-grade recycling targets
======================================  ===================================================

Reuse and recycling follow the shared end-of-life flags, as for the other sectors.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

from imagematerials.constants import IMAGE_REGIONS
from imagematerials.infrastructure.constants import (
    END_YEAR,
    FIRST_YEAR_GRID,
    HISTORY_ANCHOR_YEAR,
    MATERIALS,
    START_YEAR,
    element_unit,
)
from imagematerials.infrastructure.dsm import survival_table
from imagematerials.infrastructure.physical import (
    HistoryAnchor,
    PhysicalSettings,
    build_physical,
    read_image_inputs,
    read_static_inputs,
)

_ANCHOR_CACHE: dict = {}


# used when a scenario's circular_economy_data.toml has no [infrastructure.General] block
GENERAL_DEFAULTS = {
    'history_anchor_scenarios': ['SSP2', 'SSP2_baseline'],
    'history_anchor_year': HISTORY_ANCHOR_YEAR,
    'material_flow_smoothing': 5,
    'permanent_agg_share': 0.8,
    'eol_collection_rate': 0.99,
    'eol_first_year': START_YEAR + 1,
    'eol_base_year': 2025,
    'eol_target_year': 2060,
}


def _flag(flags: Optional[dict], sector: str, name: str) -> bool:
    return bool(((flags or {}).get(sector) or {}).get(name, False))


def _block(data: dict, *keys, flag: str):
    node = data
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            raise KeyError(f"{flag} is switched on, but circular_economy_data.toml has no "
                           f"[{'.'.join(keys)}] block")
        node = node[k]
    return node


def read_infrastructure_config(circular_economy_config: Optional[dict],
                               resource_efficiency_flags: Optional[dict] = None) -> dict:
    """Infrastructure settings from a scenario's circular-economy data and flags."""
    data = circular_economy_config or {}
    infra = data.get('infrastructure', {}) or {}
    general = {**GENERAL_DEFAULTS, **(infra.get('General') or {})}
    phys = PhysicalSettings(permanent_agg_share=float(general['permanent_agg_share']))
    if _flag(resource_efficiency_flags, 'infrastructure', 'FlagUrbanDensity'):
        d = _block(data, 'infrastructure', 'FlagUrbanDensity', flag='[infrastructure] FlagUrbanDensity')
        phys.urban_area_file = d['urban_area_file']
    if _flag(resource_efficiency_flags, 'infrastructure', 'FlagLifetimeExtension'):
        s = _block(data, 'infrastructure', 'FlagLifetimeExtension', flag='[infrastructure] FlagLifetimeExtension')
        phys.slowing_rail = bool(s.get('slowing_rail', True))
        phys.slow_rail_file = s.get('slow_rail_file', phys.slow_rail_file)
        phys.slowing_road_class = bool(s.get('slowing_road_class', True))
        phys.slowing_bridge_class = bool(s.get('slowing_bridge_class', True))
        phys.slowing_class_shift = int(s.get('slowing_class_shift', phys.slowing_class_shift))
        phys.slowing_existing = bool(s.get('slowing_existing', True))
        phys.lifetime_ramp_start = int(s.get('base_year', phys.lifetime_ramp_start))
        phys.lifetime_ramp_end = int(s.get('target_year', phys.lifetime_ramp_end))
    ramp = (int(general['eol_base_year']), int(general['eol_target_year']))
    reuse_target = recycling_target = None
    if _flag(resource_efficiency_flags, 'end_of_life', 'FlagLifetimeExtension'):
        reuse_target = dict(_block(data, 'end_of_life', 'FlagLifetimeExtension', 'infrastructure',
                                   'eol_reuse_rate_2060', flag='[end_of_life] FlagLifetimeExtension'))
    if _flag(resource_efficiency_flags, 'end_of_life', 'FlagRecycling'):
        recycling_target = dict(_block(data, 'end_of_life', 'FlagRecycling', 'infrastructure',
                                       'eol_recycling_rate_2060', flag='[end_of_life] FlagRecycling'))
    return {
        'physical': phys,
        'history_anchor_scenarios': list(general['history_anchor_scenarios']),
        'history_anchor_year': int(general['history_anchor_year']),
        'material_flow_smoothing': int(general['material_flow_smoothing']),
        'ce': {
            'collection': float(general['eol_collection_rate']),
            'first_year': int(general['eol_first_year']),
            'reuse_target': reuse_target, 'reuse_ramp': ramp,
            'recycling_target': recycling_target, 'recycling_ramp': ramp,
        },
    }


def _anchor_folder(image_dir: Path, candidates: list) -> Optional[Path]:
    if not candidates:
        return None
    for name in candidates:
        p = image_dir.parent / name
        if p.is_dir():
            return p
    avail = sorted(d.name for d in image_dir.parent.iterdir() if d.is_dir())
    raise FileNotFoundError(
        f"history anchoring: none of the IMAGE folders {candidates} exists next to {image_dir} "
        f"(available: {avail}). Set history_anchor_scenarios in [infrastructure.General] of "
        f"circular_economy_data.toml, or [] to switch anchoring off.")


def _baseline_anchor(anchor_dir: Path, data_dir: Path, phys: PhysicalSettings, year: int) -> dict:
    base = PhysicalSettings(permanent_agg_share=phys.permanent_agg_share)
    key = (str(anchor_dir.resolve()), str(data_dir.resolve()), base.key(), year)
    if key not in _ANCHOR_CACHE:
        anchor = HistoryAnchor('write', year=year)
        build_physical(read_image_inputs(anchor_dir, _data_files(anchor_dir)),
                       read_static_inputs(data_dir, anchor_dir.name, base), base, anchor=anchor)
        _ANCHOR_CACHE[key] = anchor.store
    return _ANCHOR_CACHE[key]


def _data_files(image_dir: Path) -> Optional[dict]:
    cfg = image_dir / 'config.toml'
    if not cfg.is_file():
        return None
    import tomllib
    with open(cfg, 'rb') as fh:
        return tomllib.load(fh).get('data_files')


def get_preprocessing_data_infrastructure(base_dir, climate_policy_config: dict,
                                          circular_economy_config: Optional[dict] = None,
                                          resource_efficiency_flags: Optional[dict] = None) -> dict:
    """Preprocessing data of the infrastructure sector.

    Parameters
    ----------
    base_dir
        The ``data/raw`` folder (with ``infrastructure/standard_data``).
    climate_policy_config
        The IMAGE scenario config (``read_climate_policy_config``), with ``config_file_path``
        pointing to the IMAGE scenario folder.
    circular_economy_config
        The scenario's circular-economy data (``read_circular_economy_data``).
    resource_efficiency_flags
        The scenario's flags (``read_resource_efficiency_flags``); None = no measures.
    """
    data_dir = Path(base_dir) / 'infrastructure' / 'standard_data'
    image_dir = Path(climate_policy_config['config_file_path'])
    cfg = read_infrastructure_config(circular_economy_config, resource_efficiency_flags)
    phys = cfg['physical']

    anchor_dir = _anchor_folder(image_dir, cfg['history_anchor_scenarios'])
    anchor = None
    same_as_anchor = (anchor_dir is not None and anchor_dir.resolve() == image_dir.resolve()
                      and phys.key() == PhysicalSettings(permanent_agg_share=phys.permanent_agg_share).key())
    if anchor_dir is not None and not same_as_anchor:
        store = _baseline_anchor(anchor_dir, data_dir, phys, cfg['history_anchor_year'])
        anchor = HistoryAnchor('read', store, year=cfg['history_anchor_year'])
    res = build_physical(read_image_inputs(image_dir, climate_policy_config.get('data_files')),
                         read_static_inputs(data_dir, image_dir.name, phys), phys, anchor=anchor)
    prep = _to_arrays(res, phys)
    active = [t for t in prep['stocks'].coords['Type'].values if not str(t).startswith('obsolete_')]
    rates = pd.read_csv(data_dir / 'ce_rates.csv', keep_default_na=False)
    prep['infrastructure_settings'] = {
        'scenario': image_dir.name,
        'obsolete_of': dict(res.obsolete_of),
        'active_types': active,
        'unit_by_type': {t: element_unit(t) for t in prep['stocks'].coords['Type'].values},
        'material_flow_smoothing': cfg['material_flow_smoothing'],
        'history_anchor': None if anchor_dir is None else anchor_dir.name,
        'physical': dict(phys.__dict__),
        'ce': {**cfg['ce'], 'rates': rates.to_dict(orient='records')},
    }
    prep['drivers'] = res.drivers
    return prep


def _to_arrays(res, phys: PhysicalSettings) -> dict:
    """Convert the physical result to the arrays of the sector (IMAGE region codes)."""
    years = list(range(FIRST_YEAR_GRID, END_YEAR + 1))
    order = list(res.image_order)                   # TRIPI region names in IMAGE region order
    if len(order) != len(IMAGE_REGIONS):
        raise ValueError(f"expected {len(IMAGE_REGIONS)} IMAGE regions, got {len(order)}")
    code = dict(zip(order, IMAGE_REGIONS))
    active = [e for e in res.stocks if not e.startswith('obsolete_')]
    types = active + [e for e in res.stocks if e.startswith('obsolete_')]
    nT, nR, nK, nM = len(years), len(order), len(types), len(MATERIALS)

    stock = np.zeros((nT, nR, nK))
    for k, el in enumerate(types):
        df = res.stocks[el].copy()
        df.index = [int(i) for i in df.index]
        stock[:, :, k] = df.reindex(index=years, columns=order).to_numpy(dtype=float)
    if np.isnan(stock).any():
        bad = sorted({types[k] for k in np.unique(np.argwhere(np.isnan(stock))[:, 2])})
        raise ValueError(f"infrastructure stock contains NaN for {bad[:6]}")

    surv = np.zeros((nK, nT, nT))
    cache = {}
    for k, el in enumerate(types):
        dist, p1, p2 = res.lifetimes[el]
        key = (dist, np.asarray(p1).tobytes(), np.asarray(p2).tobytes())
        if key not in cache:
            cache[key] = survival_table(dist, p1, p2, years, existing_stock_extension=phys.slowing_existing,
                                        t0=phys.lifetime_ramp_start)
        surv[k] = cache[key]

    mi = np.full((nT, nR, nK, nM), np.nan)
    for k, el in enumerate(types):
        m = res.mi[el]
        if isinstance(m.index, pd.MultiIndex):        # (cohort, region) x material
            cube = m.reindex(columns=MATERIALS).unstack(level=1)
            for j, mat in enumerate(MATERIALS):
                sub = cube[mat].reindex(index=years, columns=order)
                mi[:, :, k, j] = sub.to_numpy(dtype=float)
        else:                                         # cohort x material, same for all regions
            sub = m.reindex(index=years, columns=MATERIALS).to_numpy(dtype=float)
            mi[:, :, k, :] = sub[:, None, :]

    perm_stock = np.zeros((nT, nR, nK))
    perm_inflow = np.zeros((nT, nR, nK))
    for el, (new, diff) in res.permanent_aggregate.items():
        k = types.index(el)
        for arr, df in ((perm_stock, new), (perm_inflow, diff)):
            d = df.copy()
            d.index = [int(i) for i in d.index]
            arr[:, :, k] = d.reindex(index=years, columns=order).fillna(0).to_numpy(dtype=float)

    regions = [code[n] for n in order]
    c3 = {'time': years, 'Region': regions, 'Type': types}
    return {
        'stocks': xr.DataArray(stock, dims=('time', 'Region', 'Type'), coords=c3,
                               attrs={'units': 'km2 (roads, parking) or km (bridges, tunnels, rail)'}),
        'survival': xr.DataArray(surv, dims=('Type', 'time', 'Cohort'),
                                 coords={'Type': types, 'time': years, 'Cohort': years}),
        'material_intensities': xr.DataArray(
            mi, dims=('Cohort', 'Region', 'Type', 'material'),
            coords={'Cohort': years, 'Region': regions, 'Type': types, 'material': MATERIALS},
            attrs={'units': 'kg per km2 or per km'}),
        'permanent_aggregate_stock': xr.DataArray(perm_stock, dims=('time', 'Region', 'Type'), coords=c3,
                                                  attrs={'units': 'kg'}),
        'permanent_aggregate_inflow': xr.DataArray(perm_inflow, dims=('time', 'Region', 'Type'), coords=c3,
                                                   attrs={'units': 'kg'}),
    }

