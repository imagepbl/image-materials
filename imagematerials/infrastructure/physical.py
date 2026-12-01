# -*- coding: utf-8 -*-
"""Physical transport-infrastructure stocks (TRIPI v2.321).

Port of the physical part of ``infra_materials-v2.321-anchor.py`` (TRIPI, van Engelenburg
et al.): from IMAGE drivers (passenger-km, tonne-km, GDP per capita, urban and rural
population) and external data to the in-use stock of every infrastructure element per
IMAGE region and year (km2 for roads and parking, km for bridges, tunnels and rail),
plus the material intensities, lifetimes and permanent road-base aggregate that the
stock model needs.

The computation follows v2.321 step by step, including its rounding-sensitive details
(binning of HDI and GDP, the 5-year smoothing of road areas, the obsolete-stock rules
and the float32 interpolation of the rail material intensities), so that results can be
checked against TRIPI to machine precision. Two v2.321 issues are fixed and marked
``FIXED``: the doubled steel of roads and parking, and the permanent road-base aggregate
stock (no false drops, no 1971 spike). Other places where v2.321 behaves in a way that
may not be intended are kept as they are and marked ``NOTE(v2.321)``.

Circular-economy levers enter through :class:`PhysicalSettings`:
  * narrowing (density): another urban-area file (``urban_area_file``)
  * slowing: rail lifetime file, road and bridge Weibull class shift, and the
    extension of the lifetime of existing infrastructure, all ramped from
    ``lifetime_ramp_start`` to ``lifetime_ramp_end``
The history of a scenario can be anchored to the Baseline (:class:`HistoryAnchor`),
as in v2.321, so that all levers start in 2025.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from imagematerials.infrastructure.constants import (
    BRIDGE_CLASS,
    BRIDGE_SHARE_COL,
    END_YEAR,
    FIRST_YEAR_GRID,
    HISTORY_ANCHOR_YEAR,
    OBSOLETE_BRIDGE_CLASS,
    OBSOLETE_ROAD_CLASS,
    RAIL_ELEMENTS,
    RAIL_OBSOLETE,
    RAIL_STDEV_MULT,
    REGION_RENAME,
    ROAD_CLASS,
    ROAD_TYPES,
    START_YEAR,
    TUNNEL_SHARE_COL,
)
from imagematerials.read_mym import read_mym_df

# IMAGE files read by the module (relative to the IMAGE scenario folder) and the keys of
# the IMAGE scenario config.toml that point to them, where those exist.
IMAGE_FILES = {
    'pkm': ('EnergyServices/trp_trvl_pkm.out', ('transport', 'passenger', 'kilometers')),
    'tkm': ('EnergyServices/trp_frgt_Tkm.out', ('transport', 'freight', 'Tkm')),
    'gdp_pc': ('Socioeconomic/gdp_pc.scn', ('gdp_pc',)),
    'urban_pop': ('Socioeconomic/URBPOPTOT.out', None),
    'rural_pop': ('Socioeconomic/RURPOPTOT.out', None),
}


@dataclass
class PhysicalSettings:
    """Settings of the physical model; the defaults are the Baseline of v2.321."""

    urban_area_file: str = 'urban-area.xlsx'
    slowing_rail: bool = False
    slow_rail_file: str = 'operational_lifetime_slow.csv'
    slowing_road_class: bool = False
    slowing_bridge_class: bool = False
    slowing_class_shift: int = 2
    slowing_existing: bool = False
    lifetime_ramp_start: int = 2025     # lifetime changes start here (also for existing stock) ...
    lifetime_ramp_end: int = 2060       # ... and are complete here (IMAGE-Materials target year)
    permanent_agg_share: float = 0.8

    def key(self) -> tuple:
        return tuple(sorted(self.__dict__.items()))


class HistoryAnchor:
    """Baseline-anchored history (v2.321 ``history_anchor``).

    In 'write' mode the series of every step that uses future data are stored. In
    'read' mode those series are replaced by the stored (Baseline) values for all years
    up to ``year``; after that the difference is faded out over the smoothing
    half-window, or, for road area per capita columns more than ``ratio_tol`` off in
    ``year``, the future is rescaled instead.
    """

    def __init__(self, mode: str, store: Optional[dict] = None, year: int = HISTORY_ANCHOR_YEAR):
        if mode not in ('write', 'read'):
            raise ValueError(f"HistoryAnchor mode must be 'write' or 'read', not {mode!r}")
        self.mode = mode
        self.store = {} if store is None else store
        self.year = year

    def __call__(self, name, obj, axis=0, fade=0, ratio_tol=None):
        if self.mode == 'write':
            self.store[name] = obj.copy()
            return obj
        if axis == 1:
            return self(name, obj.T, 0, fade, ratio_tol).T
        ref = self.store[name]
        if isinstance(ref, pd.DataFrame) and ref.shape != obj.shape and ref.T.shape == obj.shape:
            ref = ref.T
        out = obj.copy()
        if isinstance(out, pd.DataFrame):
            ref = ref.reindex(index=out.index, columns=out.columns)
        else:
            ref = ref.reindex(out.index)
        yrs = np.asarray(pd.to_numeric(pd.Index(out.index).astype(str), errors='coerce'), dtype=float)
        hist = yrs <= self.year
        if not hist.any():
            return out
        k = np.flatnonzero(yrs == self.year)
        own = np.array(out.iloc[k[0]], dtype=float, copy=True) if len(k) else None
        anc = np.array(ref.iloc[k[0]], dtype=float, copy=True) if len(k) else None
        vals = np.array(out, dtype=float, copy=True)
        vals[hist] = np.array(ref, dtype=float, copy=True)[hist]
        fut = yrs > self.year
        if own is not None and fut.any():
            diff = np.nan_to_num(anc - own)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where((own != 0) & np.isfinite(own), anc / own, 1.0)
            use_ratio = (np.abs(ratio - 1) > ratio_tol) if ratio_tol else np.zeros_like(diff, dtype=bool)
            w = np.clip(1 - (yrs[fut] - self.year) / (fade + 1.0), 0, 1) if fade else np.zeros(fut.sum())
            if vals.ndim == 1:
                vals[fut] = vals[fut] * ratio if use_ratio else vals[fut] + w * diff
            else:
                f = vals[fut]
                f[:, ~use_ratio] += w[:, None] * diff[None, ~use_ratio]
                f[:, use_ratio] *= ratio[None, use_ratio]
                vals[fut] = f
        if isinstance(out, pd.DataFrame):
            return pd.DataFrame(vals, index=out.index, columns=out.columns)
        return pd.Series(vals, index=out.index, name=out.name)

    def in_place(self, name, df, **kw):
        """Anchor a DataFrame in place (as v2.321 does for frames referenced elsewhere)."""
        r = self(name, df, **kw)
        if r is not df:
            df.iloc[:, :] = r.values

    def rail_state(self, year):
        """Baseline rail length and backlog of ``year`` (read mode, history years only)."""
        if self.mode == 'read' and year <= self.year:
            return self.store[f'rail_{year}'], self.store[f'rail_backlog_{year}']
        return None

    def save_rail_state(self, year, length, backlog):
        if self.mode == 'write' and year <= self.year:
            self.store[f'rail_{year}'] = length.copy()
            self.store[f'rail_backlog_{year}'] = pd.Series(backlog, index=length.index).copy()


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------
def image_file_paths(image_dir: Path, data_files: Optional[dict] = None) -> dict:
    """Paths of the IMAGE files the module reads; config.toml entries take precedence."""
    image_dir = Path(image_dir)
    paths = {}
    for key, (default, cfg_key) in IMAGE_FILES.items():
        rel = default
        if data_files and cfg_key:
            node = data_files
            for k in cfg_key:
                node = node.get(k) if isinstance(node, dict) else None
            if isinstance(node, str):
                rel = node
        paths[key] = image_dir / rel
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"IMAGE input files for infrastructure not found: {missing}")
    return paths


def read_image_inputs(image_dir: Path, data_files: Optional[dict] = None) -> dict:
    """Read the five IMAGE files used by the infrastructure module."""
    return {k: read_mym_df(str(p)) for k, p in image_file_paths(image_dir, data_files).items()}


def hdi_file(data_dir: Path, scenario: str) -> Path:
    """HDI file of the scenario, else of its SSP family, else the un-suffixed file (v2.307)."""
    cands = [f'HDI-kedi-et-al-2024-{scenario}.xlsx']
    fam = re.match(r'(SSP\d)', scenario)
    if fam and fam.group(1) != scenario:
        cands.append(f'HDI-kedi-et-al-2024-{fam.group(1)}.xlsx')
    cands.append('HDI-kedi-et-al-2024.xlsx')
    for c in cands:
        if (Path(data_dir) / c).is_file():
            return Path(data_dir) / c
    raise FileNotFoundError(f"No HDI file for scenario '{scenario}'; tried {cands} in {data_dir}")


def read_static_inputs(data_dir: Path, scenario: str, settings: PhysicalSettings) -> dict:
    """Read the external data files (data/raw/infrastructure/standard_data)."""
    d = Path(data_dir)

    def need(name):
        p = d / name
        if not p.is_file():
            raise FileNotFoundError(f"infrastructure input file not found: {p}")
        return p

    lt_file = settings.slow_rail_file if settings.slowing_rail else 'operational_lifetime.csv'
    return {
        'region_load': pd.read_csv(need('region_load.csv'), index_col=0, names=None).transpose(),
        'data_2024': pd.read_excel(need('2024-data.xlsx'), index_col=0),
        'hdi': pd.read_excel(hdi_file(d, scenario), index_col=0),
        'area': pd.read_excel(need(settings.urban_area_file), index_col=0),
        'materials_shares': pd.read_excel(need('Materials-paving.xlsx'), index_col=0),
        'mat_int': pd.read_excel(need('material-intensity-roads.xlsx'), index_col=0),
        'bridtun_sheets': pd.read_excel(need('material-intensity-bridtun.xlsx'), sheet_name=None, index_col=0),
        'urban_road_types': pd.read_excel(need('urban-type-distribution.xlsx'), index_col=0),
        'rural_road_types': pd.read_excel(need('rural-type-distribution.xlsx'), index_col=0),
        'urban_paving_types': pd.read_excel(need('urban-paving-distribution.xlsx'), index_col=0),
        'rural_paving_types': pd.read_excel(need('rural-paving-distribution.xlsx'), index_col=0),
        'rail_lengths': pd.read_excel(need('rail_historic_length.xlsx'), index_col=0),
        'lifetime_grid': pd.read_csv(need(lt_file), index_col=0),
        'materials_infra': pd.read_excel(need('Materials_infra.xlsx'), index_col=[0, 1]),
        'materials_infra_bt': pd.read_excel(need('Materials_infra_bt.xlsx'), index_col=[0, 1, 2]),
        'weibull': pd.read_excel(need('infra_lifetime_weibull.xlsx'), index_col=0),
    }


# --------------------------------------------------------------------------------------
# helpers ported from v2.321
# --------------------------------------------------------------------------------------
def _sticky(df: pd.DataFrame, n_rows: Optional[int] = None, columns=None) -> pd.DataFrame:
    """Decline prevention: a value below the previous year's is raised to it (v2.321 loop,
    including its behaviour around NaN). ``n_rows``/``columns`` restrict the loop as in
    v2.321, where high-speed rail is processed over the rows and columns of rail."""
    out = df.copy()
    a = out.to_numpy(dtype=float, copy=True)
    n = a.shape[0] if n_rows is None else n_rows
    cols = range(a.shape[1]) if columns is None else [out.columns.get_loc(c) for c in columns]
    for j in cols:
        for i in range(n - 1):
            if a[i + 1, j] < a[i, j]:
                a[i + 1, j] = a[i, j]
    out.iloc[:, :] = a
    return out


def _apply_obsolete_rule(series: pd.Series) -> pd.Series:
    """Zero everything up to the last zero before the final non-zero block (v2.321)."""
    processed = series.copy()
    n = len(series)
    last_start = -1
    for i in range(n - 1, -1, -1):
        if series.iloc[i] != 0:
            last_start = i
        else:
            if last_start != -1:
                break
    if last_start == -1:
        return series
    zero_idx = -1
    for i in range(last_start - 1, -1, -1):
        if series.iloc[i] == 0:
            zero_idx = i
            break
    if zero_idx != -1:
        processed.iloc[:zero_idx + 1] = 0
    return processed


def _process_obsolete(frames: dict):
    for df in frames.values():
        for col in df.columns:
            df[col] = _apply_obsolete_rule(df[col])


def _fix_obsolete_columns(df: pd.DataFrame):
    for col in df.columns:
        s = df[col]
        df[col] = s * 0 if (s.iloc[-1] == 0 and not (s == 0).all()) else s


def _min_positive(cap: pd.DataFrame) -> pd.Series:
    return cap.apply(lambda row: row[row > 0].nsmallest(3).mean() if (row > 0).sum() >= 3
                     else row[row > 0].mean(), axis=1)


def _bin_lookup(values: pd.DataFrame, table: pd.DataFrame, columns, bins, labels) -> dict:
    """v2.321 lookup: values are binned with right-closed bins, the table rows with
    left-closed bins, and each value takes the FIRST table row in its bin."""
    tab_bins = pd.cut(table.index, bins=bins, labels=labels, right=False)
    ranges = values.apply(lambda col: pd.cut(col, bins=bins, labels=labels, right=True))
    out = {}
    for column in columns:
        first = {}
        for lab, v in zip(tab_bins, table[column].to_numpy()):
            if pd.notna(lab) and lab not in first:
                first[lab] = v

        def look(x, _first=first, _c=column):
            try:
                return _first[x]
            except KeyError:
                raise IndexError(f"no table value for bin {x!r} in column {_c!r}") from None
        out[column] = ranges.map(look)
    return out


def _stock_tail(df: pd.DataFrame, int_index: bool = True) -> pd.DataFrame:
    """Historic tail: 0 in 1911, linear to the first modelled year (v2.321 stock_tail)."""
    g = df.copy()
    if int_index:
        g.index = pd.Index(pd.to_numeric(g.index, errors='coerce').astype('Int64'))
        g = g.apply(pd.to_numeric, errors='coerce')
    g.loc[FIRST_YEAR_GRID] = 0
    return g.reindex(list(range(FIRST_YEAR_GRID, END_YEAR + 1))).interpolate()


def _dynamic_series(start, target, index, start_year=2025, end_year=2050) -> pd.Series:
    s = pd.Series(start, index=index)
    yrs = np.arange(start_year, end_year + 1)
    s.loc[yrs] = np.linspace(start, target, len(yrs))
    s.loc[s.index > end_year] = target
    return s


def _interpolate_mi(df: pd.DataFrame) -> pd.DataFrame:
    """Per (region, key) linear interpolation over the years with limit_direction='both'
    (v2.321 ``groupby(level=[1, 2]).apply(...)``; written out so it does not depend on
    the pandas version)."""
    arr = df.to_numpy(dtype=float, copy=True)
    years = df.index.get_level_values(0)
    n_years = len(pd.unique(years))
    n_groups = len(df) // n_years
    # the full index is a product (year x region x key): reshape to (year, group, material)
    cube = arr.reshape(n_years, n_groups, arr.shape[1])
    x = np.arange(n_years, dtype=float)
    for g in range(n_groups):
        for m in range(cube.shape[2]):
            y = cube[:, g, m]
            ok = ~np.isnan(y)
            if ok.sum() == 0 or ok.all():
                continue
            if ok.sum() == 1:
                cube[~ok, g, m] = y[ok][0]
            else:
                cube[~ok, g, m] = np.interp(x[~ok], x[ok], y[ok])
    return pd.DataFrame(cube.reshape(arr.shape), index=df.index, columns=df.columns)


# --------------------------------------------------------------------------------------
# main computation
# --------------------------------------------------------------------------------------
@dataclass
class PhysicalResult:
    """Everything the stock model needs, keyed by element name."""

    regions: list                                       # region names, sorted (as in the TRIPI frames)
    image_order: list = field(default_factory=list)     # the same names in IMAGE region order (1..26)
    stocks: dict = field(default_factory=dict)          # element -> DataFrame (1911..2100 x regions)
    obsolete_of: dict = field(default_factory=dict)     # active element -> obsolete element
    lifetimes: dict = field(default_factory=dict)       # element -> (dist, p1 array, p2 array) per cohort
    mi: dict = field(default_factory=dict)              # element -> DataFrame (cohort, region) x materials, or cohort x materials
    permanent_aggregate: dict = field(default_factory=dict)  # road element -> (stock, inflow) DataFrames 1971..2100
    drivers: dict = field(default_factory=dict)


def build_physical(image: dict, static: dict, settings: PhysicalSettings,
                   anchor: Optional[HistoryAnchor] = None) -> PhysicalResult:
    """Compute the physical stocks, lifetimes and material intensities (v2.321)."""
    A = anchor if anchor is not None else None

    def anc(name, obj, **kw):
        return A(name, obj, **kw) if A is not None else obj

    region_list = list(static['region_load'].columns.values)
    data_2024 = static['data_2024']

    # ---------------------------------------------------------------- VKM
    pkm = image['pkm'].copy()
    tkm = image['tkm'].copy()
    pkm.set_index(['time'], inplace=True)
    tkm.set_index(['time'], inplace=True)
    tkm.columns = ['regions', 'Inland ships', 'Cargo Trains', 'medium truck', 'heavy truck',
                   'Cargo Planes', 'Ships', 'empty', 'total']
    pkm.columns = ['regions', 'walking', 'Bikes', 'Buses', 'Trains', 'Cars', 'HST', 'Planes', 'total']
    tkm['Trucks'] = tkm['medium truck'] + tkm['heavy truck']
    tkm = tkm.drop(columns=['medium truck', 'heavy truck'])
    tkm = tkm.drop(columns=['empty', 'total'])
    pkm = pkm.drop(columns=['walking', 'total'])
    tkm.iloc[:, 1:] = tkm.iloc[:, 1:] * 1000000
    pkm.iloc[:, 1:] = pkm.iloc[:, 1:] * 1000000000000
    vkm = pd.concat([pkm, tkm], axis=1)
    vkm = vkm.loc[:, ~vkm.columns.duplicated()]
    vkm = vkm.rename_axis("years")
    vkm = vkm[~vkm["regions"].isin([27, 28])]
    vkm['Buses_vkm'] = vkm['Buses'] * 0.06 / 23 * 0.43 + vkm['Buses'] * 0.94 / 57 * 0.43
    vkm['Cars_vkm'] = vkm['Cars'] / (4 * 0.45)
    vkm['Bicycle_vkm'] = vkm['Bikes']
    vkm['Trucks_vkm'] = vkm['Trucks'] * 0.04 / 0.74 + vkm['Trucks'] * 0.48 / 7.95 + vkm['Trucks'] * 0.48 / 14
    vkm['Trains_VKM'] = vkm['Trains'] / 400 + (vkm['Cargo Trains'] / 4165 * 0.45)
    vkm['HST'] = vkm['HST'] / 472
    vkm_rail_pivoted = vkm[['Trains_VKM', 'regions']].pivot(columns='regions', values='Trains_VKM')
    vkm_rail_HST_pivoted = vkm[['HST', 'regions']].pivot(columns='regions', values='HST')
    vkm_rail_pivoted.columns = region_list
    vkm_rail_HST_pivoted.columns = region_list
    vkm['total_vkm'] = vkm['Buses_vkm'] + vkm['Cars_vkm'] + vkm['Trucks_vkm']
    vkm = vkm[['total_vkm', 'regions']]
    vkm_pivoted = vkm.pivot(columns='regions', values='total_vkm')
    vkm_pivoted.columns = region_list

    # ---------------------------------------------------------------- GDP and population
    gdp_cap = image['gdp_pc'].iloc[:, :-2].copy()
    urban_pop_df = image['urban_pop'].iloc[:, :-2].copy()
    rural_pop_df = image['rural_pop'].iloc[:, :-2].copy()
    gdp_cap.columns = region_list
    urban_pop_df.columns = region_list
    rural_pop_df.columns = region_list
    gdp_cap = gdp_cap.rename_axis("years")
    urban_pop_df = urban_pop_df.rename_axis("years")
    rural_pop_df = rural_pop_df.rename_axis("years")
    gdp_cap_new = gdp_cap
    rural_pop_df = rural_pop_df.rename(columns=REGION_RENAME)
    urban_pop_df = urban_pop_df.rename(columns=REGION_RENAME)
    urban_population = urban_pop_df.sort_index(axis=1)
    rural_population = rural_pop_df.sort_index(axis=1)

    # ---------------------------------------------------------------- HDI
    hdi = static['hdi'].reset_index()
    hdi = hdi.drop(columns=['Area', 'ISO3', 'ISOCode'])
    IMAGE_hdi = hdi.groupby('IMAGE-region').mean(numeric_only=True)
    IMAGE_hdi = IMAGE_hdi.reindex(columns=list(range(1970, 2101)))
    IMAGE_hdi = IMAGE_hdi.interpolate(method='linear', axis=1)
    IMAGE_hdi_transposed = IMAGE_hdi.T.rename(columns=REGION_RENAME)
    IMAGE_hdi_transposed = IMAGE_hdi_transposed.drop(index=1970)

    # ---------------------------------------------------------------- land and urban area
    area = static['area'].reset_index()
    area = area.drop(columns=['Cntry_name', 'eFUA_name', 'GRIP-region', 'R10'])
    IMAGE_total_area = area.groupby('IMAGE-region')['FUA_total_area'].sum()
    area_clean = area.dropna()
    IMAGE_urban_share = area_clean.groupby('IMAGE-region').sum(numeric_only=True)
    IMAGE_urban_share = IMAGE_urban_share.drop(columns=['FUA_area', 'FUA_urban', 'FUA_p_2015'])
    IMAGE_urban_share = IMAGE_urban_share.div(IMAGE_urban_share['FUA_total_area'], axis=0)
    IMAGE_urban_share = IMAGE_urban_share.drop(columns=['FUA_total_area'])
    IMAGE_urban_share = IMAGE_urban_share.reindex(columns=list(range(1870, 2101)))
    IMAGE_urban_share = IMAGE_urban_share.interpolate(method='linear', axis=1)
    subset = IMAGE_urban_share[range(1950, 2101)].copy()
    smoothed = subset.apply(lambda col: col.rolling(window=20, center=True, min_periods=1).mean(), axis=1)
    IMAGE_urban_share[smoothed.columns] = smoothed
    IMAGE_urban_share = anc('urban_share', IMAGE_urban_share, axis=1, fade=10)
    IMAGE_rural_share = 1 - IMAGE_urban_share
    IMAGE_urban_area = IMAGE_urban_share.mul(IMAGE_total_area, axis=0)
    IMAGE_rural_area = IMAGE_rural_share.mul(IMAGE_total_area, axis=0)
    ua = IMAGE_urban_area.loc[:, 1971:2100].T.rename(columns=REGION_RENAME).sort_index(axis=1)
    ra = IMAGE_rural_area.loc[:, 1971:2100].T.rename(columns=REGION_RENAME).sort_index(axis=1)
    urban_pop_density = urban_population * 1000000 / ua
    rural_pop_density = rural_population * 1000000 / ra

    # ---------------------------------------------------------------- urban / rural GDP
    rural_share = rural_population / (rural_population + urban_population)
    urban_share = 1 - rural_share
    gdp_total = gdp_cap_new * ((rural_population + urban_population) * 1000000)
    gdp_urban_share = urban_share.map(lambda x: 1.0267 * x + 0.0412)
    gdp_urban_share = gdp_urban_share.clip(upper=0.995)
    gdp_rural_share = 1 - gdp_urban_share
    pop_u_mil = (urban_population * 1000000).replace(0, 1e-9)
    pop_r_mil = (rural_population * 1000000).replace(0, 1e-9)
    initial_gdp_urban_total = gdp_total * gdp_urban_share
    initial_gdp_rural_total = gdp_total * gdp_rural_share
    initial_gdp_urban_cap = initial_gdp_urban_total / pop_u_mil
    initial_gdp_rural_cap = initial_gdp_rural_total / pop_r_mil
    urban_floor_cap = (initial_gdp_urban_cap.cummax() * 0.75).fillna(0)
    rural_floor_cap = (initial_gdp_rural_cap.cummax() * 0.75).fillna(0)
    min_gdp_urban = urban_floor_cap * pop_u_mil
    min_gdp_rural = rural_floor_cap * pop_r_mil
    total_required = min_gdp_urban + min_gdp_rural
    is_unsolvable = total_required > gdp_total
    urban_solvable = initial_gdp_urban_total.clip(lower=min_gdp_urban, upper=gdp_total - min_gdp_rural)
    urban_unsolvable = gdp_total * (min_gdp_urban / (total_required + 1e-9))
    final_gdp_urban_total = pd.DataFrame(np.where(is_unsolvable, urban_unsolvable, urban_solvable),
                                         index=gdp_total.index, columns=gdp_total.columns)
    final_gdp_rural_total = gdp_total - final_gdp_urban_total
    gdp_urban_cap = final_gdp_urban_total / pop_u_mil
    gdp_rural_cap = final_gdp_rural_total / pop_r_mil

    # ---------------------------------------------------------------- urban / rural VKM
    vkm_urban_cap = gdp_urban_cap.map(lambda x: 0.1153 * x + 1637.4)
    vkm_urban_tot = vkm_urban_cap * urban_population * 1000000
    vkm_rural_cap = gdp_rural_cap.map(lambda x: 0.5603 * x + 78.578)
    vkm_rural_tot = vkm_rural_cap * rural_population * 1000000
    vkm_urban_share = vkm_urban_tot / (vkm_urban_tot + vkm_rural_tot)
    vkm_rural_share = 1 - vkm_urban_share
    vkm_urban_IMAGE_cap = vkm_pivoted * vkm_urban_share / (urban_population * 1000000)
    vkm_rural_IMAGE_cap = vkm_pivoted * vkm_rural_share / (rural_population * 1000000)

    sorted_IMAGE_hdi = IMAGE_hdi_transposed.sort_index(axis=1)
    sorted_IMAGE_hdi = sorted_IMAGE_hdi.loc[sorted_IMAGE_hdi.index <= 2100]
    sorted_urban_population = urban_population.sort_index(axis=1)
    sorted_rural_population = rural_population.sort_index(axis=1)
    sorted_urban_pop_density = urban_pop_density.sort_index(axis=1)
    sorted_rural_pop_density = rural_pop_density.sort_index(axis=1)
    sorted_gdp_urban_cap = gdp_urban_cap.sort_index(axis=1)
    sorted_gdp_rural_cap = gdp_rural_cap.sort_index(axis=1)
    sorted_vkm_urban_cap = vkm_urban_IMAGE_cap.sort_index(axis=1)
    sorted_vkm_rural_cap = vkm_rural_IMAGE_cap.sort_index(axis=1)
    sorted_vkm_rail_tot = vkm_rail_pivoted.sort_index(axis=1)
    sorted_vkm_HST_rail_tot = vkm_rail_HST_pivoted.sort_index(axis=1)

    # ---------------------------------------------------------------- road area
    def rural_roads(x1, x2):
        return 0.000317871 + (-6.55403e-5 * np.log(x1)) + (x2 * 5.52978e-9)

    def urban_roads(x1, x2, x3):
        return 0.000118208 + (-1.37056e-5 * np.log(x1)) + (x2 * 2.56944e-9) + (x3 * 3.30002e-10)

    actual_rural_road_area_2024 = data_2024.loc['rural_roads']
    actual_urban_road_area_2024 = data_2024.loc['urban_roads']
    sorted_rural_population_2024 = sorted_rural_population.loc[2024]
    sorted_urban_population_2024 = sorted_urban_population.loc[2024]
    rural_road_cap = rural_roads(sorted_rural_pop_density, sorted_gdp_rural_cap)
    urban_road_cap = urban_roads(sorted_urban_pop_density, sorted_vkm_urban_cap, sorted_gdp_urban_cap)
    actual_rural_road_cap_2024 = actual_rural_road_area_2024 / (sorted_rural_population_2024 * 1000000)
    actual_urban_road_cap_2024 = actual_urban_road_area_2024 / (sorted_urban_population_2024 * 1000000)

    min_pos = _min_positive(rural_road_cap)
    min_pos = pd.Series(gaussian_filter1d(np.asarray(min_pos, float), sigma=5), index=min_pos.index)
    for col in rural_road_cap.columns:
        s = rural_road_cap[col]
        rural_road_cap[col] = min_pos.reindex(s.index) if (s < 0).any() else s
    min_pos = _min_positive(urban_road_cap)
    min_pos = pd.Series(gaussian_filter1d(np.asarray(min_pos, float), sigma=5), index=min_pos.index)
    for col in urban_road_cap.columns:
        s = urban_road_cap[col]
        urban_road_cap[col] = min_pos.reindex(s.index) if (s < 0).any() else s
    sm = urban_road_cap.apply(lambda col: pd.Series(gaussian_filter1d(np.asarray(col, float), sigma=1),
                                                    index=col.index), axis=0)
    sm.index = urban_road_cap.index
    sm.columns = urban_road_cap.columns
    urban_road_cap = sm
    rural_road_cap = anc('rural_road_cap', rural_road_cap, fade=3, ratio_tol=0.05)
    urban_road_cap = anc('urban_road_cap', urban_road_cap, fade=3, ratio_tol=0.05)
    rural_adjustment_factor = actual_rural_road_cap_2024 / rural_road_cap.loc[2024]
    urban_adjustment_factor = actual_urban_road_cap_2024 / urban_road_cap.loc[2024]
    rural_road_cap_adjusted = rural_road_cap * rural_adjustment_factor
    urban_road_cap_adjusted = urban_road_cap * urban_adjustment_factor
    rural_road_area = rural_road_cap_adjusted * (sorted_rural_population * 1000000)
    urban_road_area = urban_road_cap_adjusted * (sorted_urban_population * 1000000)

    # decline prevention: declines are booked as obsolete (hibernating) area
    adjusted_rural_road_area = _sticky(rural_road_area)
    adjusted_urban_road_area = _sticky(urban_road_area)
    obsolete_road_rural_area = adjusted_rural_road_area - rural_road_area
    obsolete_road_urban_area = adjusted_urban_road_area - urban_road_area
    obs_tot = {'obsolete_road_rural_area': obsolete_road_rural_area,
               'obsolete_road_urban_area': obsolete_road_urban_area}
    _process_obsolete(obs_tot)
    _fix_obsolete_columns(obsolete_road_rural_area)
    _fix_obsolete_columns(obsolete_road_urban_area)
    if A is not None:
        for n, df in obs_tot.items():
            A.in_place(f'roads:{n}', df)
    adjusted_rural_road_area = adjusted_rural_road_area - obsolete_road_rural_area
    adjusted_urban_road_area = adjusted_urban_road_area - obsolete_road_urban_area

    # ---------------------------------------------------------------- parking
    # NOTE(v2.321): parking follows the regression road area per capita BEFORE the 2024
    # calibration and the decline rule (no obsolete parking).
    rural_parking_cap = rural_road_cap.map(lambda x: 0.0137 * x - 0.000000008)
    urban_parking_cap = urban_road_cap.map(lambda x: 0.1143 * x - 0.000000002)
    actual_rural_parking_area_2024 = data_2024.loc['rural_parking_area']
    actual_urban_parking_area_2024 = data_2024.loc['urban_parking']
    rural_parking_adj = actual_rural_parking_area_2024 / (rural_parking_cap.loc[2024] * (sorted_rural_population_2024 * 1000000))
    urban_parking_adj = actual_urban_parking_area_2024 / (urban_parking_cap.loc[2024] * (sorted_urban_population_2024 * 1000000))
    rural_parking_area = rural_parking_cap * (sorted_rural_population * 1000000) * rural_parking_adj / 1000000
    urban_parking_area = urban_parking_cap * (sorted_urban_population * 1000000) * urban_parking_adj / 1000000
    rural_paving_share = sorted_gdp_rural_cap.map(lambda x: 0.1244 * math.log(x) - 0.789)
    urban_paving_share = sorted_gdp_urban_cap.map(lambda x: 0.151 * math.log(x) - 0.7656)
    parking = {
        'urban_parking_paved': urban_parking_area * urban_paving_share,
        'urban_parking_unpaved': urban_parking_area * (1 - urban_paving_share),
        'rural_parking_paved': rural_parking_area * rural_paving_share,
        'rural_parking_unpaved': rural_parking_area * (1 - rural_paving_share),
    }

    # ---------------------------------------------------------------- road types (HDI)
    new_HDI = np.arange(0.00, 1.01, 0.01)
    bins = np.arange(0, 1.01, 0.01)
    labels = [f"{round(bins[i], 1)}-{round(bins[i + 1] - 0.01, 2)}" for i in range(len(bins) - 1)]
    type_share = {}
    for loc, table in (('urban', static['urban_road_types']), ('rural', static['rural_road_types'])):
        ext = pd.DataFrame(table).reindex(new_HDI).interpolate(method="linear")
        cols = [c for c in ext.columns if '_share' in c]
        type_share[loc] = _bin_lookup(sorted_IMAGE_hdi, ext, cols, bins, labels)
    # ---------------------------------------------------------------- paving per type (GDP)
    paved_share = {}
    for loc, table, gdp, top in (('urban', static['urban_paving_types'], sorted_gdp_urban_cap, 150000),
                                 ('rural', static['rural_paving_types'], sorted_gdp_rural_cap, 200000)):
        new_GDP = np.arange(0, top, 1000)
        ext = pd.DataFrame(table).reindex(new_GDP).interpolate(method="linear")
        gbins = np.arange(0, top, 1000)
        glabels = [f"{round(gbins[i], 1)}-{round(gbins[i + 1] - 1000, 2)}" for i in range(len(gbins) - 1)]
        # urban and rural paving ratchet on the high-water mark GDP per capita (v2.302),
        # clipped to the last bin (v2.304)
        gmax = gdp.cummax().clip(upper=gbins[-1])
        cols = [c for c in ext.columns if 'Paved' in c]
        paved_share[loc] = _bin_lookup(gmax, ext, cols, gbins, glabels)

    adj_area = {'urban': adjusted_urban_road_area, 'rural': adjusted_rural_road_area}
    obs_area = {'urban': obsolete_road_urban_area, 'rural': obsolete_road_rural_area}
    road_frames = {}   # v2.321 names, in the order of its smoothing list
    order = []
    for kind in ('active', 'obsolete'):
        for loc, short in (('urban', 'u'), ('rural', 'r')):
            for pav in ('paved', 'unpaved'):
                for rt in ['local', 'cycle', 'informal', 'motorway', 'pedestrian', 'primary', 'secondary', 'tertiary']:
                    share = type_share[loc][f'{rt}_share']
                    base = (share * adj_area[loc]) if kind == 'active' else (share * obs_area[loc])
                    ps = paved_share[loc][f'Paved share {rt}']
                    name = f"{short}_area_{pav}_{'obsolete_' if kind == 'obsolete' else ''}{rt}"
                    road_frames[name] = base * (ps if pav == 'paved' else (1 - ps))
                    order.append(name)
    # 5-year centred smoothing of every road-type area (edges keep the original value)
    for name in order:
        df = road_frames[name]
        for col in df.columns:
            original = df[col].copy()
            df[col] = df[col].rolling(window=5, center=True).mean()
            df[col] = df[col].fillna(original)
    if A is not None:
        for k, name in enumerate(order):
            A.in_place(f'roadarea_{k}', road_frames[name], fade=2)

    # ---------------------------------------------------------------- urban rail
    # NOTE(v2.321): 2.718**x is used instead of exp(x)
    urban_rail_cap = 2.718 ** -2.048095 * (sorted_IMAGE_hdi ** 8.0777) / (sorted_urban_pop_density ** 0.5885)
    actual_urban_rail_2024 = data_2024.loc['urban_rail']
    urban_rail_adj = actual_urban_rail_2024 / (urban_rail_cap.loc[2024] * (sorted_urban_population_2024 * 1000000))
    urban_rail_length = urban_rail_cap * (sorted_urban_population * 1000000) * urban_rail_adj

    # ---------------------------------------------------------------- rail (VKM-linked, dynamic elasticity)
    sorted_vkm_rail_tot.loc[2020] = sorted_vkm_rail_tot.loc[2019]
    sorted_vkm_rail_tot.loc[2021] = sorted_vkm_rail_tot.loc[2022]
    sorted_vkm_HST_rail_tot.loc[2020] = sorted_vkm_HST_rail_tot.loc[2019]
    sorted_vkm_HST_rail_tot.loc[2021] = sorted_vkm_HST_rail_tot.loc[2022]
    vkm_data = sorted_vkm_rail_tot.T
    vkm_data.columns = vkm_data.columns.astype(str)
    MAX_CHANGE, LOOKAHEAD, DECLINE_LAG, DECLINE_WINDOW = 0.03, 10, 5, 10
    MIN_EL, MAX_EL, MIDPOINT, STEEPNESS = 0.1, 0.6, 0.03, 200

    def elasticity(g):
        return MIN_EL + (MAX_EL - MIN_EL) / (1 + np.exp(-STEEPNESS * (g - MIDPOINT)))

    HST_share = (sorted_vkm_HST_rail_tot / sorted_vkm_rail_tot).fillna(0)
    rail_lengths_df = static['rail_lengths'].copy()
    rail_lengths_df.columns = rail_lengths_df.columns.astype(str)
    backlog = pd.Series(0.0, index=rail_lengths_df.index)
    for year in range(2024, 2101):
        ys, ps = str(year), str(year - 1)
        st = A.rail_state(year) if A is not None else None
        if st is not None:
            rail_lengths_df[ys] = st[0].reindex(rail_lengths_df.index)
            backlog = st[1].reindex(rail_lengths_df.index)
            continue
        L_prev = rail_lengths_df[ps]
        future_year = min(year + LOOKAHEAD, 2100)
        years_ahead = max(1, future_year - year)
        VKM_curr = vkm_data[ys]
        VKM_future = vkm_data[str(future_year)]
        g = ((VKM_future - VKM_curr) / VKM_curr.replace(0, np.nan)) / years_ahead
        g = g.fillna(0)
        el = elasticity(g)
        active = np.clip(g, 0, None)
        backlog = np.where(active > 0, backlog, 0)
        backlog = pd.Series(backlog, index=L_prev.index)
        desired = (L_prev * active * el) + backlog
        actual_build = np.minimum(desired, L_prev * MAX_CHANGE)
        backlog = desired - actual_build
        min_vkm_year = int(vkm_data.columns.min())
        lag_year = max(year - DECLINE_LAG, min_vkm_year)
        win_start = max(lag_year - DECLINE_WINDOW, min_vkm_year)
        V_lag, V_start = vkm_data[str(lag_year)], vkm_data[str(win_start)]
        sustained = V_lag < V_start
        n_dec = lag_year - win_start
        if n_dec > 0:
            dec_rate = (V_lag - V_start) / V_start.replace(0, np.nan) / n_dec
        else:
            dec_rate = pd.Series(0, index=V_lag.index)
        dec_rate = dec_rate.fillna(0)
        active_dec = np.where((active == 0) & sustained, dec_rate, 0)
        dec = np.maximum(L_prev * active_dec * MIN_EL, -L_prev * MAX_CHANGE)
        rail_lengths_df[ys] = L_prev + actual_build + dec
        if A is not None:
            A.save_rail_state(year, rail_lengths_df[ys], backlog)
    for year in range(1995, 1971, -1):
        ys, ps = str(year), str(year - 1)
        L_t = rail_lengths_df[ys]
        g = ((vkm_data[ys] - vkm_data[ps]) / vkm_data[ps].replace(0, np.nan)).fillna(0)
        L_prev_calc = L_t / (1 + g * elasticity(g))
        growth = L_t - L_prev_calc
        cap = L_t * MAX_CHANGE
        rail_lengths_df[ps] = L_t - np.clip(growth, -cap, cap)
    L_1972, L_1971 = rail_lengths_df['1972'], rail_lengths_df['1971']
    g7172 = ((L_1972 - L_1971) / L_1971.replace(0, np.nan)).fillna(0)
    rail_lengths_df['1970'] = L_1971 / (1 + g7172)
    final_df = rail_lengths_df[sorted(rail_lengths_df.columns, key=int)]
    rail_length = final_df.T
    rail_length = rail_length.iloc[1:]
    rail_length.index = pd.Index(pd.to_numeric(rail_length.index, errors='coerce').astype('Int64'))

    def backcast_linear(df, region, anchor_year, start_year=None, min_value=0.01):
        out = df.sort_index().copy()
        if start_year is None:
            start_year = out.index.min()
        y = out[region].astype(float)
        post = (out.index >= anchor_year) & y.notna()
        x_post = out.index[post].values.astype(float)
        y_post = y[post].values
        if len(x_post) < 2:
            nxt = y.loc[y.index > anchor_year].dropna()
            x_post = np.array([anchor_year, float(nxt.index[0])])
            y_post = np.array([y.loc[anchor_year], float(nxt.iloc[0])])
        slope, _ = np.polyfit(x_post, y_post, 1)
        anchor_val = y.loc[anchor_year]
        pre = out.index[(out.index < anchor_year) & (out.index >= start_year)].astype(float)
        if pre.size:
            out.loc[pre.astype(int), region] = np.clip(anchor_val - slope * (anchor_year - pre), min_value, None)
        return out

    # NOTE(v2.321): the slope of the high-speed-rail backcast is fitted on all years from
    # 2010, including projections.
    HST_share_adj = backcast_linear(HST_share, 'Japan', 2010)
    HST_share_adj = backcast_linear(HST_share_adj, 'Western Europe', 2010, start_year=1980)
    HST_share_adj = backcast_linear(HST_share_adj, 'Korea', 2010, start_year=1990)
    HST_share_adj = backcast_linear(HST_share_adj, 'China', 2010, start_year=2000)
    HST_length = rail_length * HST_share_adj
    HST_length = HST_length.rolling(window=10, min_periods=3, center=True).mean()
    HST_length = anc('HST_length', HST_length, fade=5)

    adjusted_rail_length = _sticky(rail_length)
    obsolete_rail_length = adjusted_rail_length - rail_length
    adjusted_HST_length = _sticky(HST_length, n_rows=len(rail_length), columns=list(rail_length.columns))
    # NOTE(v2.321): the second pass of the obsolete rule covers every obsolete frame that
    # exists at this point: the road totals, all 64 road-type obsolete frames and rail.
    second_pass = dict(obs_tot)
    second_pass.update({n: road_frames[n] for n in order if '_obsolete_' in n})
    second_pass['obsolete_rail_length'] = obsolete_rail_length
    _process_obsolete(second_pass)
    _fix_obsolete_columns(obsolete_rail_length)
    if A is not None:
        for n, df in second_pass.items():
            A.in_place(f'rail:{n}', df)
    adjusted_rail_length = adjusted_rail_length - obsolete_rail_length
    rail_length = adjusted_rail_length
    HST_length = adjusted_HST_length
    bridge_rail = adjusted_rail_length * data_2024.loc['rail_bridge_share']
    tunnel_rail = adjusted_rail_length * data_2024.loc['rail_tunnel_share']
    bridge_rail_obsolete = obsolete_rail_length * data_2024.loc['rail_bridge_share']
    tunnel_rail_obsolete = obsolete_rail_length * data_2024.loc['rail_tunnel_share']

    # ---------------------------------------------------------------- road bridges and tunnels
    ratio = {
        'rural_bridges': data_2024.loc['rural_bridges'] / actual_rural_road_area_2024,
        'rural_tunnels': data_2024.loc['rural_tunnels'] / actual_rural_road_area_2024,
        'urban_bridges': data_2024.loc['urban_bridges'] / actual_urban_road_area_2024,
        'urban_tunnels': data_2024.loc['urban_tunnels'] / actual_urban_road_area_2024,
    }
    sheets = static['bridtun_sheets']
    shares = {k: sheets[s].rename(index=REGION_RENAME) for k, s in
              (('rural_bridges', 'rur-bridge-share'), ('rural_tunnels', 'rur-tunnel-share'),
               ('urban_bridges', 'urb-bridge-share'), ('urban_tunnels', 'urb-tunnel-share'))}
    bt_frames = {}
    for kind in ('active', 'obsolete'):
        for loc in ('rural', 'urban'):
            for bt in ('bridges', 'tunnels'):
                base = adj_area[loc] if kind == 'active' else obs_area[loc]
                total = base * ratio[f'{loc}_{bt}']
                sh = shares[f'{loc}_{bt}']
                for col in sh.columns:
                    mult = sh[[col]].transpose()
                    mult.columns = sh.index
                    pre = 'obsolete_' if kind == 'obsolete' else ''
                    bt_frames[f"{pre}{loc}_road_{bt}_{col}"] = total.mul(mult.iloc[0], axis=1)

    # ---------------------------------------------------------------- material intensities (roads)
    mi_road, permanent = _road_material_intensity(static, road_frames, settings)

    # ---------------------------------------------------------------- assemble elements
    res = PhysicalResult(regions=sorted(region_list), image_order=list(region_list))
    weib = static['weibull']
    full_time_index = range(START_YEAR, END_YEAR + 1)
    stock_years = list(range(FIRST_YEAR_GRID, END_YEAR + 1))

    def weibull_params(cls_prefix, i, shift_on):
        start_scale = weib.loc[f'{cls_prefix} {i}', 'scale']
        start_shape = weib.loc[f'{cls_prefix} {i}', 'shape']
        tmax = 10 if cls_prefix == 'Road Class' else 9
        target = max(1, i - settings.slowing_class_shift) if (shift_on and 2 <= i <= tmax) else i
        t_scale = weib.loc[f'{cls_prefix} {target}', 'scale']
        t_shape = weib.loc[f'{cls_prefix} {target}', 'shape']
        sc = _dynamic_series(start_scale, t_scale, full_time_index, start_year=settings.lifetime_ramp_start,
                             end_year=settings.lifetime_ramp_end)
        sh = _dynamic_series(start_shape, t_shape, full_time_index, start_year=settings.lifetime_ramp_start,
                             end_year=settings.lifetime_ramp_end)
        idx_ = pd.Index(stock_years)
        sh = sh.reindex(idx_, method='pad').bfill().to_numpy()
        sc = sc.reindex(idx_, method='pad').bfill().to_numpy()
        return ('weibull', sh, sc)

    def rail_params(row):
        start, end = static['lifetime_grid'].loc[row, ['start', 'end']].values
        y0, y1 = settings.lifetime_ramp_start, settings.lifetime_ramp_end
        means = []
        for y in stock_years:
            if y < y0:
                means.append(start)
            elif y <= y1:
                means.append(start + (end - start) * ((y - y0) / (y1 - y0)))
            else:
                means.append(end)
        means = np.asarray(means, dtype=float)
        return ('foldnorm', means, means * RAIL_STDEV_MULT)

    road_mi_key = {}
    for loc, short in (('urban', 'u'), ('rural', 'r')):
        for pav in ('paved', 'unpaved'):
            for rt in ROAD_TYPES:
                if pav == 'unpaved' and rt == 'motorway':
                    continue          # unpaved motorways are not modelled (no material data)
                el = f'{loc}_{rt}_{pav}'
                key = f'{short}_area_{pav}_{rt}'
                stock = _stock_tail(road_frames[key])
                stock[stock < 0] = 0
                res.stocks[el] = stock
                res.lifetimes[el] = weibull_params('Road Class', ROAD_CLASS[loc][rt], settings.slowing_road_class)
                road_mi_key[el] = key
                obs = f'obsolete_{el}'
                res.stocks[obs] = _stock_tail(road_frames[f'{short}_area_{pav}_obsolete_{rt}'])
                res.lifetimes[obs] = weibull_params('Road Class', OBSOLETE_ROAD_CLASS, settings.slowing_road_class)
                road_mi_key[obs] = key
                res.obsolete_of[el] = obs
                res.permanent_aggregate[el] = permanent[key]
            el = f'{loc}_parking_{pav}'
            stock = _stock_tail(parking[el])
            stock[stock < 0] = 0
            res.stocks[el] = stock
            res.lifetimes[el] = weibull_params('Road Class', ROAD_CLASS[loc]['parking'], settings.slowing_road_class)
            road_mi_key[el] = f'{short}_area_{pav}_local'
    for loc in ('urban', 'rural'):
        for bt, colmap, sing in (('bridges', BRIDGE_SHARE_COL, 'bridge'), ('tunnels', TUNNEL_SHARE_COL, 'tunnel')):
            for rt in ROAD_TYPES:
                el = f'{loc}_{sing}_{rt}'
                src = f'{loc}_road_{bt}_{colmap[rt]}'
                res.stocks[el] = _stock_tail(bt_frames[src], int_index=False)
                res.lifetimes[el] = weibull_params('Bridge Class', BRIDGE_CLASS[loc][rt], settings.slowing_bridge_class)
                road_mi_key[el] = f'road_{bt}_{rt}'
                obs = f'obsolete_{el}'
                res.stocks[obs] = _stock_tail(bt_frames[f'obsolete_{src}'], int_index=False)
                res.lifetimes[obs] = weibull_params('Bridge Class', OBSOLETE_BRIDGE_CLASS, settings.slowing_bridge_class)
                road_mi_key[obs] = f'road_{bt}_{rt}'
                res.obsolete_of[el] = obs
    rail_stock = {'total_rail': rail_length, 'rail_bridge': bridge_rail, 'rail_tunnel': tunnel_rail,
                  'total_HST': HST_length, 'total_urban_rail': urban_rail_length,
                  'obsolete_total_rail': obsolete_rail_length, 'obsolete_rail_bridge': bridge_rail_obsolete,
                  'obsolete_rail_tunnel': tunnel_rail_obsolete}
    mi_rail = _rail_material_intensity(static)
    for el, (row, cat) in RAIL_ELEMENTS.items():
        res.stocks[el] = _stock_tail(rail_stock[el])
        res.lifetimes[el] = rail_params(row)
        res.mi[el] = mi_rail[cat]
    for obs, (active, row, cat) in RAIL_OBSOLETE.items():
        res.stocks[obs] = _stock_tail(rail_stock[obs])
        res.lifetimes[obs] = rail_params(row)
        res.mi[obs] = mi_rail[cat]
        res.obsolete_of[active] = obs
    for el, key in road_mi_key.items():
        res.mi[el] = mi_road.xs(key, level=2)

    res.drivers = {
        'urban_population': sorted_urban_population, 'rural_population': sorted_rural_population,
        'urban_pop_density': sorted_urban_pop_density, 'rural_pop_density': sorted_rural_pop_density,
        'gdp_urban_cap': sorted_gdp_urban_cap, 'gdp_rural_cap': sorted_gdp_rural_cap,
        'vkm_urban_cap': sorted_vkm_urban_cap, 'vkm_rural_cap': sorted_vkm_rural_cap,
        'vkm_rail': sorted_vkm_rail_tot, 'vkm_hst': sorted_vkm_HST_rail_tot, 'hdi': sorted_IMAGE_hdi,
        'urban_road_cap': urban_road_cap_adjusted, 'rural_road_cap': rural_road_cap_adjusted,
        'gdp_cap': gdp_cap,
    }
    return res


def _road_material_intensity(static, road_frames, settings):
    """Road, parking, bridge and tunnel material intensities per cohort, region and
    element key (v2.321 'MATERIALS-Intensity calculation'), and the permanent road-base
    aggregate per road key."""
    mat_int = static['mat_int']
    shares = {}
    for road_type, road_group in static['materials_shares'].groupby('Road_type'):
        for region_type, region_group in road_group.groupby('Region_type'):
            for paving_type, paving_group in region_group.groupby('Paving_type'):
                g = paving_group.iloc[:, 3:].copy()
                g.index = g.index.str.split('_').str[-1]
                shares[f"m_{road_type[:3]}_{region_type[:3]}_{paving_type[:3]}"] = g
    mapping = {}
    for short, loc in (('u', 'urb'), ('r', 'rur')):
        for pav, p3 in (('paved', 'pav'), ('unpaved', 'unp')):
            for rt in ['local', 'cycle', 'informal', 'motorway', 'pedestrian', 'primary', 'secondary', 'tertiary']:
                if pav == 'unpaved' and rt == 'motorway':
                    continue
                mapping[f'{short}_area_{pav}_{rt}'] = shares[f'm_{rt[:3]}_{loc}_{p3}']

    # area x material share, per material (v2.321 multiply_area_with_material)
    material_dict = {}
    for area_name, mdf in mapping.items():
        area_df = road_frames[area_name]
        for mat, m_row in mdf.iterrows():
            out = area_df.copy()
            for col in out.select_dtypes(include=['number']).columns:
                out[col] *= m_row[col]
            material_dict.setdefault(mat, {})[area_name] = out
    road_class_map = {'motorway': 1, 'primary': 2, 'secondary': 3, 'tertiary': 4,
                      'cycle': 5, 'informal': 5, 'local': 5, 'pedestrian': 5}

    def mi_row(rc, material):
        row = mat_int.loc[rc]
        f = row[row['material'] == material]
        return f

    result = {}
    for material in ['asphalt', 'brick', 'concrete', 'metal', 'stone', 'wood']:
        result[material] = {}
        for key, df in material_dict.get(material, {}).items():
            rc = road_class_map.get(key.split('_')[-1])
            if rc is None or rc not in mat_int.index:
                continue
            f = mi_row(rc, material)
            if f.empty:
                continue
            # NOTE(v2.321): multiplied by position (region columns of the intensity table)
            result[material][key] = df.multiply(f.drop(columns='material').values, axis=1)
    factors = {'brick': 0.0381, 'stone': 0.2705, 'concrete': 0.6913}
    for key, df in material_dict.get('pavingstone', {}).items():
        rc = road_class_map.get(key.split('_')[-1])
        if rc is None or rc not in mat_int.index:
            continue
        for material, factor in factors.items():
            f = mi_row(rc, material)
            vals = (pd.DataFrame(0, index=[rc], columns=mat_int.columns.drop('material')).values
                    if f.empty else f.drop(columns='material').fillna(0).values)
            contrib = (df * factor).multiply(vals, axis=1)
            if key in result[material]:
                result[material][key] += contrib
            else:
                result[material][key] = contrib

    def aggregate_sum(sources):
        summed = {}
        for src in sources:
            for key, df in material_dict.get(src, {}).items():
                rc = road_class_map.get(key.split('_')[-1])
                if rc is None or rc not in mat_int.index:
                    continue
                f = mi_row(rc, 'aggregate')
                vals = (pd.DataFrame(0, index=[rc], columns=mat_int.columns.drop('material')).values
                        if f.empty else f.drop(columns='material').fillna(0).values)
                prod = df.multiply(vals, axis=1)
                summed[key] = prod if key not in summed else summed[key] + prod
        return summed
    # every aggregate-bearing surface material contributes its own aggregate base
    result['aggregate'] = aggregate_sum(['asphalt', 'brick', 'concrete', 'pavingstone', 'stone'])

    def divide(res_dict):
        rows = []
        for material, d in res_dict.items():
            for key, df in d.items():
                m = df.reset_index().melt(id_vars=['index'], var_name='region', value_name='value')
                m = m.rename(columns={'index': 'year'})
                m['material'] = material
                m['second_key'] = key
                rows.append(m)
        comb = pd.concat(rows)
        piv = comb.pivot_table(index=['year', 'region', 'second_key'], columns='material', values='value')
        parts = {}
        for key in piv.index.get_level_values('second_key').unique():
            sub = piv.xs(key, level='second_key')
            area = road_frames[key].reset_index().melt(id_vars=['index'], var_name='region', value_name='value')
            area = area.rename(columns={'index': 'year'}).set_index(['year', 'region'])
            area = area.reindex(sub.index).fillna(1)
            d = sub.divide(area['value'], axis=0)
            d['second_key'] = key
            parts[key] = d.set_index('second_key', append=True)
        return parts

    paved = divide(result)
    final_divided = pd.concat(paved).sort_index().reset_index(level=0, drop=True)
    unpaved = divide({'aggregate': aggregate_sum(['unpaved - construction'])})
    combined_mi = pd.concat([final_divided, pd.concat(list(unpaved.values()), axis=0)], axis=0)

    share = settings.permanent_agg_share
    permanent_aggregates = combined_mi['aggregate'] * share * 1000000
    combined_mi['aggregate'] = combined_mi['aggregate'] * (1 - share)

    # Permanent road-base aggregate: road area x permanent intensity, never decreasing (the base
    # stays when a road is upgraded or abandoned); its inflow is its increase. Two fixes relative
    # to v2.321:
    #  * where a road type has zero area its intensity is 0/0 = NaN. v2.321 then breaks the
    #    ratchet and reports a stock of 0 without any outflow (and can miscount the inflow after
    #    the gap). Such cells add no base here, so the stock keeps its earlier maximum.
    #  * v2.321 books the whole 1971 stock as 1971 inflow. Here the stock gets the same historic
    #    tail as every other stock (0 in 1911, linear to 1971), so 1971 has no spike.
    permanent = {}
    present = set(permanent_aggregates.index.get_level_values(2))
    for key in mapping:
        area = road_frames[key]
        model_years = [y for y in area.index if START_YEAR <= int(y) <= END_YEAR]
        if key not in present:      # no aggregate in this road type: no permanent base
            zero = _stock_tail(area.loc[model_years] * 0.0).fillna(0)
            permanent[key] = (zero, zero.copy())
            continue
        new = area.copy()
        for (year, region), value in permanent_aggregates.xs(key, level=2).items():
            new.loc[year, region] *= value
        new = new.sort_index().loc[model_years].fillna(0)
        new.iloc[:, :] = np.maximum.accumulate(new.to_numpy(dtype=float), axis=0)
        stock = _stock_tail(new)
        inflow = stock.diff().clip(lower=0).fillna(0)
        permanent[key] = (stock, inflow)

    combined_mi = combined_mi * 1000000
    combined_mi_bt = pd.concat([combined_mi, static['materials_infra_bt']]).fillna(0)
    combined_mi_bt['bricks'] += combined_mi_bt['brick']
    combined_mi_bt = combined_mi_bt.drop(columns=['brick'])
    # FIXED (vs v2.321): v2.321 adds 'metal' to 'steel' twice, doubling the steel of roads and
    # parking; here it is added once.
    combined_mi_bt['steel'] = combined_mi_bt.get('steel', 0) + combined_mi_bt.get('metal', 0)
    combined_mi_bt = combined_mi_bt.drop(columns=['metal'])
    full_index = pd.MultiIndex.from_product(
        [list(range(FIRST_YEAR_GRID, END_YEAR + 1)), list(combined_mi_bt.index.levels[1]),
         list(combined_mi_bt.index.levels[2])], names=combined_mi_bt.index.names)
    interp = _interpolate_mi(combined_mi_bt.reindex(full_index))
    interp = interp.rename(columns={'bricks': 'brick'})
    return interp, permanent


def _rail_material_intensity(static) -> dict:
    """Rail material intensity per cohort (v2.321: 1911 = 2000 values, linear 2000-2050,
    in float32 precision)."""
    mi = static['materials_infra']
    idx = pd.IndexSlice
    index = pd.MultiIndex.from_product([list(range(FIRST_YEAR_GRID, END_YEAR + 1)), list(mi.index.levels[1])])
    out = pd.DataFrame(index=index, columns=mi.columns)
    for cat in list(mi.index.levels[1]):
        first = mi.loc[idx[mi.index[0][0], cat], :]
        out.loc[idx[FIRST_YEAR_GRID, cat], :] = first
        out.loc[idx[mi.index.levels[0].min(), cat], :] = mi.loc[idx[mi.index.levels[0].min(), cat], :]
        out.loc[idx[mi.index.levels[0].max(), cat], :] = mi.loc[idx[mi.index.levels[0].max(), cat], :]
        out.loc[idx[:, cat], :] = (out.loc[idx[:, cat], :].astype('float32')
                                   .reindex(list(range(FIRST_YEAR_GRID, END_YEAR + 1)), level=0).interpolate())
    out = out.astype(float).rename(columns={'bricks': 'brick'})
    return {cat: out.xs(cat, level=1) for cat in mi.index.levels[1]}
