"""Prism models of the infrastructure sector (TRIPI v2.321).

InfrastructureStocks
    Stock-driven model with TRIPI's negative-inflow correction, precomputed survival
    tables (cohort- or period-based) and cohort-specific material intensities. Material
    flows are computed in the same step, so stock and outflow by cohort never have to be
    stored for all years. Like TRIPI it
      * nets the transfer of in-service infrastructure to the obsolete (hibernating)
        stock out of the in-service outflow (``to_obsolete``),
      * adds the permanent road-base aggregate (80 % of road aggregate, never replaced)
        to the material stock and inflow of the roads,
      * optionally reports material flows as a trailing moving average
        (``material_flow_smoothing``; 5 years in TRIPI, 1 = annual values).
    The infrastructure history starts in 1911; if the factory timeline starts later, the
    years before its start are computed in the first time step.

InfrastructureEndOfLife
    The TRIPI end-of-life cascade (collection, reuse, recycling, downcycling of rubble
    into road base, metal trade pool, stockpile) on the in-service demand and
    end-of-life supply of each year and region.
"""
import contextlib
import io

import numpy as np
import pandas as pd
import prism
import xarray as xr

from imagematerials.infrastructure.ce import cascade_parameters, ce_cascade, ce_check_balance
from imagematerials.model import COHORT, MATERIAL_TYPE, REGION, STOCK_TYPE, TIME

CE_FLOW_LABELS = ['demand', 'eol_supply', 'collected', 'uncollected', 'reuse_available',
                  'recycled_available', 'downcycled_out', 'downcycled_available', 'reuse',
                  'recycled_local', 'downcycled_in', 'imported', 'exported', 'trade_losses',
                  'available_other_sectors', 'process_losses', 'residual_disposal', 'out_of_system',
                  'stockpile_addition', 'stockpile_drawdown', 'stockpile_cumulative', 'virgin',
                  'virgin_avoided', 'demand_unmet_local']


def _q(values, template):
    """kg-quantified DataArray with the coordinates of template."""
    return prism.Q_(xr.DataArray(values, dims=template.dims, coords=template.coords), "kg")


@prism.interface
class InfrastructureStocks(prism.Model):
    """Physical and material stocks and flows of transport infrastructure."""

    Region: prism.Coords[REGION]
    Type: prism.Coords[STOCK_TYPE]
    Cohort: prism.Coords[COHORT]
    Time: prism.Coords[TIME]
    material: prism.Coords[MATERIAL_TYPE]

    stocks: xr.DataArray                       # (Time, Region, Type) target in-use stock, km2 or km
    survival: xr.DataArray                     # (Type, Time, Cohort) survival table
    material_intensities: xr.DataArray         # (Cohort, Region, Type, material) kg per km2 or km
    permanent_aggregate_stock: xr.DataArray    # (Time, Region, Type) kg, roads only
    permanent_aggregate_inflow: xr.DataArray   # (Time, Region, Type) kg, roads only
    infrastructure_settings: dict

    input_data: tuple[str] = ("stocks", "survival", "material_intensities", "permanent_aggregate_stock",
                              "permanent_aggregate_inflow", "infrastructure_settings")
    output_data: tuple[str] = ("inflow", "outflow", "to_obsolete", "stock", "inflow_materials",
                               "outflow_by_cohort_materials", "to_obsolete_materials",
                               "stock_by_cohort_materials", "inflow_materials_all", "outflow_materials_all")

    inflow_materials: prism.TimeVariable[REGION, STOCK_TYPE, MATERIAL_TYPE, "kg"] = prism.export()
    outflow_by_cohort_materials: prism.TimeVariable[REGION, STOCK_TYPE, MATERIAL_TYPE, "kg"] = prism.export()

    def compute_initial_values(self, time: prism.Timeline):
        dims3 = ("time", "Region", "Type")
        years = [int(y) for y in self.Time]
        self._years = years
        self._year_index = {y: i for i, y in enumerate(years)}
        types = list(self.Type)
        regions = list(self.Region)
        mats = list(self.material)
        settings = self.infrastructure_settings
        self._target = self.stocks.transpose(*dims3).to_numpy().astype(float)
        self._sf = self.survival.transpose("Type", "time", "Cohort").to_numpy().astype(float)
        mi = self.material_intensities.transpose("Cohort", "Region", "Type", "material").to_numpy()
        self._mi = np.nan_to_num(np.asarray(mi, dtype=float))   # TRIPI skips missing intensities
        agg = mats.index('aggregate')
        nT, nR, nK, nM = len(years), len(regions), len(types), len(mats)
        self._perm_stock = np.zeros((nT, nR, nK, nM))
        self._perm_inflow = np.zeros((nT, nR, nK, nM))
        self._perm_stock[..., agg] = self.permanent_aggregate_stock.transpose(*dims3).to_numpy()
        self._perm_inflow[..., agg] = self.permanent_aggregate_inflow.transpose(*dims3).to_numpy()
        obs_of = settings["obsolete_of"]
        self._pairs = [(types.index(a), types.index(o)) for a, o in obs_of.items()]
        self._obsolete_idx = sorted(types.index(o) for o in obs_of.values())
        self._window = max(1, int(settings.get("material_flow_smoothing", 1)))

        # state of the stock model
        self._inflow_hist = np.zeros((nT, nR, nK))
        self._factor = np.ones((nT, nR, nK))
        self._cohort_stock = np.zeros((nT, nR, nK))
        self._raw = {k: np.zeros((nT, nR, nK, nM)) for k in ("in", "out", "stock")}
        self._last = -1

        coords3 = {"time": years, "Region": regions, "Type": types}
        self.inflow = xr.DataArray(0.0, dims=dims3, coords=coords3)
        self.outflow = xr.DataArray(0.0, dims=dims3, coords=coords3)
        self.to_obsolete = xr.DataArray(0.0, dims=dims3, coords=coords3)
        self.stock = xr.DataArray(0.0, dims=dims3, coords=coords3)
        for da in (self.inflow, self.outflow, self.to_obsolete, self.stock):
            da.attrs["unit_by_type"] = settings.get("unit_by_type", {})
        coords4 = {**coords3, "material": mats}
        dims4 = dims3 + ("material",)
        self.stock_by_cohort_materials = prism.Q_(xr.DataArray(0.0, dims=dims4, coords=coords4), "kg")
        self.to_obsolete_materials = prism.Q_(xr.DataArray(0.0, dims=dims4, coords=coords4), "kg")
        # full-period material flows as plain arrays (kg) for reporting and the end-of-life model
        self.inflow_materials_all = xr.DataArray(0.0, dims=dims4, coords=coords4)
        self.outflow_materials_all = xr.DataArray(0.0, dims=dims4, coords=coords4)
        self._template = xr.DataArray(0.0, dims=("Region", "Type", "material"),
                                      coords={"Region": regions, "Type": types, "material": mats})

    # ---------------------------------------------------------------------------- one year
    def _step(self, ti):
        sf = self._sf                     # (K, T, C)
        s_target = self._target[ti]       # (R, K)
        if ti == 0:
            sf00 = sf[:, 0, 0]
            i_new = np.where(sf00 != 0, s_target / np.where(sf00 != 0, sf00, 1.0), 0.0)
            s_new = i_new * sf00
            o_new = i_new - s_new
            s_old = np.zeros((0,) + s_target.shape)
            o_old = np.zeros((0,) + s_target.shape)
        else:
            sf_t = np.transpose(sf[:, ti, :ti], (1, 0))[:, None, :]          # (c, 1, K)
            s_pre = self._inflow_hist[:ti] * sf_t * self._factor[:ti]
            o_old = self._cohort_stock[:ti] - s_pre
            total = s_pre.sum(axis=0)
            test = s_target - total
            neg = test < 0
            share = np.where(neg & (total != 0), -test / np.where(total != 0, total, 1.0), 0.0)
            o_old = o_old + s_pre * share
            self._factor[:ti] *= (1.0 - share)
            s_old = s_pre * (1.0 - share)
            sfmm = sf[:, ti, ti]
            i_new = np.where(neg, 0.0, np.where(sfmm != 0, test / np.where(sfmm != 0, sfmm, 1.0), 0.0))
            s_new = i_new * sfmm
            o_new = i_new * (1.0 - sfmm)
        self._inflow_hist[ti] = i_new
        self._cohort_stock[:ti] = s_old
        self._cohort_stock[ti] = s_new
        s_all = np.concatenate([s_old, s_new[None]], axis=0)
        o_all = np.concatenate([o_old, o_new[None]], axis=0)
        mi = self._mi[:ti + 1]
        self._raw["in"][ti] = i_new[..., None] * self._mi[ti]
        self._raw["out"][ti] = np.einsum("crk,crkm->rkm", o_all, mi)
        self._raw["stock"][ti] = np.einsum("crk,crkm->rkm", s_all, mi)
        self.inflow.values[ti] = i_new
        self.stock.values[ti] = s_all.sum(axis=0)
        gross_out = o_all.sum(axis=0)

        # material flows: trailing mean as in TRIPI, transfer to obsolete netted out
        lo = max(0, ti - self._window + 1)
        m_in = self._raw["in"][lo:ti + 1].mean(axis=0)
        m_out = self._raw["out"][lo:ti + 1].mean(axis=0)
        m_stock = self._raw["stock"][lo:ti + 1].mean(axis=0)
        to_obs_m = np.zeros_like(m_in)
        net_out = gross_out.copy()
        to_obs = np.zeros_like(gross_out)
        for a, o in self._pairs:
            to_obs_m[:, a] = m_in[:, o]
            to_obs[:, a] = i_new[:, o]
        m_out = m_out - to_obs_m
        net_out = net_out - to_obs
        m_in = m_in.copy()
        m_in[:, self._obsolete_idx] = 0.0                      # a transfer is not new demand
        m_in = m_in + self._perm_inflow[ti]
        m_stock = m_stock + self._perm_stock[ti]
        self.outflow.values[ti] = net_out
        self.to_obsolete.values[ti] = to_obs
        self.inflow_materials_all.values[ti] = m_in
        self.outflow_materials_all.values[ti] = m_out
        self.stock_by_cohort_materials.data.magnitude[ti] = m_stock
        self.to_obsolete_materials.data.magnitude[ti] = to_obs_m

    def compute_values(self, time: prism.Time):
        t = int(time.t)
        ti = self._year_index[t]
        while self._last < ti:
            self._last += 1
            self._step(self._last)
        self.inflow_materials[t] = _q(self.inflow_materials_all.values[ti], self._template)
        self.outflow_by_cohort_materials[t] = _q(self.outflow_materials_all.values[ti], self._template)


@prism.interface
class InfrastructureEndOfLife(prism.Model):
    """TRIPI end-of-life cascade for the in-service infrastructure of each region."""

    Region: prism.Coords[REGION]
    Time: prism.Coords[TIME]
    material: prism.Coords[MATERIAL_TYPE]

    infrastructure_settings: dict

    input_data: tuple[str] = ("infrastructure_settings", "inflow_materials_all", "outflow_materials_all")
    output_data: tuple[str] = ("ce_flows", "sum_inflow", "sum_outflow", "collected_materials",
                               "reusable_materials", "recyclable_materials", "losses_materials",
                               "virgin_materials")

    sum_inflow: prism.TimeVariable[REGION, MATERIAL_TYPE, "kg"] = prism.export()
    sum_outflow: prism.TimeVariable[REGION, MATERIAL_TYPE, "kg"] = prism.export()
    collected_materials: prism.TimeVariable[REGION, MATERIAL_TYPE, "kg"] = prism.export()
    reusable_materials: prism.TimeVariable[REGION, MATERIAL_TYPE, "kg"] = prism.export()
    recyclable_materials: prism.TimeVariable[REGION, MATERIAL_TYPE, "kg"] = prism.export()
    losses_materials: prism.TimeVariable[REGION, MATERIAL_TYPE, "kg"] = prism.export()
    virgin_materials: prism.TimeVariable[REGION, MATERIAL_TYPE, "kg"] = prism.export()

    def compute_initial_values(self, time: prism.Timeline):
        s = self.infrastructure_settings
        self._years = [int(y) for y in self.Time]
        self._regions = list(self.Region)
        self._mats = list(self.material)
        ce = s["ce"]
        self._first_year = int(ce["first_year"])
        rates = pd.DataFrame(ce["rates"]).set_index("material")
        # materials without end-of-life rates (e.g. after reindexing to a combined material
        # list) are not used in infrastructure and stay 0 in all end-of-life flows
        self._ce_mats = [m for m in self._mats if m in rates.index]
        self._par = cascade_parameters(self._years, len(self._regions), rates.loc[self._ce_mats],
                                       collection=ce["collection"],
                                       reuse_target=ce.get("reuse_target"), reuse_ramp=tuple(ce["reuse_ramp"]),
                                       recycling_target=ce.get("recycling_target"),
                                       recycling_ramp=tuple(ce["recycling_ramp"]))
        self._active = s["active_types"]
        self.ce_flows = xr.DataArray(
            0.0, dims=("flow", "time", "Region", "material"),
            coords={"flow": CE_FLOW_LABELS, "time": self._years, "Region": self._regions, "material": self._mats})
        self.ce_flows.attrs["units"] = "kg"
        self._template = xr.DataArray(0.0, dims=("Region", "material"),
                                      coords={"Region": self._regions, "material": self._mats})
        self._stockpile = np.zeros((len(self._regions), len(self._mats)))

    def compute_values(self, time: prism.Time, inflow_materials_all, outflow_materials_all):
        t = int(time.t)
        ti = self._years.index(t)
        if t >= self._first_year:
            # the stock model has computed year t already (it runs first in the factory)
            src = inflow_materials_all.sel(time=t, Type=self._active)
            dem = np.nan_to_num(src.sum("Type").transpose("Region", "material").to_numpy())
            src = outflow_materials_all.sel(time=t, Type=self._active)
            out = np.nan_to_num(src.sum("Type").transpose("Region", "material").to_numpy())
            out = np.clip(out, 0.0, None)
            col = {m: self._mats.index(m) for m in self._ce_mats}
            D = {m: dem[None, :, col[m]] for m in self._ce_mats}
            S = {m: out[None, :, col[m]] for m in self._ce_mats}
            par = {m: {k: (v[ti:ti + 1] if isinstance(v, np.ndarray) and v.ndim == 2 else v)
                       for k, v in self._par[m].items()} for m in self._ce_mats}
            flows, _ = ce_cascade(D, S, par, global_trade=True, drawdown=False, mode="sequential")
            with contextlib.redirect_stdout(io.StringIO()):
                ce_check_balance(flows, par)
            for m in self._ce_mats:
                self._stockpile[:, col[m]] += flows["stockpile_addition"][m][0]
                flows["stockpile_cumulative"][m] = self._stockpile[None, :, col[m]].copy()
            for f, lab in enumerate(CE_FLOW_LABELS):
                for m in self._ce_mats:
                    self.ce_flows.values[f, ti, :, col[m]] = flows[lab][m][0]
        fl = {lab: self.ce_flows.values[f, ti] for f, lab in enumerate(CE_FLOW_LABELS)}
        self.sum_inflow[t] = _q(fl["demand"], self._template)
        self.sum_outflow[t] = _q(fl["eol_supply"], self._template)
        self.collected_materials[t] = _q(fl["collected"], self._template)
        self.reusable_materials[t] = _q(fl["reuse_available"], self._template)
        self.recyclable_materials[t] = _q(fl["recycled_available"] + fl["downcycled_out"], self._template)
        self.losses_materials[t] = _q(fl["uncollected"] + fl["residual_disposal"] + fl["process_losses"],
                                      self._template)
        self.virgin_materials[t] = _q(fl["virgin"], self._template)
