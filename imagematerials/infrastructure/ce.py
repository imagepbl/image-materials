"""Circular-economy (end-of-life) cascade of the infrastructure sector.

``ce_cascade`` and ``ce_check_balance`` are copied verbatim from TRIPI
(``ELMA/ce_core.py`` v1.0, itself a verbatim copy of infra_materials-v2.315 lines
4630-4832, used unchanged by v2.316-v2.321), so this module does exactly the model's
arithmetic.

The rates (:func:`cascade_parameters`) are the fixed, spatially uniform rates of
``ce_driver_rates.FIXED_RATES`` in TRIPI (IMAGE buildings end-of-life data for steel,
copper, aluminium, concrete and wood; own values for asphalt, aggregate, bricks, stone,
zinc, bronze and plastics), read from ``ce_rates.csv``. Following the IMAGE-Materials
grouping of circular strategies, the 'slow' scenario moves the reuse share and the
'close' scenario moves the high-grade recycling share from their baseline to their
target values (a linear ramp between the configured base and target years).
"""
import numpy as np

def ce_cascade(demand, eol, par, global_trade=True, drawdown=False, mode='parallel'):
    """Circular-economy cascade. PURE FUNCTION - no globals, no I/O.

    demand, eol : {material: (n_years, n_regions) float array}, kg
    par         : output of read_ce_parameters (rates broadcast over years)
    returns     : (flows, diag) with flows = {label: {material: array}}

    Cascade order, per region and year:
      1. collect, then route the collected mass to reuse / recycling /
         downcycling / out-of-system, each with its own mass yield.
         mode='parallel'   : the four rates are shares of the collected mass.
         mode='sequential' : the rates are conditional and applied in R-ladder
                             order, each on what the previous step left.
         Both reduce to the same downstream arithmetic - only the four
         effective shares of `collected` differ - so 'parallel' stays
         bit-identical to v2.307.
      2. place secondary material against the region's OWN demand in value
         order: reuse -> local recycling -> downcycled material arriving from
         other materials, each capped by the demand still unmet
      3. tradeable ('global') surplus is offered on a world pool and allocated
         pro rata to regions with unmet demand; 'local' surplus is stockpiled;
         global surplus beyond world demand leaves as available_other_sectors
      4. virgin = demand - reuse - recycled_local - downcycled_in - imported
    """
    mats = list(demand)
    shape = demand[mats[0]].shape
    # v2.310: rates may be (n_years,) - broadcast over regions - or already
    # (n_years, n_regions) when they are derived per region from the drivers.
    def col(v):
        a = np.asarray(v, dtype=float)
        return a if a.ndim == 2 else a.reshape(-1, 1)
    z = lambda: {m: np.zeros(shape) for m in mats}

    f = {k: z() for k in [
        'demand', 'eol_supply', 'collected', 'uncollected', 'reuse_available',
        'recycled_available', 'downcycled_out', 'downcycled_available',
        'process_losses', 'residual_disposal', 'out_of_system', 'reuse',
        'recycled_local', 'downcycled_in', 'exported', 'imported',
        'trade_losses', 'available_other_sectors', 'stockpile_addition',
        'stockpile_drawdown', 'stockpile_cumulative', 'virgin',
        'virgin_avoided', 'demand_unmet_local']}

    # --- stage 1: supply side, independent per material ----------------------
    for m in mats:
        p = par[m]
        S = np.clip(eol[m], 0.0, None)
        c = col(p['collection'])
        collected = S * c
        f['demand'][m] = demand[m].copy()
        f['eol_supply'][m] = S
        f['collected'][m] = collected
        f['uncollected'][m] = S - collected
        # effective share of `collected` taken by each route
        if mode == 'sequential':
            rem = 1.0
            s_reuse = rem * col(p['reuse']);         rem = rem - s_reuse
            s_recyc = rem * col(p['recycling']);     rem = rem - s_recyc
            s_down  = rem * col(p['downcycling']);   rem = rem - s_down
            s_oos   = rem * col(p['out_of_system']); rem = rem - s_oos
            s_resid = rem
        else:
            s_reuse = col(p['reuse'])
            s_recyc = col(p['recycling'])
            s_down = col(p['downcycling'])
            s_oos = col(p['out_of_system'])
            s_resid = 1.0 - s_reuse - s_recyc - s_down - s_oos
        f['reuse_available'][m] = collected * s_reuse * p['yield_reuse']
        f['recycled_available'][m] = collected * s_recyc * p['yield_recycling']
        f['downcycled_out'][m] = collected * s_down * p['yield_downcycling']
        f['out_of_system'][m] = collected * s_oos
        f['residual_disposal'][m] = collected * s_resid
        f['process_losses'][m] = collected * (
            s_reuse * (1.0 - p['yield_reuse'])
            + s_recyc * (1.0 - p['yield_recycling'])
            + s_down * (1.0 - p['yield_downcycling']))

    # downcycled mass arrives as the TARGET material (one hop, so this is
    # complete before any placement happens and material order is irrelevant)
    for m in mats:
        t = par[m]['downcycle_target']
        if t:
            f['downcycled_available'][t] += f['downcycled_out'][m]

    # --- stage 2: local placement in value order -----------------------------
    surplus_own, surplus_down, unmet = z(), z(), z()
    for m in mats:
        rem = f['demand'][m].copy()
        used_reuse = np.minimum(rem, f['reuse_available'][m]); rem -= used_reuse
        used_recyc = np.minimum(rem, f['recycled_available'][m]); rem -= used_recyc
        used_down = np.minimum(rem, f['downcycled_available'][m]); rem -= used_down
        f['reuse'][m] = used_reuse
        f['recycled_local'][m] = used_recyc
        f['downcycled_in'][m] = used_down
        unmet[m] = rem
        surplus_own[m] = ((f['reuse_available'][m] - used_reuse)
                          + (f['recycled_available'][m] - used_recyc))
        surplus_down[m] = f['downcycled_available'][m] - used_down

    # --- stage 3: global trade / stockpiling ---------------------------------
    for m in mats:
        p = par[m]
        lam = p['trade_loss']
        if global_trade and p['value_class'] == 'global':
            pool = surplus_own[m].sum(axis=1, keepdims=True)          # per year
            need = unmet[m].sum(axis=1, keepdims=True)
            deliverable = pool * (1.0 - lam)
            with np.errstate(divide='ignore', invalid='ignore'):
                phi = np.where(deliverable > 0, np.minimum(1.0, need / np.where(
                    deliverable > 0, deliverable, 1.0)), 0.0)
            exported = surplus_own[m] * phi
            trade_loss = exported * lam
            delivered = (exported - trade_loss).sum(axis=1, keepdims=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                psi = np.where(need > 0, delivered / np.where(need > 0, need, 1.0), 0.0)
            imported = unmet[m] * psi
            f['exported'][m] = exported
            f['trade_losses'][m] = trade_loss
            f['imported'][m] = imported
            unmet[m] = unmet[m] - imported
            # tradeable surplus the world could not absorb leaves the system:
            # it is genuinely available to other sectors, not stockpiled
            f['available_other_sectors'][m] = surplus_own[m] - exported + surplus_down[m]
        else:
            f['stockpile_addition'][m] = surplus_own[m] + surplus_down[m]

    # --- stage 4: optional stockpile drawdown --------------------------------
    for m in mats:
        add = f['stockpile_addition'][m]
        if drawdown:
            cum = np.zeros(shape)
            carry = np.zeros(shape[1])
            for t in range(shape[0]):
                draw = np.minimum(unmet[m][t], carry)
                f['stockpile_drawdown'][m][t] = draw
                unmet[m][t] -= draw
                carry = carry + add[t] - draw
                cum[t] = carry
            f['stockpile_cumulative'][m] = cum
        else:
            f['stockpile_cumulative'][m] = np.cumsum(add, axis=0)

    # --- stage 5: virgin -----------------------------------------------------
    for m in mats:
        f['virgin'][m] = (f['demand'][m] - f['reuse'][m] - f['recycled_local'][m]
                          - f['downcycled_in'][m] - f['imported'][m]
                          - f['stockpile_drawdown'][m])
        f['virgin_avoided'][m] = f['demand'][m] - f['virgin'][m]
        f['demand_unmet_local'][m] = unmet[m]

    diag = {'materials': mats, 'shape': shape}
    return f, diag


def ce_check_balance(f, par, atol=1.0):
    """Assert the mass-balance identities on the full grid. atol is in kg,
    against flows of order 1e12 kg, i.e. ~1e-12 relative.

      A1  supply closure   - all end-of-life material of m is accounted for
      A2  demand closure   - all demand for m is met from somewhere
      A3  trade closure    - what is imported equals what is exported net of loss
      A4  non-negativity   - no negative flows anywhere

    Raises with the offending materials rather than reporting a silent breach.
    """
    rows = []
    for m in f['demand']:
        # A1: collected splits exactly into the four routes + residual + losses,
        # and S = uncollected + collected. downcycled_out LEAVES material m
        # (it is accounted under the target material's downcycled_available).
        a1 = (f['uncollected'][m] + f['reuse_available'][m] + f['recycled_available'][m]
              + f['downcycled_out'][m] + f['out_of_system'][m]
              + f['residual_disposal'][m] + f['process_losses'][m]
              - f['eol_supply'][m])
        # A1b: every unit of secondary material available to m is either used
        # here, exported, stockpiled, or released to other sectors
        a1b = (f['reuse'][m] + f['recycled_local'][m] + f['downcycled_in'][m]
               + f['exported'][m] + f['stockpile_addition'][m]
               + f['available_other_sectors'][m]
               - f['reuse_available'][m] - f['recycled_available'][m]
               - f['downcycled_available'][m])
        # A2: demand closure
        a2 = (f['reuse'][m] + f['recycled_local'][m] + f['downcycled_in'][m]
              + f['imported'][m] + f['stockpile_drawdown'][m] + f['virgin'][m]
              - f['demand'][m])
        # A3: trade closure, per year
        a3 = (f['imported'][m].sum(axis=1)
              - (f['exported'][m] - f['trade_losses'][m]).sum(axis=1))
        # A4: non-negativity across every reported flow
        a4 = min(v[m].min() for v in f.values())
        rows.append((m, np.abs(a1).max(), np.abs(a1b).max(),
                     np.abs(a2).max(), np.abs(a3).max(), a4))

    print('  CE mass balance (max abs violation, kg):')
    print(f"    {'material':10s} {'supply':>11s} {'placement':>11s} "
          f"{'demand':>11s} {'trade':>11s} {'min flow':>12s}")
    for m, e1, e1b, e2, e3, mn in rows:
        print(f'    {m:10s} {e1:11.3e} {e1b:11.3e} {e2:11.3e} {e3:11.3e} {mn:12.3e}')
    bad = [r[0] for r in rows
           if max(r[1], r[2], r[3], r[4]) > atol or r[5] < -atol]
    if bad:
        raise AssertionError(f"CE mass balance violated for: {bad}")
    print('  CE mass balance: OK (all identities within tolerance)')



# ----------------------------------------------------------------------------
# rates (TRIPI ce_driver_rates.cascade_parameters with fixed rates)
# ----------------------------------------------------------------------------
def ramp(years, start_year, end_year):
    """0 before start_year, 1 after end_year, linear in between."""
    years = np.asarray(years, dtype=float)
    return np.clip((years - start_year) / (end_year - start_year), 0.0, 1.0)


def cascade_parameters(years, n_regions, rates, collection=0.99,
                       reuse_target=None, reuse_ramp=(2025, 2060),
                       recycling_target=None, recycling_ramp=(2025, 2060)):
    """Cascade parameters per material, shaped (n_years, n_regions), for
    ``ce_cascade(mode='sequential')``.

    rates            : DataFrame indexed by material with columns theta_BL (reuse share of
                       collected), phi_BL (high-grade share of what reuse left),
                       downcycle_route ('aggregate', 'out_of_system' or '') and value_class
                       ('global' metals are traded, 'local' materials are not)
    reuse_target     : {material: theta} reached at the end of reuse_ramp ('slow'), or None
    recycling_target : {material: phi} reached at the end of recycling_ramp ('close'), or None
    Yields are 1 and trade losses 0, so every tonne of end-of-life material is accounted for.
    """
    years = np.asarray(years)
    shape = (len(years), n_regions)
    a_reuse = ramp(years, *reuse_ramp) if reuse_target is not None else np.zeros(len(years))
    a_recyc = ramp(years, *recycling_ramp) if recycling_target is not None else np.zeros(len(years))
    par = {}
    for m, r in rates.iterrows():
        th_bl, ph_bl = float(r['theta_BL']), float(r['phi_BL'])
        th_cl = float(reuse_target.get(m, th_bl)) if reuse_target is not None else th_bl
        ph_cl = float(recycling_target.get(m, ph_bl)) if recycling_target is not None else ph_bl
        theta = np.tile((th_bl + a_reuse * (th_cl - th_bl)).reshape(-1, 1), (1, n_regions))
        phi = np.tile((ph_bl + a_recyc * (ph_cl - ph_bl)).reshape(-1, 1), (1, n_regions))
        route = '' if (r['downcycle_route'] is None or r['downcycle_route'] != r['downcycle_route']) \
            else str(r['downcycle_route'])
        ones, zeros = np.ones(shape), np.zeros(shape)
        if route == 'aggregate':
            downc, oos, target = ones, zeros, 'aggregate'
        elif route == 'out_of_system':
            downc, oos, target = zeros, ones, ''
        else:                                   # no low-grade route: all reprocessed is recycled
            downc, oos, target = zeros, zeros, ''
        recyc = phi if route else ones
        coll = np.full(shape, float(collection))
        par[m] = {
            'collection': coll, 'reuse': theta, 'recycling': recyc,
            'downcycling': downc, 'out_of_system': oos,
            'yield_reuse': 1.0, 'yield_recycling': 1.0, 'yield_downcycling': 1.0,
            'trade_loss': 0.0, 'value_class': str(r['value_class']), 'downcycle_target': target,
            '_recovery': coll.copy(), '_landfill': 1.0 - coll, '_theta': theta.copy(), '_phi': phi.copy(),
        }
    return par
