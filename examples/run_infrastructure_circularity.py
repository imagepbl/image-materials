"""Run the infrastructure sector for the full set of circular-economy scenarios.

Each scenario combines an IMAGE run (transport activity, GDP, population) with a
circular-economy scenario folder in data/raw/circular_economy_scenarios (its
resource_efficiency_flags.toml switches the measures on, circular_economy_data.toml holds
their values):

    scenario           IMAGE run                       circular-economy folder
    base               SSP2                            base
    narrow_product     SSP2_narrow_product             narrow_product
    narrow_activity    SSP2_narrow_activity            narrow_activity
    narrow             SSP2_narrow                     narrow_activity (*)
    slow               SSP2_slow                       slow
    close              SSP2_close                      close
    narrow_slow_close  SSP2_narrow_slow_close          full_ce

(*) narrow_product has no infrastructure lever, so for infrastructure 'narrow' is the IMAGE
narrowing run with the narrow_activity measures (denser cities).

For infrastructure: denser cities ([infrastructure] FlagUrbanDensity), longer lifetimes, also
of existing infrastructure ([infrastructure] FlagLifetimeExtension), more reuse
([end_of_life] FlagLifetimeExtension) and more high-grade recycling ([end_of_life]
FlagRecycling). All start in 2025 and reach their targets in 2060; before 2025 every scenario
keeps the Baseline history.

The IMAGE scenario folders are not part of the public repository. As in
combined_scenarios.ipynb they are read from a 'data/IMAGE_CircoMod' folder next to the
repository (../data/IMAGE_CircoMod seen from the repository root); place or link your copy
there, or point --image-root elsewhere. The narrowing folders may be named
SSP2_narrow_product / SSP2_narrow_activity or SSP2_narrow_prod / SSP2_narrow_act.

usage:
    python examples/run_infrastructure_circularity.py [--image-root DIR] [--scenarios base,slow]
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from imagematerials.infrastructure.infrastructure import (export_infrastructure_report, get_sector,
                                                         run_infrastructure_simulation)

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
IMAGE_ROOT = REPO.parent / "data" / "IMAGE_CircoMod"
SCENARIOS = {   # name -> (IMAGE folder name(s), first existing is used; circular-economy scenario folder)
    "base": (["SSP2"], "base"),
    "narrow_product": (["SSP2_narrow_product", "SSP2_narrow_prod"], "narrow_product"),
    "narrow_activity": (["SSP2_narrow_activity", "SSP2_narrow_act"], "narrow_activity"),
    "narrow": (["SSP2_narrow"], "narrow_activity"),
    "slow": (["SSP2_slow"], "slow"),
    "close": (["SSP2_close"], "close"),
    "narrow_slow_close": (["SSP2_narrow_slow_close"], "full_ce"),
}


def image_folder(root: Path, names: list) -> Path:
    for n in names:
        if (root / n).is_dir():
            return root / n
    avail = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    raise FileNotFoundError(f"none of {names} in {root} (available: {avail})")


def summarise(model, name, periods=((2025, 2060), (2025, 2100))):
    ce = model.infrastructure["ce_flows"]
    rows = []
    for y0, y1 in periods:
        sel = ce.sel(time=slice(y0, y1)).sum(("time", "Region", "material")) / 1e12
        row = {"scenario": name, "period": f"{y0}-{y1}"}
        for flow in ("demand", "eol_supply", "reuse", "recycled_local", "downcycled_in", "imported", "virgin"):
            row[f"{flow}_Gt"] = float(sel.sel(flow=flow))
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--image-root", default=str(IMAGE_ROOT), help="folder with the IMAGE scenario folders")
    p.add_argument("--out", default=str(REPO / "data" / "output" / "infrastructure_circularity"))
    p.add_argument("--scenarios", default=",".join(SCENARIOS), help="comma separated subset")
    a = p.parse_args(argv)
    root, out = Path(a.image_root), Path(a.out)
    rows = []
    for name in a.scenarios.split(","):
        folders, ce_folder = SCENARIOS[name]
        t0 = time.time()
        sector = get_sector(RAW, image_folder(root, folders), RAW / "circular_economy_scenarios" / ce_folder)
        model = run_infrastructure_simulation(sector)
        export_infrastructure_report(model, out / name)
        rows += summarise(model, name)
        print(f"{name}: done in {time.time() - t0:.0f} s")
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "summary_end_of_life.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 1):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
