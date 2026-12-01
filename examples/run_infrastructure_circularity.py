"""Run the infrastructure sector for the full set of circular-economy scenarios.

Each scenario combines an IMAGE run (transport activity, GDP, population) with the
circular-economy configs in data/raw/circular_economy_scenarios, exactly as in
combined_scenarios.ipynb:

    base               IMAGE SSP2                      [base]
    narrow_product     IMAGE SSP2_narrow_product       [base, narrow_product]
    narrow_activity    IMAGE SSP2_narrow_activity      [base, narrow_activity]
    narrow             IMAGE SSP2_narrow               [base, narrow_product, narrow_activity]
    slow               IMAGE SSP2_slow                 [base, slow]
    close              IMAGE SSP2_close                [base, close]
    narrow_slow_close  IMAGE SSP2_narrow_slow_close    [base, narrow_product, narrow_activity, slow, close]

For infrastructure: narrow_activity = denser cities, slow = longer lifetimes (also of
existing infrastructure) and more reuse, close = more high-grade recycling. All strategies
start in 2025 and reach their targets in 2060, as in the other sectors; before 2025 every
scenario keeps the Baseline history.

The IMAGE scenario folders are not part of the public repository. Like the other examples
(electricity, reporting, combined_scenarios) this script reads them from
data/raw/IMAGE_CircoMod/<scenario>; place or link your copy there (the folder is in
.gitignore), or point --image-root elsewhere. The narrowing folders may be named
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
SCENARIOS = {   # name -> (IMAGE folder name(s), first existing is used; circular-economy strategies)
    "base": (["SSP2"], ["base"]),
    "narrow_product": (["SSP2_narrow_product", "SSP2_narrow_prod"], ["base", "narrow_product"]),
    "narrow_activity": (["SSP2_narrow_activity", "SSP2_narrow_act"], ["base", "narrow_activity"]),
    "narrow": (["SSP2_narrow"], ["base", "narrow_product", "narrow_activity"]),
    "slow": (["SSP2_slow"], ["base", "slow"]),
    "close": (["SSP2_close"], ["base", "close"]),
    "narrow_slow_close": (["SSP2_narrow_slow_close"], ["base", "narrow_product", "narrow_activity", "slow", "close"]),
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
        sel = ce.sel(Time=slice(y0, y1)).sum(("Time", "Region", "material")) / 1e12
        row = {"scenario": name, "period": f"{y0}-{y1}"}
        for flow in ("demand", "eol_supply", "reuse", "recycled_local", "downcycled_in", "imported", "virgin"):
            row[f"{flow}_Gt"] = float(sel.sel(flow=flow))
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--image-root", default=str(RAW / "IMAGE_CircoMod"), help="folder with the IMAGE scenario folders")
    p.add_argument("--out", default=str(REPO / "data" / "output" / "infrastructure_circularity"))
    p.add_argument("--scenarios", default=",".join(SCENARIOS), help="comma separated subset")
    a = p.parse_args(argv)
    root, out = Path(a.image_root), Path(a.out)
    rows = []
    for name in a.scenarios.split(","):
        folders, strategies = SCENARIOS[name]
        t0 = time.time()
        sector = get_sector(RAW, image_folder(root, folders),
                            {s: RAW / "circular_economy_scenarios" / s for s in strategies})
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
