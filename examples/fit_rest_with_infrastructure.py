"""Build the residual for combined runs from the original non-infrastructure CSVs."""
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import pandas as pd
import xarray as xr

from imagematerials.infrastructure.infrastructure import run_infrastructure_simulation
from imagematerials.rest_of.preprocessing.regressions_all_materials import (
    fit_models_all_materials,
    get_X_max_scaling_factor,
    historic_other_fraction_consumption_to_xr,
    make_gompertz_coefs_da,
    mean_historic_other_fraction_consumption_to_xr,
)
from imagematerials.rest_of.preprocessing.sum_bottom_up_for_fitting import export_material_inflows

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
REST = RAW / "rest-of"
OUTPUT = REST / "gompertz_values" / "with_infrastructure"


def fit_combined_residual(model):
    """Add baseline infrastructure once before fitting historical consumption gaps."""
    with TemporaryDirectory() as temp:
        work = Path(temp)
        export_material_inflows(model, work / "infra", include_maintenance=False)
        for group in ("metals", "nmm"):
            copytree(REST / group, work / group)
            for path in (work / group).glob("image_materials_*.csv"):
                original = pd.read_csv(path, index_col=0)
                extra = pd.read_csv(work / "infra" / group / path.name, index_col=0)
                combined = original + extra.loc[original.index, original.columns]
                combined.to_csv(path)
        results, _ = fit_models_all_materials(path_input_data=work, path_input_data_image=RAW / "image")

    OUTPUT.mkdir(exist_ok=True)
    fitted = make_gompertz_coefs_da(results, output_dir=OUTPUT)
    mean_historic_other_fraction_consumption_to_xr(results, output_dir=OUTPUT)
    historic_other_fraction_consumption_to_xr(results, output_dir=OUTPUT)
    get_X_max_scaling_factor(results, save=True, output_dir=OUTPUT)

    # Retain the original scenario's relative change in the saturation coefficient.
    original = xr.load_dataarray(OUTPUT.parent / "coefs_gompertz.nc").sel(coef="a")
    efficient = xr.load_dataarray(OUTPUT.parent / "coefs_gompertz_eff.nc").sel(coef="a")
    factor = (efficient / original.where(original != 0)).fillna(1)
    fitted.loc[dict(coef="a")] = fitted.sel(coef="a") * factor
    fitted.to_netcdf(OUTPUT / "coefs_gompertz_eff.nc")


if __name__ == "__main__":
    fit_combined_residual(run_infrastructure_simulation(year_start=1971))
