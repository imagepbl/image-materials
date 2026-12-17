import xarray as xr
import pandas as pd

import prism

from imagematerials.util import (
    apply_ce_absolute_targets,
    flag_enabled,
    dataset_to_array,
    interpolate_xr,
    apply_relative_change_per_type
)
from imagematerials.vehicles.constants import (
    maintenance_lifetime_per_mode,
    FIRST_YEAR,
    END_YEAR
)
from imagematerials.vehicles.modelling_functions import interpolate
from imagematerials.vehicles.preprocessing.util import xarray_conversion
from imagematerials.vehicles.constants import VEHICLE_MATERIALS

def get_maintenance_materials(standard_data_path):
    maintenance_material_pd : pd.DataFrame = pd.read_csv(
        standard_data_path.joinpath("all_vehicle_maintenance_image.csv"),
        index_col=0
    )

    # Calculate maintenace material need in kg material per kg vehicle

    # Add every material in VEHICLE_MATERIALS that isn't already a column, filled with 0
    maintenance_material_pd = maintenance_material_pd.reindex(
        columns=maintenance_material_pd.columns.union(VEHICLE_MATERIALS, sort=True),
        fill_value=0,
    )

    stacked_maintenance_material = maintenance_material_pd.set_index("Type").stack().rename_axis(
        index=["Type", "material"]
    ).reset_index(name="value")

    stacked_maintenance_material = stacked_maintenance_material.set_index(["Type", "material"])

    stacked_maintenance_material_xr = stacked_maintenance_material.to_xarray()
    maintenance_material = dataset_to_array(stacked_maintenance_material_xr, ["Type", "material"], [])

    modes = list(maintenance_material.coords['Type'].values)
    expected_lifetimes = xr.DataArray(
        data=[maintenance_lifetime_per_mode[mode] for mode in modes],
        dims=["Type"],
        coords={"Type": modes},
        name="vehicle_lifetime"
    )
    maintenance_material_fractions = (maintenance_material / expected_lifetimes)

    xr_default_maintenance = xr.DataArray(
        0.0,
        dims=("Type", "material"),
        coords={
            "Type": ["Vehicles"],
            "material": maintenance_material_fractions.coords["material"]
        }
    )
    return xr.concat((maintenance_material_fractions, xr_default_maintenance), dim="Type")


def get_material_fractions(data_path):
    # Material fractions in percentages
    material_fractions: pd.DataFrame = pd.read_csv(
        data_path.joinpath("material_fractions_simple.csv"),
        index_col=[0, 1])

    # Material fractions in percentages, by vehicle sub-type
    material_fractions_type: pd.DataFrame = pd.read_csv(
        data_path.joinpath("material_fractions_typical.csv"),
        index_col=[0, 1],
        header=[0, 1]
    )

    # For dynamic variables, apply interpolation and extend over the
    # whole timeframe
    # complete & interpolate the vehicle composition data (simple first)
    material_fractions_simple = material_fractions.rename_axis(
        "mode", axis=1
    ).rename_axis(
        ["year", "material"], axis=0
    ).stack().unstack(["mode", "material"])
    material_fractions_simple = interpolate(pd.DataFrame(material_fractions_simple))

    # complete & interpolate the vehicle composition data (by vehicle
    # sub-type second)
    material_fractions_typical = material_fractions_type.rename_axis(
        ["mode", "type"], axis=1
    ).rename_axis(
        ["year", "material"], axis=0
    ).stack().stack().unstack(["mode", "type", "material"])
    material_fractions_typical = interpolate(pd.DataFrame(material_fractions_typical))

    material_fractions_simple = xarray_conversion(
        material_fractions_simple,
        (["Cohort"], ["Type", "material"],)
    )
    material_fractions_typical = xarray_conversion(
        material_fractions_typical,
        (["Cohort"], ["Type", "SubType", "material"], {"Type": ["Type", "SubType"]})
    )

    material_fractions = xr.concat(
        (material_fractions_simple, material_fractions_typical), dim="Type"
    )

    # make sure every material in VEHICLE_MATERIALS exists; missing ones get 0
    material_fractions = material_fractions.reindex(material=VEHICLE_MATERIALS).fillna(0)

    return material_fractions

def get_material_intensities(data_path, circular_economy_config: dict,
                            resource_efficiency_flags: dict = None):
    # Material intensities in kg/vehicle: road vehicles/air/rail/bicycle + ships (separate file)
    material_intensities: pd.DataFrame = pd.read_csv(
        data_path.joinpath("vehicles_material_intensities_long.csv")
    )
    material_intensities_ships: pd.DataFrame = pd.read_csv(
        data_path.joinpath("ships_material_intensities_long.csv")
    )

    # "cars" + "BEV" -> "cars - BEV"; no sub_technology -> just the technology
    sub = material_intensities["sub_technology"].fillna("")
    material_intensities["Type"] = material_intensities["technology"].where(
        sub == "", material_intensities["technology"] + " - " + sub
    )
    sub = material_intensities_ships["sub_technology"].fillna("")
    material_intensities_ships["Type"] = material_intensities_ships["technology"].where(
        sub == "", material_intensities_ships["technology"] + " - " + sub
    )

    material_intensities = material_intensities.rename(columns={"Time": "Cohort"}).set_index(
        ["Cohort", "Type", "material"]
    )
    material_intensities_ships = material_intensities_ships.rename(columns={"Time": "Cohort"}).set_index(
        ["Cohort", "Type", "material"]
    )

    material_intensities_xr: xr.DataArray = material_intensities["value"].to_xarray().fillna(0)
    material_intensities_xr = prism.Q_(material_intensities_xr, "kg/count")
    material_intensities_xr = interpolate_xr(material_intensities_xr, FIRST_YEAR, END_YEAR)

    material_intensities_ships_xr: xr.DataArray = material_intensities_ships["value"].to_xarray().fillna(0)
    material_intensities_ships_xr = prism.Q_(material_intensities_ships_xr, "kg/count")
    material_intensities_ships_xr = interpolate_xr(material_intensities_ships_xr, FIRST_YEAR, END_YEAR)

    # both are on the same yearly axis now, so merging along Type adds no NaN years
    material_intensities_xr = xr.concat(
        [material_intensities_xr, material_intensities_ships_xr], dim="Type"
    ).rename("VehiclesMaterialIntensities")

    # Apply lightweighting if the flag is enabled
    if flag_enabled(resource_efficiency_flags, "vehicles", "FlagLightweightingRelativeChange"):
        config = circular_economy_config['vehicles']['FlagLightweightingRelativeChange']

        # Verify both are defined, otherwise raise error
        if not ('weight_change_pc' in config.get('road', {}) and
                'weight_change_pc' in config.get('non-road', {})):
            raise ValueError("Both 'road' and 'non-road' weight_change_pc must be defined "
                                "in vehicles.FlagLightweightingRelativeChange")

        target_year = config['target_year']
        base_year = config['base_year']
        non_road_weight_change_pc = config['non-road']['weight_change_pc']
        road_weight_change_pc = config['road']['weight_change_pc']
        implementation_rate = config['implementation_rate']

        combined_weight_change = {**non_road_weight_change_pc, **road_weight_change_pc}

        material_intensities_xr = apply_relative_change_per_type(
            material_intensities_xr,
            base_year           = base_year,
            target_year         = target_year,
            change              = combined_weight_change,
            implementation_rate = implementation_rate,
            data_sector = "vehicles"
        )
        print("FlagLightweightingRelativeChange applied to ", material_intensities_xr.name, " (vehicles (lightweighting) - MI)")

    # Fix material intensities of specific materials/types to absolute values (kg/vehicle).
    # Must run AFTER FlagLightweightingRelativeChange so the target values are not scaled afterwards.
    if flag_enabled(resource_efficiency_flags, "vehicles", "FlagLightweightingAbsoluteTarget"):
        config = circular_economy_config['vehicles']['FlagLightweightingAbsoluteTarget']

        for key in ('base_year', 'target_year', 'implementation_rate', 'target_mi_kg_per_vehicle'):
            if key not in config:
                raise ValueError(f"'{key}' must be defined in vehicles.FlagLightweightingAbsoluteTarget")

        material_intensities_xr = apply_ce_absolute_targets(
            material_intensities_xr,
            base_year           = config['base_year'],
            target_year         = config['target_year'],
            targets             = config['target_mi_kg_per_vehicle'],  # {material: {type: kg/vehicle}}
            implementation_rate = config['implementation_rate'],
            quantify            = lambda v: prism.Q_(v, "kg/count"),
        )
        print("FlagLightweightingAbsoluteTarget applied to ", material_intensities_xr.name, " (vehicles (absolute CRM targets) - MI)")

    return material_intensities_xr
