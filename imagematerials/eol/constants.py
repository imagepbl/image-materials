import warnings
from pathlib import Path
import xarray as xr
import numpy as np
import prism

# general

start_year  = 1920
end_year    = 2100
full_time = np.arange(start_year, end_year + 1)

# scenario
base_scenario    = "SSP2"
scenario_variant = "CP"    # CP = Current Policies, 2D = 2-Degree Climate Policy, RE indicates additional resource efficiency assumptions
SCENARIO_SELECT = base_scenario + "_" + scenario_variant

# End-of-Life types
EOL_TYPE = prism.Dimension("eoltype", [
    "collected",
    "reusable",
    "recyclable",
    "losses",
    "surpluslosses"
]
)

SECTOR_OF_TYPE = {
    "grid": "Electricity", "storage": "Electricity", "generation": "Electricity",
    "commercial": "Buildings", "rural": "Buildings", "urban": "Buildings",
    "passenger": "Vehicles", "freight": "Vehicles",
    "ev_battery": "EV Batteries",
    "fossil_fuel_infrastructure": "Fossil Fuel Infrastructure",
    "hydrogen": "Hydrogen Production",
}
MODEL_TYPES = list(SECTOR_OF_TYPE)    # the types the model uses (no "all")