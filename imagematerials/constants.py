"""Module containing global constants
"""
import numpy as np
import prism
from prism import Q_

# Time
BASE_TIMELINE = prism.Timeline(
    start=Q_(1971, 'year'),
    end=Q_(2100, 'year'),
    stepsize=Q_(1, 'year'))
# End-point of calibration period (start year 1971) (some data up to 2007, but
# 2005 is guaranteed as complete dataset)
T_CALIB = Q_(2015, 'year')
# Last year of historic data for fossil fuel calibration.
T_CALIB_FOSSIL = Q_(2015, 'year')
# Time for transition to central learn matrix.
T_LEARN = Q_(2020, 'year')
T_STOP_LEARNING = Q_(2000, 'year')
# Year in which subsidy adjustment rate is fixed
T_SUBRATE = Q_(2015, 'year')
TRADE_YEAR = Q_(1971, 'year')
SUBTYPE_SEPARATOR = " - "

# Materials covered in IMAGE-materials
ALL_MATERIALS = [
    "aluminium", "cadmium", "cerium", "chromium", "cobalt", "concrete", "copper", "dysprosium",
    "erbium", "europium", "gadolinium", "gallium", "germanium", "glass", "graphite",
    "gold", "indium", "iridium", "iron", "lanthanum", "lead", "lithium",
    "magnesium", "manganese", "molybdenum", "neodymium", "nickel", "niobium",
    "palladium", "plastics", "platinum", "praseodymium", "rhodium", "rubber",
    "samarium", "scandium", "selenium", "silicon metal", "silicon solar grade", "silver", "steel", 
    "strontium", "tantalum", "tellurium", "terbium", "titanium", "tungsten", "vanadium", "wood", 
    "ytterbium", "yttrium", "zinc", "zirconium",
]

# Regions
IMAGE_REGIONS = [
    "CAN",  # Canada
    "USA",  # USA
    "MEX",  # Mexico
    "RCAM", # ? Central America
    "BRA",  # Brazil
    "RSAM", # Rest of South America
    "NAF",  # Northern Africa
    "WAF",  # Western Africa
    "EAF",  # Eastern Africa
    "SAF",  # South Africa
    "WEU",  # Western Europe
    "CEU",  # Central Europe
    "TUR",  # Turkey
    "UKR",  # Ukraine region
    "STAN", # ? Central Asia
    "RUS",  # Russia region
    "ME",   # Middle East
    "INDIA",# India
    "KOR",  # Korea region
    "CHN",  # China region
    "SEAS", # Southeastern Asia
    "INDO", # Indonesia region
    "JAP",  # Japan
    "OCE",  # Oceania
    "RSAS", # Rest of South Asia
    "RSAF"  # Rest of Southern Africa
]
Region = prism.Dimension('region', IMAGE_REGIONS + ["World"])  # World regions
ExtendedRegion = prism.Dimension('region', IMAGE_REGIONS + ["World", "World2"])
ImportRegion = prism.Dimension("import_region", Region.coords)
ExportRegion = prism.Dimension("export_region", Region.coords)
ReducedRegion = prism.Dimension("region", IMAGE_REGIONS)
ReducedImportRegion = prism.Dimension("import_region", IMAGE_REGIONS)
ReducedExportRegion = prism.Dimension("export_region", IMAGE_REGIONS)


def region_diag(
    matrix: prism.Array[ExportRegion, ImportRegion],
    dim: str = "region"
) -> prism.Array[Region]:
    unit = matrix.pint.units if prism.USE_PINT else None
    return prism.array(
        np.diagonal(matrix),
        dims={dim: Region.coords},
        unit=unit)


# Energy carriers
EnergyCarrier = prism.Dimension("carrier", [
    "solid fuel",
    "liquid fuel",
    "gaseous fuel",
    "hydrogen",
    "modern biofuel",
    "secondary heat",
    "traditional biofuel",
    "electricity",
    "total"
])
PrimaryEnergyCarrier = prism.Dimension("carrier", [
    "coal",
    "conventional oil",
    "unconventional oil",
    "natural gas",
    "modern biofuel",
    "traditional biofuel",
    "nuclear",
    "renewables",
    "hydro-electricity"
])

# Resources
ConventionalCategory = prism.Dimension("category", [1, 2, 3, 4, 5, 6, 7])
UnconventionalCategory = prism.Dimension("category", [8, 9, 10, 11, 12])
Category = prism.Dimension(
    "category",
    [*ConventionalCategory.coords, *UnconventionalCategory.coords]
)  # Resource categories
CategoryType = prism.Dimension("category_type", ['conventional', 'unconventional'])

# Constants
#   Carbon content per fuel (coal, oil, gas and biomass) unit: kg-C/GJ
Fuel = prism.Dimension("fuel", ["coal", "oil", "gas", "modern biofuel"])
CARBON_CONTENT_FUEL_2 = prism.Array[Fuel, 'kg*C/GJ'](values=[25.5, 19.3, 15.3, 26])

# Calculations
EROICalculation = prism.Dimension("eroi_calculation", ['exogenous', 'endogenous'])

# Price deflator
DEFLATOR_WORLD = 1.12

# Tolerances
SAFE_MARGIN = 1.125  # Safety margin in investing in fossil fuel producing capacity.

EPS = 1.0e-6  # Small number used as tolerance.
if prism.USE_PINT:
    EPS_GJ = prism.Q_(EPS, 'GJ')
    EPS_PJ = prism.Q_(EPS, 'PJ')
    EPS_DOL_PER_GJ = prism.Q_(EPS, 'dol/GJ')
else:
    EPS_GJ = EPS
    EPS_PJ = EPS
    EPS_DOL_PER_GJ = EPS

# Unit conversions
if prism.USE_PINT:
    GJ = prism.Q_(1, 'GJ')
    TJ_TO_GJ = 1
    PJ_TO_GJ = 1
else:
    GJ = 1
    TJ_TO_GJ = 1e3
    PJ_TO_GJ = 1e6

# Energy carriers
_ENERGY_CARRIERS = [
    "Solid fuel",
    "Liquid fuel",
    "Gaseous fuel",
    "Hydrogen",
    "Modern Biofuel",
    "Secondary Heat",
    "Traditional BioFuel",
    "Electricity"
]
# Energy carriers in secondary fuel use
EnergyCarriers = prism.Dimension('energycarrier', _ENERGY_CARRIERS)

# Travel modes
_MODE_TRVL = [
    "Walk",
    "Bike",
    "Bus",
    "Train",
    "Car",
    "High-Speed Train",
    "Air"
]
TravelModes = prism.Dimension('mode', _MODE_TRVL)  # Travel modes
_MODE_FRGT = [
    "National Shipping",
    "Train",
    "Medium Truck",
    "Heavy Truck",
    "Air Cargo",
    "International Shipping",
    "Pipeline"
]
FreightModes = prism.Dimension('mode', _MODE_FRGT)  # Freight

