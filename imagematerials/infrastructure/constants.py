"""Constants of the infrastructure sector (TRIPI v2.321).

Element names follow the TRIPI material detail output
(``road_materials_output_kt_detail.xlsx``), so results can be compared one to one
with TRIPI runs and earlier deliveries. Obsolete (hibernating) counterparts are
named ``obsolete_<element>``.
"""

FIRST_YEAR_GRID = 1911   # first constructed highway: start of the stock tail
START_YEAR = 1971        # first year of the IMAGE data / of reporting
END_YEAR = 2100
HISTORY_ANCHOR_YEAR = 2024

# IMAGE region names used in some input files -> the names used by the model
REGION_RENAME = {
    'China region': 'China',
    'Indonesia region': 'Indonesia Region',
    'Southeastern Asia': 'South Eastern Asia',
    'Korea region': 'Korea',
    'Russia region': 'Russia Region',
}

ROAD_TYPES = ['cycle', 'informal', 'local', 'motorway', 'pedestrian', 'primary', 'secondary', 'tertiary']

# Weibull road class per (location, road type); parking uses rc3 (urban) / rc2 (rural).
ROAD_CLASS = {
    'urban': {'cycle': 1, 'informal': 1, 'local': 3, 'motorway': 7, 'pedestrian': 1,
              'primary': 6, 'secondary': 5, 'tertiary': 4, 'parking': 3},
    'rural': {'cycle': 1, 'informal': 1, 'local': 1, 'motorway': 6, 'pedestrian': 1,
              'primary': 4, 'secondary': 3, 'tertiary': 2, 'parking': 2},
}
# Weibull bridge class per (location, road type); tunnels use the same classes.
BRIDGE_CLASS = {
    'urban': {'cycle': 1, 'informal': 1, 'local': 3, 'motorway': 6, 'pedestrian': 1,
              'primary': 5, 'secondary': 4, 'tertiary': 3},
    'rural': {'cycle': 1, 'informal': 1, 'local': 1, 'motorway': 4, 'pedestrian': 1,
              'primary': 3, 'secondary': 2, 'tertiary': 2},
}
OBSOLETE_ROAD_CLASS = 10
OBSOLETE_BRIDGE_CLASS = 9

# column names of the bridge / tunnel share sheets
BRIDGE_SHARE_COL = {'cycle': 'bike_b', 'informal': 'informal_b', 'local': 'local_b', 'motorway': 'motorway_b',
                    'pedestrian': 'pedestrian_b', 'primary': 'primary_b', 'secondary': 'secondary_b',
                    'tertiary': 'tertiary_b'}
TUNNEL_SHARE_COL = {t: f'{t}_t' for t in ROAD_TYPES}

# rail family: element -> (lifetime row in operational_lifetime.csv, material category in Materials_infra.xlsx)
RAIL_ELEMENTS = {
    'total_rail': ('rail', 'standard_rail'),
    'rail_bridge': ('rail_bridge', 'rail_bridges'),
    'rail_tunnel': ('rail_tunnel', 'rail_tunnels'),
    'total_HST': ('rail', 'highspeed_rail'),
    'total_urban_rail': ('urban_rail', 'urban_rail'),
}
RAIL_OBSOLETE = {   # obsolete element -> (active element, lifetime row, material category)
    'obsolete_total_rail': ('total_rail', 'obs_rail', 'standard_rail'),
    'obsolete_rail_bridge': ('rail_bridge', 'obs_rail', 'rail_bridges'),
    'obsolete_rail_tunnel': ('rail_tunnel', 'obs_rail', 'rail_tunnels'),
}
RAIL_STDEV_MULT = 0.2     # folded-normal standard deviation as a fraction of the mean lifetime

# Materials in the order of the TRIPI material intensity tables, with IMAGE-Materials names
MATERIALS = ['aggregate', 'asphalt', 'concrete', 'stone', 'wood', 'steel', 'copper', 'zinc',
             'plastics', 'brick', 'aluminium', 'bronze']
TRIPI_MATERIAL_NAME = {'brick': 'bricks'}

# element groups used for reporting
ELEMENT_GROUPS = ['roads', 'parking', 'bridges', 'tunnels', 'rail']


def element_group(element: str) -> str:
    """Return the reporting group of an (active or obsolete) element."""
    e = element.replace('obsolete_', '', 1)
    if 'parking' in e:
        return 'parking'
    if '_bridge_' in e:
        return 'bridges'
    if '_tunnel_' in e:
        return 'tunnels'
    if e.startswith(('total_', 'rail_')):
        return 'rail'
    return 'roads'


def element_unit(element: str) -> str:
    """Physical unit of an element: area for roads and parking, length for the rest."""
    return 'km2' if element_group(element) in ('roads', 'parking') else 'km'
