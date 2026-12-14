from sunpy.coordinates import HeliographicStonyhurst
from astropy.coordinates import SkyCoord, CartesianRepresentation
from astropy.table import QTable
import spiceypy as spice
import astropy.units as u


# Hanneson scalling
def hanneson2020(data: QTable) -> QTable:
    """Divides magnetic field to normalise based on heliocentric distance"""

    ets = spice.datetime2et(data["UTC"].to_datetime())
    positions, _ = spice.spkpos("MESSENGER", ets, "J2000", "NONE", "SUN")

    positions = positions * u.km

    skycoord = SkyCoord(
        CartesianRepresentation(positions.T),
        obstime=data["UTC"],
        frame="icrs",
    ).transform_to(HeliographicStonyhurst)

    b_total_params = (3.81, -1.47)
    br_params = (1.87, -1.9)
    bt_params = (1.89, -1.28)
    bn_params = (0.98, -1.36)
    scalers = (b_total_params, br_params, bt_params, bn_params)


    print(data.columns)

    for component, scaling in zip(
        ("|B|", "Bx", "By", "Bz"),
        scalers
    ):
        data[component] = data[component] / (skycoord.radius.to("au") ** scaling[1])

    return data
