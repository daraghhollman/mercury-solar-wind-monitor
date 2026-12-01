import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import requests
from astropy.table import QTable
from astropy.time import Time, TimeDelta
from hermpy.data import add_field_magnitude, parse_messenger_mag
from hermpy.net import ClientMESSENGER, ClientSPICE
from sunpy.time import TimeRange
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

from mvswm.data import filter_messenger_mag

TIME_RANGE = TimeRange("2009-01-01", TimeDelta("88d"))

ICME_CACHE_FILE = Path(__file__).parents[2] / ".icme.cache"


def main():

    icmes = get_icmes()

    messenger = ClientMESSENGER()
    messenger.query(
        TIME_RANGE,
        instrument="MAG RTN 60s",
    )

    # Download data for this and surrounding orbits
    data = parse_messenger_mag(messenger.fetch(), TIME_RANGE)
    data = add_field_magnitude(data)

    # Remove magnetosphere passes if present
    data_df: pl.DataFrame = filter_messenger_mag(
        pl.from_pandas(data.to_pandas()), buffer=dt.timedelta(minutes=10)
    )

    # Downsample
    data_df = data_df.group_by_dynamic("UTC", every="1h").agg(
        [pl.col(col).mean() for col in data_df.columns if col != "UTC"]
    )

    print(len(data))

    data = QTable.from_pandas(data_df.to_pandas())

    spice_client = ClientSPICE()
    spice_client.KERNEL_LOCATIONS.update(
        {
            "MESSENGER": {
                "BASE": "https://naif.jpl.nasa.gov/pub/naif/",
                "DIRECTORY": "pds/data/mess-e_v_h-spice-6-v1.0/messsp_1000/data/spk/",
                "PATTERNS": ["msgr_??????_??????_??????_od431sc_2.bsp"],
            },
        }
    )

    fig, ax = plt.subplots()

    ax.plot(data["UTC"].value, data["|B|"])

    locator = AutoDateLocator(minticks=5, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))

    plt.show()


def get_icmes(cache_file: Path = ICME_CACHE_FILE) -> QTable:

    url = "https://helioforecast.space/static/sync/icmecat/HELIO4CAST_ICMECAT_v23.csv"

    # If the file doesn't exist, download it
    if not cache_file.exists():
        response = requests.get(url)
        with open(cache_file, "wb") as file:
            file.write(response.content)

    icme_table: QTable = QTable.read(cache_file, format="ascii.csv")

    icme_table["icme_start_time"] = Time(icme_table["icme_start_time"])
    icme_table["icme_end_time"] = Time(icme_table["icme_start_time"]) + TimeDelta(
        icme_table["icme_duration"]
    )

    # Limit only to MESSENGER
    icme_table = icme_table[icme_table["sc_insitu"] == "MESSENGER"]

    return icme_table


if __name__ == "__main__":
    main()
