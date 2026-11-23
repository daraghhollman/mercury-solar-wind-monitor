"""
We want to know how long it takes for the same part of the Sun to be below Mercury again.

Make an animation with a trajectory panel, but also a panel of solar longitude
showing Mercury's footprint in time.
"""

from pathlib import Path
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import solar_system_ephemeris
from astropy.time import Time, TimeDelta
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from sunpy.coordinates import (
    HeliocentricInertial,
    HeliographicCarrington,
    get_body_heliographic_stonyhurst,
)
from sunpy.time import TimeRange

SHOW = False

FIGURE_OUTPUT_PATH = Path(__file__).parents[3] / "figures" / "synodic-solar-rotation-longest.gif"

FRAME_TIME_STEP = TimeDelta("0.1d")
ANIM_LENGTH = TimeDelta("60d")

# Perihelion start time + orbit delta
FIG_TITLE = "Longest Synodic Period" # 68d offset, Mercury through perihelion
# FIG_TITLE = "Shortest Synodic Period" # 28d offset, Mercury through perihelion
ANIM_TIME_RANGE = TimeRange(Time("2009-12-31") + TimeDelta("68d"), ANIM_LENGTH + FRAME_TIME_STEP)


def main() -> None:

    # Get the position of Mercury with respect to the Sun.
    frame_times = Time(
        [
            t_window.start
            for t_window in ANIM_TIME_RANGE.window(
                cadence=FRAME_TIME_STEP, window=FRAME_TIME_STEP
            )
        ]
    )

    with solar_system_ephemeris.set("builtin"):
        mercury_positions: HeliocentricInertial = get_body_heliographic_stonyhurst(
            "mercury", frame_times
        ).transform_to(HeliocentricInertial(obstime=frame_times))

    xyz = mercury_positions.cartesian
    x = xyz.x.to("au").value
    y = xyz.y.to("au").value

    # Get the rotation of the sun
    # A point fixed to the solar surface (constant Carrington lon/lat)
    t0 = frame_times[0]

    # Mercury's HCI longitude at the first frame, projected onto the solar surface
    start_hci = HeliocentricInertial(
        lon=mercury_positions.lon[0],
        lat=0 * u.deg,
        distance=1 * u.R_sun,
        obstime=t0,
    )

    # Express that same direction in the Carrington (co-rotating) frame.
    start_lon = start_hci.transform_to(
        HeliographicCarrington(observer="self", obstime=t0)
    ).lon

    # Starting beneath Mercury and then co-rotating with the Sun.
    sun_point = (
        HeliographicCarrington(
            lon=start_lon,
            lat=0 * u.deg,
            radius=1 * u.R_sun,
            observer="self",
            obstime=frame_times,
        )
        .transform_to(HeliocentricInertial(obstime=frame_times))
        .cartesian
    )

    line_direction = sun_point / sun_point.norm()
    line_r = np.linspace(0, 1, 100) * u.au

    # Crossings of the line to Mercury occur when Mercury's direction matches
    # (within some tolerance) of the line's direction.
    mercury_direction = np.array([x, y]) / np.sqrt(x**2 + y**2)

    crossing_tolerance = 0.01  # Needs to be tuned to time step
    _line_direction_xy = np.array([line_direction.x.value, line_direction.y.value])
    mercury_line_diff = np.linalg.norm(mercury_direction - _line_direction_xy, axis=0)

    crossing_indices = np.where(mercury_line_diff < crossing_tolerance)[0]

    fig, ax = plt.subplots(layout="constrained")

    # Concentric circles
    distance_markers = np.arange(0.1, 1, 0.1)
    for d in distance_markers:
        _circ = Circle((0, 0), d, fc="none", ec="lightgrey")
        ax.add_patch(_circ)

    plot_params = {"color": "black"}
    (mercury_trail,) = ax.plot([], [], **plot_params)  # path thus far
    (mercury_point,) = ax.plot(
        [], [], "o", **plot_params, label="Mercury"
    )  # current position
    (const_longitude_line,) = ax.plot(
        [], [], color="cornflowerblue", label="Constant Carrington Longitude"
    )
    (crossing_dots,) = ax.plot(
        [], [], "o", color="crimson", label="Carrington Longitude Crossing"
    )

    ax.text(1.05, 0.5, FIG_TITLE, transform=ax.transAxes, rotation=90, ha="left", va="center")

    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")

    ax.set_xlabel(r"X$_{\rm HCI} \quad \rm{[au]}$")
    ax.set_ylabel(r"Y$_{\rm HCI} \quad \rm{[au]}$")

    title = ax.text(0.95, 0.05, "T=0", transform=ax.transAxes, ha="right")
    period_text = ax.text(0.05, 0.05, f"ΔT = ?", transform=ax.transAxes, ha="left")

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1))

    def update_animation(frame_number: int):

        mercury_trail.set_data([x[: frame_number + 1]], [y[: frame_number + 1]])

        mercury_point.set_data([x[frame_number]], [y[frame_number]])

        const_longitude_line.set_data(
            line_direction.x[frame_number] * line_r,
            line_direction.y[frame_number] * line_r,
        )

        title.set_text(
            f"T={(FRAME_TIME_STEP.to_value(u.day) * frame_number):0.1f} days"
        )

        _seen_crossings = crossing_indices[crossing_indices <= frame_number]
        crossing_dots.set_data(x[_seen_crossings], y[_seen_crossings])

        if len(_seen_crossings) == 2:
            synodic_period = FRAME_TIME_STEP.to_value(u.day) * (_seen_crossings[1] - _seen_crossings[0])
            period_text.set_text(f"ΔT = {synodic_period:0.1f} days")

        return mercury_trail, mercury_point, const_longitude_line, title, crossing_dots, period_text

    anim = FuncAnimation(
        fig,
        update_animation,
        frames=len(mercury_positions),
        interval=20,
        blit=True,
    )


    if SHOW:
        plt.show()

    else:
        FIGURE_OUTPUT_PATH.parent.mkdir(exist_ok=True)
        anim.save(FIGURE_OUTPUT_PATH)


if __name__ == "__main__":
    main()
