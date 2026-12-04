import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import geopandas as gpd
    import marimo as mo
    import pandas as pd

    from urbantransit import DayTime, Transit
    from urbantransit.utils.time import WEEKDAYS

    return DayTime, Path, Transit, WEEKDAYS, gpd, mo, pd


@app.cell
def _(mo):
    mo.md(r"""
    # Shortest distances and shortest paths

    This notebook loads a transit network converted to Parquet (with
    `GTFStoParquet` or `python -m urbantransit parse`) and runs two searches
    of `TransitGraph`:

    - **`shortest_distance`**: every stop reached from a start point, at a
      start time, within a maximum travel time;
    - **`shortest_path`**: the fastest path from a start point to a
      destination, leg by leg: walks, rides and transfers.

    Both search in the order of the number of transfers: the time of a stop is
    its earliest arrival, without more transfers than needed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Load the Parquet data

    The folder holds the `agencies`, `stops` and `lines` Parquet files of one
    week. It can also be given when starting the notebook:
    `marimo edit notebooks/shortest_paths.py -- --data <folder>`.
    """)
    return


@app.cell
def _(mo):
    folder = mo.ui.text(
        value=str(mo.cli_args().get("data", "")),
        placeholder="path/to/parquet/folder",
        label="Parquet folder",
        full_width=True,
    )
    folder
    return (folder,)


@app.cell
def _(Path, Transit, folder, mo):
    _path = Path(folder.value).expanduser()
    mo.stop(
        not folder.value or not _path.is_dir(),
        mo.callout(mo.md("Enter the folder of a converted feed."), kind="warn"),
    )

    transit = Transit.from_directory(_path)

    # distances are in CRS units: searches need a metric CRS
    if transit.lines.data.crs.is_geographic:
        metric_crs = transit.lines.data.estimate_utm_crs()
        transit.lines.data = transit.lines.data.to_crs(metric_crs)
        transit.stops.data = transit.stops.data.to_crs(metric_crs)
        transit.crs = metric_crs
    return (transit,)


@app.cell
def _(mo, transit):
    _lines = transit.lines.data
    mo.hstack(
        [
            mo.stat(f"{transit.year} / {transit.week}", label="Year / week"),
            mo.stat(f"{len(transit.stops.data):,}", label="Stops"),
            mo.stat(f"{_lines['route_gid'].nunique():,}", label="Routes"),
            mo.stat(f"{_lines['line_gid'].nunique():,}", label="Lines"),
            mo.stat(str(transit.crs.to_string()), label="CRS"),
        ],
        justify="start",
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Transfers

    Transfers link stops of two lines within a walking distance. A transfer
    takes the walking time (distance / speed) or the minimum transfer time if
    it is longer. Pairs of lines that never connect within the maximum wait
    are dropped.
    """)
    return


@app.cell
def _(mo):
    TRANSFER_DEFAULTS = {
        "min_transfer": 60,
        "max_wait": 900,
        "distance": 300,
        "speed": 1.1,
    }
    transfer_form = (
        mo.md(
            """
        {min_transfer} {max_wait}

        {distance} {speed}
        """
        )
        .batch(
            min_transfer=mo.ui.number(
                0, 600, 10, value=60, label="Minimum transfer (s)"
            ),
            max_wait=mo.ui.number(60, 3600, 60, value=900, label="Maximum wait (s)"),
            distance=mo.ui.number(0, 1000, 10, value=300, label="Walking distance (m)"),
            speed=mo.ui.number(0.5, 2.0, 0.1, value=1.1, label="Walking speed (m/s)"),
        )
        .form(submit_button_label="Build transfers")
    )
    transfer_form
    return TRANSFER_DEFAULTS, transfer_form


@app.cell
def _(TRANSFER_DEFAULTS, mo, transfer_form, transit):
    # defaults until the form is submitted
    transfer_settings = transfer_form.value or TRANSFER_DEFAULTS

    with mo.status.spinner("Building transfers and graph"):
        transit.add_transfers(
            transfer_settings["min_transfer"],
            transfer_settings["max_wait"],
            float(transfer_settings["distance"]),
            speed=transfer_settings["speed"],
        )
        graph = transit.graph()
        graph.prepare()

    _pairs = int(transit.transfers.data["to_line_gid"].list.len().sum())
    mo.md(f"**{_pairs:,}** transfers between line stops.")
    return graph, transfer_settings


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Query

    Start and destination are stops here, but both searches take any point
    (`x`, `y` in the graph CRS): stops within the start distance are reached
    by walking.
    """)
    return


@app.cell
def _(WEEKDAYS, mo, transit):
    _stops = transit.stops.data.sort_values("stop_name")
    stop_options = {
        f"{name} ({stop_id})": gid
        for gid, name, stop_id in zip(
            _stops.index, _stops["stop_name"], _stops["stop_id"], strict=True
        )
    }
    _labels = list(stop_options)

    origin = mo.ui.dropdown(
        stop_options, value=_labels[0], searchable=True, label="Start"
    )
    destination = mo.ui.dropdown(
        stop_options, value=_labels[-1], searchable=True, label="Destination"
    )
    day = mo.ui.dropdown(list(WEEKDAYS), value="tuesday", label="Day")
    hour = mo.ui.slider(4, 23, value=8, show_value=True, label="Hour")
    minute = mo.ui.slider(0, 55, 5, value=0, show_value=True, label="Minute")
    max_travel = mo.ui.slider(
        10, 120, 5, value=45, show_value=True, label="Max travel (min)"
    )
    start_distance = mo.ui.slider(
        0, 1000, 50, value=400, show_value=True, label="Walk to/from stops (m)"
    )
    max_transfers = mo.ui.slider(0, 5, value=2, show_value=True, label="Max transfers")

    mo.vstack(
        [
            mo.hstack([origin, destination], justify="start"),
            mo.hstack([day, hour, minute], justify="start"),
            mo.hstack([max_travel, start_distance, max_transfers], justify="start"),
        ]
    )
    return (
        day,
        destination,
        hour,
        max_transfers,
        max_travel,
        minute,
        origin,
        start_distance,
    )


@app.cell
def _(
    DayTime,
    day,
    destination,
    hour,
    max_transfers,
    max_travel,
    minute,
    origin,
    start_distance,
    transfer_settings,
    transit,
):
    _geometry = transit.stops.data.geometry
    start_point = _geometry.loc[origin.value]
    end_point = _geometry.loc[destination.value]
    start = DayTime(day.value, hour.value, minute.value)
    query = dict(
        start=start,
        max_travel=max_travel.value * 60,
        start_distance=start_distance.value,
        speed=transfer_settings["speed"],
        max_transfers=max_transfers.value,
    )

    def clock(seconds: int) -> str:
        """Clock time of a number of seconds after start"""
        total = start.hours * 3600 + start.minutes * 60 + int(seconds)
        return f"{total // 3600 % 24:02d}:{total % 3600 // 60:02d}"

    return clock, end_point, query, start_point


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. `shortest_distance`: every reachable stop

    One row per reached line stop (index `line_gid`, `stop_sequence`), with
    its number of `transfers` and `time` in seconds from the start. The time
    is the departure of the vehicle from the stop, or its arrival at the last
    stop of a line. A stop served by several lines keeps here its earliest
    time.
    """)
    return


@app.cell
def _(graph, mo, query, start_point):
    with mo.status.spinner("Searching"):
        distances = graph.shortest_distance(start_point.x, start_point.y, **query)

    by_stop = (
        distances.reset_index()
        .sort_values(["time", "transfers"])
        .drop_duplicates("stop_gid")
        .assign(minutes=lambda df: (df["time"] / 60).round(1))[
            ["stop_gid", "stop_name", "transfers", "time", "minutes", "geometry"]
        ]
    )
    return (by_stop, distances)


@app.cell
def _(by_stop, distances, mo, pd):
    mo.stop(
        distances.empty, mo.callout("No stop reached: try another time.", kind="warn")
    )
    _counts = by_stop["transfers"].value_counts().sort_index()
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{len(distances):,}", label="Line stops reached"),
                    mo.stat(f"{len(by_stop):,}", label="Stops reached"),
                ]
                + [
                    mo.stat(f"{n:,}", label=f"Stops with {t} transfer(s)")
                    for t, n in _counts.items()
                ],
                justify="start",
            ),
            mo.ui.table(pd.DataFrame(by_stop.drop(columns="geometry")), page_size=8),
        ]
    )
    return


@app.cell
def _(by_stop, distances, gpd, mo, start_point, transit):
    mo.stop(distances.empty)
    _map = by_stop.set_geometry("geometry").explore(
        column="minutes",
        cmap="viridis_r",
        tooltip=["stop_name", "minutes", "transfers"],
        marker_kwds={"radius": 4},
    )
    gpd.GeoDataFrame(
        {"name": ["start"]}, geometry=[start_point], crs=transit.crs
    ).explore(m=_map, color="red", marker_kwds={"radius": 8})
    _map
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. `shortest_path`: from start to destination

    One row per leg, in order: `walk` to the first stop, `ride` on a line,
    `transfer` walk between two lines, ..., `walk` to the destination.
    `departure` and `arrival` are in seconds from the start, `wait` is the time
    spent at a stop before a ride. The path is the earliest arrival at the
    destination, then the fewest transfers.
    """)
    return


@app.cell
def _(end_point, graph, mo, query, start_point):
    with mo.status.spinner("Searching"):
        path = graph.shortest_path(
            start_point.x, start_point.y, to_x=end_point.x, to_y=end_point.y, **query
        )
    return (path,)


@app.cell
def _(clock, mo, path, pd):
    mo.stop(
        path.empty,
        mo.callout(
            "Destination not reached within the maximum travel time.", kind="warn"
        ),
    )

    def describe(leg) -> str:
        times = f"{clock(leg.departure)} → {clock(leg.arrival)}"
        if leg.mode == "ride":
            wait = f", after {leg.wait // 60} min wait" if leg.wait >= 60 else ""
            return (
                f"- {times} **{leg.route_name}** from {leg.from_stop_name} "
                f"to {leg.to_stop_name}{wait}"
            )
        origin = "start" if pd.isna(leg.from_stop_name) else leg.from_stop_name
        target = "destination" if pd.isna(leg.to_stop_name) else leg.to_stop_name
        what = "walk" if leg.mode == "walk" else "transfer"
        return f"- {times} {what} of {leg.distance:.0f} m from {origin} to {target}"

    _legs = [describe(leg) for leg in path.itertuples()]
    _total = int(path["arrival"].iloc[-1])
    _rides = int((path["mode"] == "ride").sum())
    mo.md(
        f"**Arrival {clock(_total)}**, after {_total // 60} min, "
        f"with {_rides - 1} transfer(s):\n\n" + "\n".join(_legs)
    )
    return


@app.cell
def _(mo, path, pd):
    mo.stop(path.empty)
    mo.ui.table(pd.DataFrame(path.drop(columns="geometry")), selection=None)
    return


@app.cell
def _(end_point, gpd, mo, path, start_point, transit):
    mo.stop(path.empty)
    _colors = {"walk": "#2ca02c", "transfer": "#ff7f0e", "ride": "#1f77b4"}
    _map = None
    for _mode, _legs in path.groupby("mode", sort=False):
        _map = _legs.explore(
            m=_map,
            color=_colors[_mode],
            name=_mode,
            tooltip=["mode", "route_name", "from_stop_name", "to_stop_name"],
            style_kwds={"weight": 6 if _mode == "ride" else 3},
        )
    gpd.GeoDataFrame(
        {"name": ["start", "destination"]},
        geometry=[start_point, end_point],
        crs=transit.crs,
    ).explore(m=_map, color="black", marker_kwds={"radius": 7})
    _map
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Going further

    - `graph.shortest_distances(origins, start, max_travel, start_distance)`
      runs `shortest_distance` for many origins (points or a GeoSeries) in
      parallel processes.
    - `transit.filter_time(...)` or `transit.filter_box(...)` reduce the
      network before building the graph.
    """)
    return


if __name__ == "__main__":
    app.run()
