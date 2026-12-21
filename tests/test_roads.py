import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from urbantransit import EgressTable, RoadGraph

CRS = "EPSG:2154"
STEP = 100.0  # metres between grid nodes
SPEED = 1.0  # metres per second on roads
SNAP = 1.1  # walking speed from a point to its node


def grid(n=8):
    """n x n street grid: node i * n + j at (j * STEP, i * STEP)"""
    edges = []
    for i in range(n):
        for j in range(n):
            if j + 1 < n:
                edges.append((i * n + j, i * n + j + 1))
            if i + 1 < n:
                edges.append((i * n + j, (i + 1) * n + j))

    def point(k):
        return (k % n) * STEP, (k // n) * STEP

    return gpd.GeoDataFrame(
        {"from": [a for a, _ in edges], "to": [b for _, b in edges]},
        geometry=[shapely.LineString([point(a), point(b)]) for a, b in edges],
        crs=CRS,
    )


def stops_frame(xy, times, ids=None):
    """Result of shortest_distance: stop points with stop_gid and time"""
    ids = np.arange(len(xy)) if ids is None else ids
    return gpd.GeoDataFrame(
        {"stop_gid": ids, "time": np.asarray(times, dtype=float)},
        geometry=gpd.points_from_xy(*np.asarray(xy, dtype=float).T),
        crs=CRS,
    )


def as_series(result):
    """node id -> time of a spread result"""
    return result.set_index("node")["time"].sort_index()


def reference(road_graph, xy, times, max_travel, cap=None):
    """Best time of each node from points left at times: one Dijkstra per
    point from its nearest node, the walk to the node included; within cap
    of walk and road if given."""
    graph = road_graph.graph
    points = gpd.GeoSeries(gpd.points_from_xy(*np.asarray(xy, dtype=float).T), crs=CRS)
    snapped = graph.snap(points)
    best = {}
    for (_, row), t in zip(snapped.iterrows(), times, strict=True):
        start = int(row["node"])
        road = graph.isochrones(pd.Series([0.0], index=[start]))
        for (_, node), d in road.items():
            egress = row["distance"] / SNAP + d
            total = t + egress
            if total <= max_travel and (cap is None or egress <= cap):
                best[node] = min(best.get(node, np.inf), total)
    return pd.Series(best, dtype=float).sort_index()


def test_road_graph_keeps_the_fastest_parallel_edge_and_drops_edges_without_time():
    a, b, c = (0, 0), (100, 0), (200, 0)
    roads = gpd.GeoDataFrame(
        {"from": [1, 1, 2, 3], "to": [2, 2, 3, 3]},
        geometry=[
            shapely.LineString([a, b]),
            shapely.LineString([a, b]),
            shapely.LineString([b, c]),
            shapely.LineString([c, c]),
        ],
        crs=CRS,
    )
    graph = RoadGraph(roads, [50.0, 20.0, np.nan, 5.0])
    # the edge 2-3 has no time: node 3 is only reached by its self loop
    assert graph.node_ids.tolist() == [1, 2, 3]
    result = graph.spread(
        stops_frame([a], [0.0]), shapely.Point(a), 1000, from_start=False
    )
    assert as_series(result).to_dict() == {1: 0.0, 2: 20.0}
    result = graph.spread(
        stops_frame([b], [0.0]), shapely.Point(b), 1000, from_start=False
    )
    assert as_series(result).to_dict() == {1: 20.0, 2: 0.0}


def test_road_graph_needs_a_projected_crs():
    roads = grid(2).to_crs(4326)
    with pytest.raises(ValueError, match="Geographic CRS"):
        RoadGraph(roads, np.ones(len(roads)))


def test_directed_edges_are_used_one_way():
    roads = grid(2)
    graph = RoadGraph(roads, roads.length / SPEED, directed=True)
    # from node 3 (100, 100), no edge leaves
    result = graph.spread(
        stops_frame([(100, 100)], [0]), shapely.Point(0, 0), 1000, from_start=False
    )
    assert result["node"].tolist() == [3]


def test_spread_from_stops_and_start():
    roads = grid()
    graph = RoadGraph(roads, roads.length / SPEED)
    xy = [(110, 0), (500, 330)]
    times = [100.0, 250.0]
    start = shapely.Point(700, 690)
    result = graph.spread(
        stops_frame(xy, times), start, 600, max_snap=400, snap_speed=SNAP
    )
    expected = reference(graph, xy + [(start.x, start.y)], times + [0.0], 600)
    pd.testing.assert_series_equal(as_series(result), expected, check_names=False)
    assert result.crs == CRS
    assert (result.geometry.x.to_numpy() % STEP == 0).all()

    # exit time: added to the time of each stop
    result = graph.spread(
        stops_frame(xy, times), start, 600, from_start=False, exit_time=[60, 0]
    )
    expected = reference(graph, xy, [160.0, 250.0], 600)
    pd.testing.assert_series_equal(as_series(result), expected, check_names=False)


def test_spread_from_exchanges_only():
    roads = grid()
    graph = RoadGraph(roads, roads.length / SPEED)
    # stop 0 is 50 m from the exchange, stop 1 is far from any
    stops = stops_frame([(300, 250), (0, 700)], [100.0, 0.0])
    exchanges = gpd.GeoSeries.from_xy([300], [300], crs=CRS)
    result = graph.spread(
        stops,
        shapely.Point(0, 0),
        800,
        from_start=False,
        exchanges=exchanges,
        exchange_distance=100,
        exchange_time=120,
    )
    # the exchange: stop time + walk to it + exchange time
    at_exchange = 100.0 + 50 / SNAP + 120
    expected = reference(graph, [(300, 300)], [at_exchange], 800)
    pd.testing.assert_series_equal(as_series(result), expected, check_names=False)


def test_egress_cap_gives_the_best_time_within_the_cap():
    roads = grid(10)
    graph = RoadGraph(roads, roads.length / SPEED)
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 900, (12, 2))
    times = rng.uniform(0, 600, 12)
    stops = stops_frame(xy, times, ids=np.arange(100, 112))
    start = shapely.Point(450, 450)
    table = EgressTable(graph, stops.set_index("stop_gid").geometry, 500)

    for cap in (150, 300, 500):
        result = graph.spread(
            stops, start, 900, from_start=False, max_egress=cap, table=table
        )
        expected = reference(graph, xy, times, 900, cap=cap)
        pd.testing.assert_series_equal(
            as_series(result), expected, check_names=False, atol=1e-3
        )
        # from the start too: a walk within the cap
        result = graph.spread(stops, start, 900, max_egress=cap, table=table)
        expected = reference(
            graph, np.vstack([xy, [[450, 450]]]), np.r_[times, 0.0], 900, cap=cap
        )
        pd.testing.assert_series_equal(
            as_series(result), expected, check_names=False, atol=1e-3
        )


def test_egress_cap_reaches_nodes_a_full_search_would_give_to_another_stop():
    roads = grid()
    graph = RoadGraph(roads, roads.length / SPEED)
    # stop 1 reached early, far from node (700, 0); stop 2 later, next to it
    stops = stops_frame([(0, 0), (700, 100)], [0.0, 650.0], ids=[1, 2])
    table = EgressTable(graph, stops.set_index("stop_gid").geometry, 300)
    full = as_series(graph.spread(stops, shapely.Point(0, 0), 900, from_start=False))
    capped = as_series(
        graph.spread(
            stops,
            shapely.Point(0, 0),
            900,
            from_start=False,
            max_egress=300,
            table=table,
        )
    )
    node = 7  # (700, 0)
    # without a cap, stop 1 walks there in 700 s (stop 2: 650 + 100 s); within
    # 300 s of road, only stop 2 reaches it
    assert full[node] == pytest.approx(700, abs=0.01)
    assert capped[node] == pytest.approx(750, abs=0.01)


def test_egress_cap_needs_a_table_within_its_cap():
    roads = grid(3)
    graph = RoadGraph(roads, roads.length / SPEED)
    stops = stops_frame([(0, 0)], [0.0])
    with pytest.raises(ValueError, match="EgressTable"):
        graph.spread(stops, shapely.Point(0, 0), 600, max_egress=100)
    table = EgressTable(graph, stops.set_index("stop_gid").geometry, 100)
    with pytest.raises(ValueError, match="above"):
        graph.spread(stops, shapely.Point(0, 0), 600, max_egress=200, table=table)


def test_egress_table_ignores_points_too_far_from_the_network():
    roads = grid(3)
    graph = RoadGraph(roads, roads.length / SPEED)
    points = gpd.GeoSeries.from_xy([0, 5000], [0, 5000], crs=CRS, index=[1, 2])
    table = EgressTable(graph, points, 300, max_snap=400)
    found, time = table.spread([2], [0.0], 1000)
    assert len(found) == 0
    found, time = table.spread([1, 99], [0.0, 0.0], 1000)
    # within 300 m of node 0: all nodes but the far corner
    assert sorted(graph.node_ids[found].tolist()) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert table.nbytes > 0


@pytest.mark.parametrize("cap", [None, 300])
def test_spread_many_is_spread_for_each_origin(cap):
    roads = grid()
    graph = RoadGraph(roads, roads.length / SPEED)
    rng = np.random.default_rng(1)
    stop_xy = rng.uniform(0, 700, (9, 2))
    origins = gpd.GeoSeries.from_xy(
        [100, 600, 300], [100, 200, 650], crs=CRS, index=["a", "b", "c"]
    )
    parts = []
    for label in ["a", "b"]:  # no stop reached from c
        ids = rng.choice(9, 4, replace=False)
        part = stops_frame(stop_xy[ids], rng.uniform(0, 300, 4), ids=ids)
        part.index = pd.MultiIndex.from_product(
            [[label], range(4)], names=["origin", "row"]
        )
        parts.append(part)
    reached = pd.concat(parts)
    table = None
    if cap is not None:
        table = EgressTable(graph, stops_frame(stop_xy, np.zeros(9)).geometry, cap)

    many = graph.spread_many(reached, origins, 900, max_egress=cap, table=table)
    assert set(many["origin"]) == {"a", "b", "c"}
    for label, start in origins.items():
        rows = reached[reached.index.get_level_values("origin") == label]
        one = graph.spread(rows, start, 900, max_egress=cap, table=table)
        part = many[many["origin"] == label].drop(columns="origin")
        pd.testing.assert_frame_equal(
            part.reset_index(drop=True), one.reset_index(drop=True)
        )

    with pytest.raises(ValueError, match="not in origins"):
        graph.spread_many(reached, origins.iloc[:1], 900)


@pytest.mark.parametrize("cap", [None, 400])
def test_spread_many_with_exchanges_is_spread_for_each_origin(cap):
    roads = grid()
    graph = RoadGraph(roads, roads.length / SPEED)
    rng = np.random.default_rng(2)
    stop_xy = rng.uniform(0, 700, (9, 2))
    exchanges = gpd.GeoSeries.from_xy(
        [150, 450, 650], [150, 500, 100], crs=CRS, index=["P1", "P2", "P3"]
    )
    origins = gpd.GeoSeries.from_xy([100, 600], [100, 200], crs=CRS, index=["a", "b"])
    parts = []
    for label in origins.index:
        ids = rng.choice(9, 5, replace=False)
        part = stops_frame(stop_xy[ids], rng.uniform(0, 300, 5), ids=ids)
        part.index = pd.MultiIndex.from_product(
            [[label], range(5)], names=["origin", "row"]
        )
        parts.append(part)
    reached = pd.concat(parts)
    table = None if cap is None else EgressTable(graph, exchanges, cap)
    options = dict(
        exchanges=exchanges,
        exchange_distance=250,
        exchange_time=60,
        max_egress=cap,
        table=table,
    )

    many = graph.spread_many(reached, origins, 900, from_start=False, **options)
    for label, start in origins.items():
        rows = reached[reached.index.get_level_values("origin") == label]
        one = graph.spread(rows, start, 900, from_start=False, **options)
        part = many[many["origin"] == label].drop(columns="origin")
        pd.testing.assert_frame_equal(
            part.reset_index(drop=True), one.reset_index(drop=True)
        )
