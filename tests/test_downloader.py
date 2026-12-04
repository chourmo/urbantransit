"""Tests of urbantransit.downloader.

Offline tests use small fake API answers shaped like the real ones.
Tests marked `network` call the real APIs: run them with `pytest -m network`.
"""

import asyncio
import functools
import http.server
import threading

import pandas as pd
import pytest

from urbantransit.downloader import GEO_API_URL, TransportDataGouv

# ----------------------------------------------------------------- fake data
AOMS = {
    "features": [
        {
            "properties": {
                "nom": "Rennes Métropole",
                "siren": "243500139",
                "insee_commune_principale": "35238",
                "departement": "35",
            }
        },
        {
            "properties": {
                "nom": "Île-de-France Mobilités",
                "siren": "287500078",
                "insee_commune_principale": "75056",
                "departement": "75",
            }
        },
        # A region acting as AOM appears once per CC, with the same SIREN
        {
            "properties": {
                "nom": "Région Bretagne (CC de Belle Ile en Mer)",
                "siren": "233500016",
                "insee_commune_principale": "56241",
                "departement": "56",
            }
        },
        {
            "properties": {
                "nom": "Région Bretagne (CC Leff Armor Communauté)",
                "siren": "233500016",
                "insee_commune_principale": "22158",
                "departement": "22",
            }
        },
    ]
}


def resource(id, format="GTFS", title="Réseau", url=None, **kw):
    return {
        "id": id,
        "format": format,
        "title": title,
        "type": "main",
        "is_available": True,
        "updated": "2026-11-01",
        "url": url or f"https://example.org/{id}.zip",
        **kw,
    }


DATASETS = [
    {  # owned by Rennes Métropole, covers its EPCI
        "id": "d1",
        "slug": "star-rennes",
        "title": "Réseau STAR",
        "type": "public-transit",
        "legal_owners": [{"type": "aom", "siren": "243500139"}],
        "covered_area": [
            {"type": "epci", "insee": "243500139", "nom": "Rennes Métropole"}
        ],
        "resources": [
            resource(11, "GTFS", "STAR GTFS"),
            resource(12, "gtfs-rt", "STAR temps réel"),
            resource(13, "NeTEx", "STAR NeTEx", is_available=False),
        ],
    },
    {  # owned by region Bretagne (insee, no siren), covers the region
        "id": "d2",
        "slug": "breizhgo",
        "title": "BreizhGo",
        "type": "public-transit",
        "legal_owners": [{"type": "region", "insee": "53", "name": "Bretagne"}],
        "covered_area": [{"type": "region", "insee": "53", "nom": "Bretagne"}],
        "resources": [resource(21, "GTFS", "BreizhGo cars")],
    },
    {  # a commune of Bretagne, known only through its departement
        "id": "d3",
        "slug": "vannes",
        "title": "Kicéo Vannes",
        "type": "public-transit",
        "legal_owners": [],
        "covered_area": [{"type": "commune", "insee": "56260", "nom": "Vannes"}],
        "resources": [resource(31, "GTFS", "Kicéo")],
    },
    {  # PACA, named with a typographic apostrophe
        "id": "d4",
        "slug": "zou",
        "title": "ZOU",
        "type": "public-transit",
        "legal_owners": [],
        "covered_area": [
            {"type": "departement", "insee": "13", "nom": "Bouches-du-Rhône"}
        ],
        "resources": [resource(41, "GTFS", "ZOU")],
    },
    {  # national dataset
        "id": "d5",
        "slug": "sncf",
        "title": "SNCF",
        "type": "public-transit",
        "legal_owners": [],
        "covered_area": [{"type": "pays", "insee": "FR", "nom": "France"}],
        "resources": [resource(51, "GTFS", "TER")],
    },
    {  # other dataset type
        "id": "d6",
        "slug": "velos-rennes",
        "title": "Vélos Rennes",
        "type": "bike-data",
        "legal_owners": [{"type": "aom", "siren": "243500139"}],
        "covered_area": [
            {"type": "epci", "insee": "243500139", "nom": "Rennes Métropole"}
        ],
        "resources": [resource(61, "gbfs", "Vélos GBFS")],
    },
]

GEO = {
    "regions": [
        {"code": "53", "nom": "Bretagne"},
        {"code": "93", "nom": "Provence-Alpes-Côte d'Azur"},
        {"code": "11", "nom": "Île-de-France"},
        {"code": "94", "nom": "Corse"},
    ],
    "departements": [
        {"code": "35", "codeRegion": "53"},
        {"code": "56", "codeRegion": "53"},
        {"code": "13", "codeRegion": "93"},
        {"code": "75", "codeRegion": "11"},
    ],
    "epcis": [{"code": "243500139", "codesRegions": ["53"]}],
}


@pytest.fixture
def api(monkeypatch):
    """TransportDataGouv answering with the fake data, no network."""
    tdg = TransportDataGouv()

    def fake_get_json(path, base=None, **params):
        if base == GEO_API_URL:
            return GEO[path]
        return {"datasets": DATASETS, "aoms/geojson": AOMS}[path]

    monkeypatch.setattr(tdg, "_get_json", fake_get_json)
    return tdg


# ------------------------------------------------------------------ find_aom
@pytest.mark.parametrize(
    "key", ["243500139", "35238", "Rennes Métropole", "rennes metropole", "Rennes"]
)
def test_find_aom(api, key):
    assert api.find_aom(key)["siren"] == "243500139"


def test_find_aom_unknown(api):
    with pytest.raises(ValueError, match="No AOM"):
        api.find_aom("Lyon")


def test_find_aom_shared_siren(api):
    with pytest.raises(ValueError, match="matches 2 AOMs"):
        api.find_aom("233500016")


def test_find_aom_ambiguous_name(api):
    with pytest.raises(ValueError, match="Several AOMs"):
        api.find_aom("Région Bretagne")


# ------------------------------------------------------------------- regions
@pytest.mark.parametrize(
    "key, code",
    [
        ("53", "53"),
        ("Bretagne", "53"),
        ("bretagne", "53"),
        ("Provence", "93"),
        ("Provence-Alpes-Côte d’Azur", "93"),
        ("ile-de-france", "11"),
    ],
)
def test_find_region(api, key, code):
    assert api.find_region(key) == code


def test_find_region_unknown(api):
    with pytest.raises(ValueError, match="No region"):
        api.find_region("Atlantis")


def test_dataset_regions(api):
    regions = {d["id"]: api._dataset_regions(d) for d in DATASETS}
    assert regions == {
        "d1": {"53"},
        "d2": {"53"},
        "d3": {"53"},
        "d4": {"93"},
        "d5": set(),
        "d6": {"53"},
    }


# -------------------------------------------------------------------- search
def ids(df):
    return sorted(df["resource_id"])


def test_search_defaults(api):
    # public transit only, no real-time feed, available only
    assert ids(api.search()) == [11, 21, 31, 41, 51]


def test_search_aom(api):
    assert ids(api.search(aom="Rennes")) == [11]


def test_search_region(api):
    assert ids(api.search(region="Bretagne")) == [11, 21, 31]


def test_search_format_keeps_realtime(api):
    assert ids(api.search(format="GTFS-RT")) == [12]


def test_search_realtime(api):
    assert ids(api.search(aom="Rennes", realtime=True)) == [11, 12]


def test_search_unavailable(api):
    assert ids(api.search(aom="Rennes", available_only=False)) == [11, 13]


def test_search_type_none(api):
    assert ids(api.search(type=None, aom="Rennes", realtime=True)) == [11, 12, 61]


@pytest.mark.parametrize("dataset", ["d3", "vannes", "kiceo"])
def test_search_dataset(api, dataset):
    assert ids(api.search(dataset=dataset)) == [31]


def test_search_title(api):
    assert ids(api.search(title="cars")) == [21]


def test_search_empty_has_columns(api):
    df = api.search(title="nothing like this")
    assert df.empty and "url" in df.columns


# ----------------------------------------------------------------- filenames
def row(**kw):
    base = {
        "dataset_slug": "star-rennes",
        "dataset_id": "d1",
        "resource_id": 11,
        "format": "GTFS",
        "url": "https://example.org/feed",
    }
    return pd.Series({**base, **kw})


@pytest.mark.parametrize(
    "kw, expected",
    [
        ({}, "star-rennes_11.zip"),  # archive format, URL without suffix
        ({"format": "NeTEx", "url": "https://x/a.xml"}, "star-rennes_11.zip"),
        ({"format": "csv", "url": "https://x/a.CSV"}, "star-rennes_11.csv"),
        ({"format": "csv"}, "star-rennes_11.csv"),  # suffix from format
        ({"format": "csv lonlat/xy"}, "star-rennes_11.csv_lonlat_xy"),
        ({"format": None}, "star-rennes_11.bin"),
        ({"dataset_slug": float("nan")}, "d1_11.zip"),
        ({"dataset_slug": "a b/c"}, "a_b_c_11.zip"),
    ],
)
def test_filename(kw, expected):
    assert TransportDataGouv._filename(row(**kw)) == expected


# ------------------------------------------------------------------ download
@pytest.fixture
def server(tmp_path):
    """Local HTTP server serving tmp_path/srv, yields its base URL."""
    root = tmp_path / "srv"
    root.mkdir()
    (root / "ok.zip").write_bytes(b"x" * 1_000_000)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
    handler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def resources(*urls):
    return pd.DataFrame(
        [
            {
                "dataset_slug": "ds",
                "dataset_id": "d",
                "resource_id": i,
                "format": "GTFS",
                "url": u,
            }
            for i, u in enumerate(urls)
        ]
    )


def test_download(server, tmp_path):
    out = tmp_path / "out"
    paths = TransportDataGouv().download(out, resources=resources(f"{server}/ok.zip"))
    assert [p.name for p in paths] == ["ds_0.zip"]
    assert paths[0].stat().st_size == 1_000_000


def test_download_failures_do_not_stop_batch(server, tmp_path):
    out = tmp_path / "out"
    res = resources(
        f"{server}/ok.zip", f"{server}/missing.zip", "http://127.0.0.1:1/x.zip"
    )
    paths = TransportDataGouv(timeout=5).download(out, resources=res)
    assert [p.name for p in paths] == ["ds_0.zip"]
    assert sorted(p.name for p in out.iterdir()) == ["ds_0.zip"]  # no .part left


def test_download_skips_existing(server, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "ds_0.zip").write_bytes(b"old")
    paths = TransportDataGouv().download(out, resources=resources(f"{server}/ok.zip"))
    assert paths[0].read_bytes() == b"old"
    paths = TransportDataGouv().download(
        out, resources=resources(f"{server}/ok.zip"), overwrite=True
    )
    assert paths[0].stat().st_size == 1_000_000


def test_download_duplicates(server, tmp_path):
    res = pd.concat([resources(f"{server}/ok.zip")] * 2)
    paths = TransportDataGouv().download(tmp_path / "out", resources=res)
    assert len(paths) == 1


def test_download_empty(tmp_path):
    assert TransportDataGouv().download(tmp_path, resources=resources()) == []


def test_download_resources_and_criteria(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        TransportDataGouv().download(tmp_path, resources=resources(), aom="x")


def test_download_inside_running_loop(server, tmp_path):
    async def main():  # as in Jupyter: a loop is already running
        return TransportDataGouv().download(
            tmp_path, resources=resources(f"{server}/ok.zip")
        )

    assert len(asyncio.run(main())) == 1


# ------------------------------------------------------------- real API
@pytest.fixture(scope="module")
def real_api():
    return TransportDataGouv()


@pytest.mark.network
def test_real_find_aom(real_api):
    assert real_api.find_aom("287500078")["nom"] == "Île-de-France Mobilités"
    assert real_api.find_aom("Rennes Métropole")["siren"] == "243500139"


@pytest.mark.network
def test_real_search_aom(real_api):
    df = real_api.search(aom="Rennes Métropole", format="GTFS")
    assert not df.empty


@pytest.mark.network
def test_real_search_region(real_api):
    df = real_api.search(region="Bretagne", format="GTFS")
    # many local networks, not only the few region-wide datasets
    assert df["dataset_id"].nunique() > 10


@pytest.mark.network
def test_real_download(real_api, tmp_path):
    df = real_api.search(aom="Rennes Métropole", format="GTFS").head(1)
    paths = real_api.download(tmp_path, resources=df)
    assert len(paths) == 1 and paths[0].stat().st_size > 0
