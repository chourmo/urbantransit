# Download resources from transport.data.gouv.fr
import asyncio
import http.client
import json
import re
import shutil
import unicodedata
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .utils.logging import transitlog

API_URL = "https://transport.data.gouv.fr/api"
GEO_API_URL = "https://geo.api.gouv.fr"

# Real-time feeds: endpoints to poll rather than files to download
REALTIME_FORMATS = {"gtfs-rt", "gbfs", "siri", "siri lite"}

# Formats published as zip archives whatever the URL looks like
ARCHIVE_FORMATS = {"gtfs": ".zip", "netex": ".zip"}

RESOURCE_COLUMNS = [
    "dataset_id",
    "dataset_title",
    "dataset_slug",
    "dataset_type",
    "resource_id",
    "title",
    "format",
    "type",
    "updated",
    "is_available",
    "url",
]


def _norm(text: str) -> str:
    """Lowercase and strip accents for tolerant name comparisons."""
    text = unicodedata.normalize("NFKD", str(text)).replace("\u2019", "'")
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


def _value(x):
    """x, or None if it is missing (None, NaN or empty string)."""
    if x is None or (isinstance(x, float) and pd.isna(x)) or x == "":
        return None
    return x


def _departement(insee: str) -> str:
    """Departement code of a commune INSEE code (3 characters overseas)."""
    return insee[:3] if insee.startswith("97") else insee[:2]


class TransportDataGouv:
    """Download resources from https://transport.data.gouv.fr.

    Uses the public API (https://transport.data.gouv.fr/swaggerui) to list
    datasets and resources, optionally restricted to the datasets of an AOM
    (Autorité Organisatrice de la Mobilité), and downloads them to a folder.

    Parameters
    ----------
    timeout : float
        Network timeout in seconds.

    Examples
    --------
    >>> api = TransportDataGouv()
    >>> api.download("data", aom="Île-de-France Mobilités", format="GTFS")
    >>> api.download("data", region="Bretagne", format="GTFS")
    >>> await api.download_async("data", region="Bretagne", format="GTFS")  # async
    >>> api.download("data", aom="287500078", format="GTFS", title="métro")
    """

    def __init__(self, timeout: float = 60):
        self.timeout = timeout
        self._datasets: list[dict] | None = None
        self._aoms: list[dict] | None = None
        self._geo: dict[str, dict] | None = None

    # ------------------------------------------------------------------ API
    def _open(self, url: str):
        req = urllib.request.Request(url, headers={"User-Agent": "urbantransit"})
        return urllib.request.urlopen(req, timeout=self.timeout)

    def _get(self, url: str) -> bytes:
        with self._open(url) as resp:
            return resp.read()

    def _get_json(self, path: str, base: str = API_URL, **params):
        url = f"{base}/{path.lstrip('/')}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        return json.loads(self._get(url))

    def datasets(self, refresh: bool = False) -> list[dict]:
        """All datasets published on the portal (cached)."""
        if refresh or self._datasets is None:
            self._datasets = self._get_json("datasets")
        return self._datasets

    def aoms(self, refresh: bool = False) -> pd.DataFrame:
        """All AOMs with name, siren, main commune INSEE code (cached)."""
        if refresh or self._aoms is None:
            data = self._get_json("aoms/geojson")
            self._aoms = [f["properties"] for f in data["features"]]
        return pd.DataFrame(self._aoms)

    def find_aom(self, aom: str) -> dict:
        """Find an AOM by SIREN, main commune INSEE code or (part of) its name.

        Raises ValueError if no AOM or several AOMs match. A region acting
        as AOM for several communautés de communes appears once per CC with
        the same SIREN: select one by name, or use `region` in `search`.
        """
        aoms = self.aoms()
        key = str(aom).strip()
        exact = aoms[(aoms["siren"] == key) | (aoms["insee_commune_principale"] == key)]
        if len(exact) == 1:
            return exact.iloc[0].to_dict()
        if len(exact) > 1:
            options = ", ".join(exact["nom"].head(5))
            raise ValueError(
                f"{aom!r} matches {len(exact)} AOMs ({options}, ...): "
                "give the AOM name, or use region= for a regional AOM"
            )

        names = aoms["nom"].map(_norm)
        k = _norm(key)
        found = aoms[names == k]
        if found.empty:
            found = aoms[names.str.contains(re.escape(k))]
        if found.empty:
            raise ValueError(f"No AOM matching {aom!r}")
        if len(found) > 1:
            options = ", ".join(found["nom"].head(10))
            raise ValueError(f"Several AOMs match {aom!r}: {options}")
        return found.iloc[0].to_dict()

    # --------------------------------------------------------------- search
    @staticmethod
    def _belongs_to_aom(dataset: dict, aom: dict) -> bool:
        siren = aom["siren"]
        if any(o.get("siren") == siren for o in dataset.get("legal_owners") or []):
            return True
        for area in dataset.get("covered_area") or []:
            if area.get("type") == "epci" and area.get("insee") == siren:
                return True
            if (
                area.get("type") == "commune"
                and area.get("insee") == aom["insee_commune_principale"]
            ):
                return True
        return False

    def _geo_tables(self) -> dict[str, dict]:
        """Region names and departement / EPCI to region codes (cached).

        From https://geo.api.gouv.fr, used to place datasets covering
        communes, EPCIs or departements in their region.
        """
        if self._geo is None:
            regions = self._get_json("regions", base=GEO_API_URL)
            deps = self._get_json("departements", base=GEO_API_URL)
            epcis = self._get_json(
                "epcis", base=GEO_API_URL, fields="code,codesRegions"
            )
            self._geo = {
                "regions": {r["code"]: r["nom"] for r in regions},
                "departements": {d["code"]: d["codeRegion"] for d in deps},
                "epcis": {e["code"]: e.get("codesRegions") or [] for e in epcis},
            }
        return self._geo

    def find_region(self, region: str) -> str:
        """Region INSEE code from a code or (part of) a name, e.g. "Bretagne".

        Raises ValueError if no region or several regions match.
        """
        names = self._geo_tables()["regions"]
        key = _norm(region)
        if key in names:
            return key
        found = [c for c, n in names.items() if _norm(n) == key]
        if not found:
            found = [c for c, n in names.items() if key in _norm(n)]
        if len(found) == 1:
            return found[0]
        if not found:
            raise ValueError(f"No region matching {region!r}")
        options = ", ".join(names[c] for c in found)
        raise ValueError(f"Several regions match {region!r}: {options}")

    def _dataset_regions(self, dataset: dict) -> set[str]:
        """INSEE codes of the regions covered by or owning a dataset.

        National datasets (covered area "pays") belong to no region.
        """
        geo = self._geo_tables()
        out = set()
        for o in dataset.get("legal_owners") or []:
            if o.get("type") == "region" and o.get("insee"):
                out.add(o["insee"])
        for a in dataset.get("covered_area") or []:
            kind, code = a.get("type"), a.get("insee") or ""
            if kind == "region":
                out.add(code)
            elif kind == "departement" and code in geo["departements"]:
                out.add(geo["departements"][code])
            elif kind == "commune" and _departement(code) in geo["departements"]:
                out.add(geo["departements"][_departement(code)])
            elif kind == "epci" and code in geo["epcis"]:
                out.update(geo["epcis"][code])
        return out

    def search(
        self,
        aom: str | None = None,
        region: str | None = None,
        type: str | None = "public-transit",
        format: str | None = None,
        title: str | None = None,
        dataset: str | None = None,
        resource_type: str | None = None,
        available_only: bool = True,
        realtime: bool = False,
    ) -> pd.DataFrame:
        """List resources matching the criteria, one row per resource.

        Parameters
        ----------
        aom : str, optional
            AOM SIREN, main commune INSEE code or name. Keeps the datasets
            owned by the AOM or covering its EPCI / main commune.
        region : str, optional
            Region INSEE code or (part of) its name, e.g. "53" or "Bretagne".
            Keeps the datasets owned by the region or covering a commune,
            EPCI, departement of the region or the region itself.
        type : str, optional
            Dataset type, e.g. "public-transit", "bike-data" (None for all).
        format : str, optional
            Resource format, e.g. "GTFS", "NeTEx", "gtfs-rt" (case insensitive).
        title : str, optional
            Text contained in the resource title (case/accent insensitive).
        dataset : str, optional
            Dataset id, slug, or text contained in the dataset title.
        resource_type : str, optional
            Resource type, e.g. "main", "documentation", "other".
        available_only : bool
            Only keep resources flagged as available.
        realtime : bool
            Keep real-time feeds (GTFS-RT, GBFS, SIRI), which are endpoints
            to poll rather than files. Ignored when `format` is given.
        """
        aom_info = self.find_aom(aom) if aom is not None else None
        if aom_info is not None:
            transitlog.info("AOM: %s (%s)", aom_info["nom"], aom_info["siren"])
        region_code = self.find_region(region) if region is not None else None
        if region_code is not None:
            name = self._geo_tables()["regions"][region_code]
            transitlog.info("Region: %s (%s)", name, region_code)

        rows = []
        for ds in self.datasets():
            if type and ds.get("type") != type:
                continue
            if aom_info is not None and not self._belongs_to_aom(ds, aom_info):
                continue
            if region_code and region_code not in self._dataset_regions(ds):
                continue
            if (
                dataset
                and dataset not in (ds.get("id"), ds.get("slug"))
                and _norm(dataset) not in _norm(ds.get("title") or "")
            ):
                continue
            for r in ds.get("resources") or []:
                fmt = _norm(r.get("format") or "")
                if format and fmt != _norm(format):
                    continue
                if not format and not realtime and fmt in REALTIME_FORMATS:
                    continue
                if title and _norm(title) not in _norm(r.get("title") or ""):
                    continue
                if resource_type and r.get("type") != resource_type:
                    continue
                if available_only and not r.get("is_available", True):
                    continue
                rows.append(
                    {
                        "dataset_id": ds.get("id"),
                        "dataset_title": ds.get("title"),
                        "dataset_slug": ds.get("slug"),
                        "dataset_type": ds.get("type"),
                        "resource_id": r.get("id"),
                        "title": r.get("title"),
                        "format": r.get("format"),
                        "type": r.get("type"),
                        "updated": r.get("updated"),
                        "is_available": r.get("is_available"),
                        "url": r.get("url") or r.get("original_url"),
                    }
                )
        if not rows:
            transitlog.warning("No resource matches the search criteria")
        return pd.DataFrame(rows, columns=RESOURCE_COLUMNS)

    # ------------------------------------------------------------- download
    @staticmethod
    def _filename(row) -> str:
        """<dataset slug>_<resource id><suffix>, suffix from format or URL."""
        fmt = re.sub(r"[^\w-]+", "_", _norm(_value(row["format"]) or ""))
        url_suffix = Path(urllib.parse.urlparse(str(row["url"])).path).suffix
        suffix = (
            ARCHIVE_FORMATS.get(fmt)
            or url_suffix.lower()
            or (f".{fmt}" if fmt else ".bin")
        )
        name = _value(row["dataset_slug"]) or _value(row["dataset_id"]) or "dataset"
        slug = re.sub(r"[^\w-]+", "_", str(name))
        return f"{slug}_{row['resource_id']}{suffix}"

    def _fetch_to(self, url: str, path: Path) -> None:
        """Stream url to path through a temporary .part file."""
        tmp = path.with_name(path.name + ".part")
        try:
            with self._open(url) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    async def download_async(
        self,
        folder,
        resources: pd.DataFrame | None = None,
        overwrite: bool = False,
        max_concurrent: int = 5,
        **criteria,
    ) -> list[Path]:
        """Download resources concurrently and return the file paths.

        A failed download is logged and skipped: the other downloads go on
        and only the paths of the files present on disk are returned.

        Parameters
        ----------
        folder : Path or string
            Destination folder for downloaded files, created if needed.
        resources : DataFrame, optional
            Result of `search` (possibly further filtered). If None, `search`
            is called with `criteria`.
        overwrite : bool
            Re-download files that already exist.
        max_concurrent : int
            Maximum number of simultaneous downloads.
        **criteria
            Arguments of `search` (aom, region, type, format, title, ...).
        """
        if resources is None:
            resources = await asyncio.to_thread(self.search, **criteria)
        elif criteria:
            raise ValueError("Pass either resources or search criteria, not both")

        resources = resources.drop_duplicates("resource_id")
        if resources.empty:
            transitlog.warning("No resource to download")
            return []

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        sem = asyncio.Semaphore(max(1, max_concurrent))

        async def fetch(row) -> Path | None:
            path = folder / self._filename(row)
            if path.exists() and not overwrite:
                transitlog.info("Skipping existing %s", path.name)
                return path
            async with sem:
                transitlog.info("Downloading %s", row["url"])
                try:
                    await asyncio.to_thread(self._fetch_to, row["url"], path)
                except (OSError, http.client.HTTPException, ValueError) as e:
                    transitlog.error(
                        "Failed to download resource %s (%s): %s",
                        row["resource_id"],
                        row["url"],
                        e,
                    )
                    return None
            return path

        rows = [row for _, row in resources.iterrows()]
        results = await asyncio.gather(*(fetch(r) for r in rows))
        paths = [p for p in results if p is not None]
        if len(paths) < len(rows):
            transitlog.warning(
                "%d of %d downloads failed", len(rows) - len(paths), len(rows)
            )
        return paths

    def download(self, *args, **kwargs) -> list[Path]:
        """Blocking wrapper around `download_async` (same arguments).

        Safe to call from a running event loop (e.g. Jupyter); in async code
        prefer awaiting `download_async`.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.download_async(*args, **kwargs))
        with ThreadPoolExecutor(1) as pool:
            return pool.submit(
                asyncio.run, self.download_async(*args, **kwargs)
            ).result()
