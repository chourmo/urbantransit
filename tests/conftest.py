"""Shared fixtures: a small hand-made GTFS feed.

Line A runs west to east through S1-S4. Line B runs south to north through
B1-B4 and crosses line A at S3 (B2 is about 10 m from S3), so transfers are
possible from A to B.

- TA2 leaves 2 minutes after TA1 but overtakes it: both trips cannot share
  a line_gid. TA3 runs later and can share TA1's line_gid.
- TA1 has no time at S2: it must be interpolated.
- Routes have no agency_id (single agency feed), route A has
  route_sort_order 1001, route B an extended route type (700).
- Only S1 has a level.
- The calendar covers ISO week 10 of 2026 (Monday 2 to Sunday 8 March).
"""

import shutil
from pathlib import Path

import pytest

YEAR, WEEK = 2026, 10

FILES = {
    "agency.txt": """agency_id,agency_name,agency_url,agency_timezone
AG,Test Agency,https://example.org,Europe/Paris
""",
    "stops.txt": """stop_id,stop_name,stop_lat,stop_lon,wheelchair_boarding,level_id
S1,One,43.3000,5.3700,1,L0
S2,Two,43.3000,5.3750,2,
S3,Three,43.3000,5.3800,0,
S4,Four,43.3000,5.3850,,
B1,B South,43.2950,5.3800,,
B2,B Middle,43.3001,5.3801,,
B3,B North,43.3050,5.3800,,
B4,B End,43.3100,5.3800,,
""",
    "levels.txt": """level_id,level_index,level_name
L0,0,Street
""",
    "routes.txt": """route_id,agency_id,route_short_name,route_long_name,route_type,route_sort_order
RA,,A,Line A,3,1001
RB,,B,Line B,700,2
""",
    "trips.txt": """route_id,service_id,trip_id,wheelchair_accessible,direction_id
RA,WK,TA1,1,0
RA,WK,TA2,2,0
RA,WK,TA3,,0
RB,WK,TB1,1,0
RB,WK,TB2,1,0
""",
    "stop_times.txt": """trip_id,arrival_time,departure_time,stop_id,stop_sequence
TA1,08:00:00,08:00:00,S1,1
TA1,,,S2,2
TA1,08:10:00,08:10:00,S3,3
TA1,08:15:00,08:15:00,S4,4
TA2,08:02:00,08:02:00,S1,1
TA2,08:04:00,08:04:00,S2,2
TA2,08:06:00,08:06:00,S3,3
TA2,08:08:00,08:08:00,S4,4
TA3,08:30:00,08:30:00,S1,1
TA3,08:35:00,08:35:00,S2,2
TA3,08:40:00,08:40:00,S3,3
TA3,08:45:00,08:45:00,S4,4
TB1,08:10:00,08:10:00,B1,1
TB1,08:12:00,08:12:00,B2,2
TB1,08:14:00,08:14:00,B3,3
TB1,08:16:00,08:16:00,B4,4
TB2,08:40:00,08:40:00,B1,1
TB2,08:42:00,08:42:00,B2,2
TB2,08:44:00,08:44:00,B3,3
TB2,08:46:00,08:46:00,B4,4
""",
    "calendar.txt": """service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
WK,1,1,1,1,1,1,1,20260302,20260308
""",
}


def write_feed(path: Path, **overrides: str) -> Path:
    """Write the test feed in directory path, with optional file overrides
    (filename: content, or None to leave a file out)."""
    path.mkdir(parents=True, exist_ok=True)
    for name, content in {**FILES, **overrides}.items():
        if content is not None:
            (path / name).write_text(content)
    return path


@pytest.fixture
def feed_dir(tmp_path) -> Path:
    return write_feed(tmp_path / "feed")


@pytest.fixture
def feed_zip(tmp_path) -> Path:
    folder = write_feed(tmp_path / "feed_src")
    archive = shutil.make_archive(str(tmp_path / "feed"), "zip", folder)
    return Path(archive)
