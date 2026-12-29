import logging
import subprocess
import sys

import urbantransit
from urbantransit import report


def test_import_shows_nothing_and_changes_no_level():
    # in a new process: other tests may have configured the logger
    code = (
        "import logging, urbantransit.gtfs_utils;"
        "log = logging.getLogger('urbantransit');"
        "print([type(h).__name__ for h in log.handlers], log.level);"
        "urbantransit.gtfs_utils.logger.warning('hidden')"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "['NullHandler'] 0"
    assert done.stderr == ""


def test_report_writes_the_messages_of_the_block(tmp_path):
    logger = logging.getLogger("urbantransit.parsers.stop_times")
    package = logging.getLogger(urbantransit.LOGGER)
    handlers, level = list(package.handlers), package.level
    with report(tmp_path / "logs" / "report.log") as path:
        logger.info("2 sequences removed")
    logger.info("after the block")

    text = path.read_text(encoding="utf-8")
    assert "urbantransit.parsers.stop_times 2 sequences removed" in text
    assert "after the block" not in text
    assert (package.handlers, package.level) == (handlers, level)
