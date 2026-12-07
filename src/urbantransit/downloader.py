"""Download resources from transport.data.gouv.fr.

The downloader now lives in urbandata-fr. This module re-exports it, so
that `urbantransit.TransportDataGouv` and `urbantransit.downloader` keep
working.
"""

from urbandata_fr.transport import API_URL, GEO_API_URL, TransportDataGouv

__all__ = ["API_URL", "GEO_API_URL", "TransportDataGouv"]
