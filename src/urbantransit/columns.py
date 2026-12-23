"""Documentation of the columns of the Parquet files, written in their field
metadata (see provenancehelpers).

Descriptions are in French. Columns kept from a GTFS file are marked (GTFS);
``source_column`` gives the GTFS name of a renamed column. The columns absent
from a file are ignored.
"""

_GID = "Identifiant entier {quoi}"

AGENCIES = {
    "agency_gid": {
        "description": _GID.format(
            quoi="de l'opérateur, calculé depuis son nom et son fuseau horaire"
        )
    },
    "agency_id": {
        "description": "Identifiant de l'opérateur dans le GTFS, son nom s'il "
        "manque (GTFS)"
    },
    "agency_name": {"description": "Nom de l'opérateur (GTFS)"},
    "agency_url": {"description": "Site web de l'opérateur (GTFS)"},
    "agency_timezone": {"description": "Fuseau horaire de l'opérateur (GTFS)"},
    "agency_lang": {"description": "Langue principale de l'opérateur (GTFS)"},
    "agency_phone": {"description": "Téléphone de l'opérateur (GTFS)"},
    "agency_fare_url": {"description": "Page des tarifs de l'opérateur (GTFS)"},
    "agency_email": {"description": "Courriel du service client (GTFS)"},
    "bbox": {
        "description": "Emprise des lignes de l'opérateur {xmin, xmax, ymin, ymax}, "
        "en degrés (WGS 84)"
    },
    "routes": {
        "description": "Lignes commerciales de l'opérateur (routes.txt du GTFS), "
        "une structure par ligne avec son identifiant entier route_gid, calculé "
        "depuis agency_id et route_id"
    },
    "feed_publisher_name": {"description": "Éditeur du jeu GTFS (feed_info.txt)"},
    "feed_publisher_url": {
        "description": "Site de l'éditeur du jeu GTFS (feed_info.txt)"
    },
    "feed_lang": {"description": "Langue du jeu GTFS (feed_info.txt)"},
    "default_lang": {"description": "Langue par défaut du jeu GTFS (feed_info.txt)"},
    "feed_start_date": {"description": "Début de validité du jeu GTFS (feed_info.txt)"},
    "feed_end_date": {"description": "Fin de validité du jeu GTFS (feed_info.txt)"},
    "feed_version": {"description": "Version du jeu GTFS (feed_info.txt)"},
    "feed_contact_email": {
        "description": "Courriel de contact du jeu GTFS (feed_info.txt)"
    },
    "feed_contact_url": {"description": "Page de contact du jeu GTFS (feed_info.txt)"},
    "year": {"description": "Année de la semaine convertie"},
    "week": {"description": "Numéro de la semaine convertie (ISO)"},
}
"""Columns of the agencies (agencies.parquet, Agencies)."""

STOPS = {
    "stop_gid": {
        "description": _GID.format(
            quoi="de l'arrêt, tiré au hasard à chaque "
            "conversion (voir urbantransit.matching pour relier deux conversions)"
        )
    },
    "agency_gid": {"description": "Identifiant entier de l'opérateur de l'arrêt"},
    "stop_id": {"description": "Identifiant de l'arrêt dans le GTFS (GTFS)"},
    "stop_code": {"description": "Code de l'arrêt affiché aux voyageurs (GTFS)"},
    "stop_name": {"description": "Nom de l'arrêt (GTFS)"},
    "stop_desc": {"description": "Description de l'arrêt (GTFS)"},
    "zone_id": {"description": "Zone tarifaire de l'arrêt (GTFS)"},
    "stop_url": {"description": "Page de l'arrêt (GTFS)"},
    "parent_station": {"description": "Station de l'arrêt (GTFS)"},
    "stop_timezone": {"description": "Fuseau horaire de l'arrêt (GTFS)"},
    "wheelchair_boarding": {
        "description": "Arrêt accessible en fauteuil roulant, NA si inconnu"
    },
    "platform_code": {"description": "Quai de l'arrêt (GTFS)"},
    "level_index": {"description": "Niveau de l'arrêt (levels.txt du GTFS)"},
    "level_name": {"description": "Nom du niveau de l'arrêt (levels.txt du GTFS)"},
    "geometry": {"description": "Position de l'arrêt (WGS 84)"},
    "year": {"description": "Année de la semaine convertie"},
    "week": {"description": "Numéro de la semaine convertie (ISO)"},
}
"""Columns of the stops (stops.parquet, Stops)."""

LINES = {
    "line_gid": {
        "description": _GID.format(
            quoi="de la ligne : courses d'une même ligne "
            "commerciale avec la même suite d'arrêts, qui ne se dépassent pas"
        )
    },
    "stop_sequence": {
        "description": "Rang de l'arrêt de départ de l'arc dans la ligne, de 0 à "
        "n-2 pour n arrêts (le dernier arrêt, numéroté 65355, n'a pas d'arc)"
    },
    "from_stop": {"description": "Identifiant entier de l'arrêt de départ de l'arc"},
    "to_stop": {"description": "Identifiant entier de l'arrêt d'arrivée de l'arc"},
    "stop_name": {"description": "Nom de l'arrêt de départ de l'arc"},
    "departure": {
        "description": "Heures de départ de l'arrêt de départ, une par course, "
        "en secondes depuis le lundi 0 h de la semaine convertie",
        "unit": "s",
    },
    "travel": {
        "description": "Temps de parcours de l'arc, un par course, dans l'ordre "
        "de departure",
        "unit": "s",
    },
    "route_gid": {"description": "Identifiant entier de la ligne commerciale"},
    "name": {
        "description": "Nom de la ligne commerciale : route_short_name, sinon "
        "route_long_name (GTFS)"
    },
    "route_type": {"description": "Mode de la ligne commerciale (GTFS étendu)"},
    "agency_gid": {"description": "Identifiant entier de l'opérateur"},
    "agency_name": {"description": "Nom de l'opérateur"},
    "headsign": {
        "description": "Destination affichée : trip_headsign, sinon stop_headsign "
        "(GTFS)"
    },
    "direction_id": {"description": "Sens de la course (GTFS)"},
    "pickup_type": {"description": "Montée à l'arrêt de départ (GTFS)"},
    "drop_off_type": {"description": "Descente à l'arrêt d'arrivée (GTFS)"},
    "continuous_pickup": {"description": "Montée continue le long de l'arc (GTFS)"},
    "continuous_drop_off": {"description": "Descente continue le long de l'arc (GTFS)"},
    "on_demand": {
        "description": "Montée ou descente continue le long de l'arc (déduit de "
        "continuous_pickup et continuous_drop_off)"
    },
    "timepoint": {"description": "Horaires exacts, faux si approximatifs (GTFS)"},
    "wheelchair_accessible": {
        "description": "Course accessible en fauteuil roulant, NA si inconnu"
    },
    "bikes_allowed": {"description": "Vélos admis, NA si inconnu"},
    "cars_allowed": {"description": "Voitures admises, NA si inconnu"},
    "reverse_line_gid": {
        "description": "line_gid de la ligne en sens inverse, NA sans paire (voir "
        "Transit.add_reverse_lines)"
    },
    "geometry": {
        "description": "Tracé de l'arc entre ses deux arrêts, d'après shapes.txt "
        "ou en ligne droite (WGS 84)"
    },
    "year": {"description": "Année de la semaine convertie"},
    "week": {"description": "Numéro de la semaine convertie (ISO)"},
}
"""Columns of the lines (lines.parquet, Lines)."""

TRANSFERS = {
    "line_gid": {"description": "Ligne de l'arc d'arrivée de la correspondance"},
    "stop_sequence": {
        "description": "Rang de l'arrêt d'arrivée de la correspondance dans sa "
        "ligne (65355 pour le dernier arrêt)"
    },
    "to_line_gid": {"description": "Lignes vers lesquelles changer, une par cible"},
    "to_stop_sequence": {
        "description": "Rang de l'arc de départ dans chaque ligne cible"
    },
    "to_walk": {
        "description": "Temps de marche vers chaque cible ; la correspondance "
        "dure au moins min_transfer (voir la provenance)",
        "unit": "s",
    },
}
"""Columns of the transfers (transfers.parquet, Transfers)."""
