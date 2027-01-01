# urbantransit
GTFS parsing to parquet format and tools to use it

Projet Python gere par Pixi.

## Prerequis

- [Pixi](https://pixi.sh/latest/)

## Installation

```bash
pixi install
```

## Execution

Afficher l'aide :

```bash
pixi run run
```

Valider un flux GTFS ou un dossier de flux :

```bash
pixi run validate -- ./data/gtfs
```

Convertir les flux GTFS d'un dossier en Parquet :

```bash
pixi run parse -- ./data/gtfs ./data/parquet --crs EPSG:2154 --year 2026 --week 10
```

La semaine convertie (année et semaine ISO) doit être entièrement comprise dans
la période de validité de chaque flux, lue dans `calendar.txt`,
`calendar_dates.txt` et `feed_info.txt`. Les jours sans service dans cette
période sont acceptés : un réseau sans service le dimanche peut être converti.
Une semaine coupée par le début ou la fin de la période est refusée, car ses
horaires seraient incomplets. L'option `--allow-partial-week` la convertit
quand même, avec un avertissement :

```bash
pixi run parse -- ./data/gtfs ./data/parquet --crs EPSG:2154 --year 2026 --week 10 --allow-partial-week
```

Les identifiants des arrêts et des lignes sont tirés au hasard à chaque
conversion. L'option `--seed` les rend reproductibles : les mêmes fichiers
convertis avec la même graine donnent les mêmes identifiants.

```bash
pixi run parse -- ./data/gtfs ./data/parquet --crs EPSG:2154 --year 2026 --week 10 --seed 42
```

Les géométries des arrêts et des lignes sont enregistrées dans le CRS donné à
la conversion (`--crs`, projeté et en mètres), qui sert aussi à découper les
tracés entre les arrêts ; `--precision 0.01` arrondit les coordonnées au
centimètre. Les emprises (`bbox`) des opérateurs et des lignes commerciales
restent en degrés (EPSG:4326). Les distances (correspondances, recherches
d'itinéraires, clusters, longueurs) sont calculées dans le CRS des données, ou
dans un autre CRS projeté donné au chargement :

```python
from urbantransit import Transit

transit = Transit.from_dataset("./data/parquet", year=2026, week=10, crs="EPSG:2154")
```

Les géométries gardent leur CRS et les distances sont calculées dans
`transit.crs`. Sans `crs`, c'est le CRS des correspondances enregistrées, sinon
celui des données s'il est projeté. Pour des jeux enregistrés en degrés, un CRS
UTM est estimé à partir des arrêts, avec un avertissement.
Un avertissement signale aussi, à la conversion et au chargement, les arrêts
situés hors de la zone de validité du CRS.

Nettoyer les flux GTFS d'un dossier :

```bash
pixi run clean -- ./data/gtfs
```

Les mêmes commandes sont disponibles directement après installation avec
`urbantransit validate`, `urbantransit parse` et `urbantransit clean`.

## Journal

La librairie n'affiche rien par défaut (la ligne de commande affiche sa
progression). Pour écrire dans un fichier texte ce qui est lu, retiré ou
complété pendant un bloc :

```python
from urbantransit import parse_gtfs_folder, report

with report("journal.log"):
    feed = parse_gtfs_folder(folder, crs=2154, year=2026, week=10)
```

Les messages utilisent le module `logging` : le logger `urbantransit` et un
logger par module. `logging.basicConfig(level=logging.INFO)` les affiche à
l'écran.

## Provenance et documentation des colonnes

Les fichiers Parquet écrits par `GTFStoParquet` (`to_parquet`, `to_dataset`) et
par `Transit.to_parquet` portent le bloc de provenance de
[provenancehelpers](https://github.com/chourmo/provenancehelpers), dans la clé
`provenance` des métadonnées Parquet :

- `sources` : le nom du flux GTFS (jamais son dossier), plusieurs après `merge` ;
- `parameters` : année, semaine, CRS et options de la conversion ;
- `steps` : les transformations de `Transit` (`filter_time`, `filter_box`,
  `add_transfers`, `add_reverse_lines`), dans l'ordre.

Chaque colonne est documentée en français dans les métadonnées de son champ
(`urbantransit.columns`) : description, unité (`departure`, `travel`,
`to_walk` en secondes), colonne GTFS d'origine.

```python
import provenancehelpers as ph

ph.read_provenance("lines.parquet")["sources"]  # [{"file": "AMP 06_2026.zip"}]
ph.read_columns("lines.parquet")["travel"]
```

La clé `urbantransit` (année et semaine) reste écrite et lue comme avant. Les
tables `Stops` et `Lines` de `to_dataset` ont maintenant les métadonnées
GeoParquet (CRS, emprise).

## Structure

- `src/urbantransit/` : package Python
- `pyproject.toml` : environnement, tâches Pixi et métadonnées du package
