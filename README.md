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

Nettoyer les flux GTFS d'un dossier :

```bash
pixi run clean -- ./data/gtfs
```

Les mêmes commandes sont disponibles directement après installation avec
`urbantransit validate`, `urbantransit parse` et `urbantransit clean`.

## Structure

- `src/urbantransit/` : package Python
- `pyproject.toml` : environnement, tâches Pixi et métadonnées du package
