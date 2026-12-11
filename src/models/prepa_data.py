"""
Prépare la base de données pour la ville choisie.

Colonnes en sortie :
    id            -> station_id
    request_time  -> fetched_at
    available_bikes -> num_bikes_available
"""

import pathlib

import pandas as pd
from pathlib import Path

# --- Paramètres ---
RACINE = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = RACINE / "data"
MONTHS = ["2026-07", "2026-08"]
CITY = "strasbourg"
OUTPUT_CSV = DATA_DIR / "strasbourg2.csv"
OUTPUT_PARQUET = DATA_DIR / "strasbourg2.parquet"

COLUMNS_MAP = {
    "id": "station_id",
    "request_time": "fetched_at",
    "available_bikes": "num_bikes_available",
}

STATION_FILE = DATA_DIR / "bike_station.txt"

STATION_COLUMNS_MAP = {
    "id": "station_id",
    "bike_stands": "capacity",
    "latitude": "lat",
    "longitude": "lon",
}


def detect_separator(filepath: Path) -> str:
    """Devine le séparateur utilisé dans un fichier texte en comptant
    les occurrences des séparateurs usuels sur la première ligne."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline()

    candidates = ["\t", ";", ",", "|"]
    counts = {sep: first_line.count(sep) for sep in candidates}
    best_sep = max(counts, key=counts.get)

    if counts[best_sep] == 0:
        raise ValueError(
            f"Impossible de détecter le séparateur dans {filepath} "
            f"(première ligne : {first_line!r})"
        )
    return best_sep


def read_hourly_file(filepath: Path) -> pd.DataFrame:
    """Lit un fichier .txt (tabulation) et filtre sur la ville."""
    df = pd.read_csv(filepath, sep="\t", dtype={"id": str}, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["city"] = df["city"].astype(str).str.strip().str.lower()

    return df[df["city"] == CITY]


def read_station_info() -> pd.DataFrame:
    """Lit bike_station.txt et retourne les infos statiques (capacité, lat, lon)
    pour les stations de Strasbourg, prêtes à être fusionnées."""
    if not STATION_FILE.exists():
        print(f"⚠️  Fichier introuvable, ignoré : {STATION_FILE}")
        return pd.DataFrame(columns=list(STATION_COLUMNS_MAP.values()))

    sep = detect_separator(STATION_FILE)
    df = pd.read_csv(STATION_FILE, sep=sep, dtype={"id": str}, engine="python", on_bad_lines="warn")
    df.columns = [c.strip() for c in df.columns]
    df["city"] = df["city"].astype(str).str.strip().str.lower()
    df = df[df["city"] == CITY]

    df = df.drop_duplicates(subset="id")

    df = df[list(STATION_COLUMNS_MAP.keys())].rename(columns=STATION_COLUMNS_MAP)
    return df


def main():
    all_frames = []

    for month in MONTHS:
        month_dir = DATA_DIR / month
        if not month_dir.exists():
            print(f"⚠️  Dossier introuvable, ignoré : {month_dir}")
            continue

        txt_files = sorted(month_dir.glob("data_bike_*.txt"))
        print(f"📂 {month_dir} : {len(txt_files)} fichiers trouvés")

        for filepath in txt_files:
            try:
                df = read_hourly_file(filepath)
                if not df.empty:
                    all_frames.append(df)
            except Exception as e:
                print(f"❌ Erreur sur {filepath} : {e}")

    if not all_frames:
        print("Aucune donnée trouvée pour Strasbourg. Vérifie le chemin/format des données.")
        return

    result = pd.concat(all_frames, ignore_index=True)


    result = result[list(COLUMNS_MAP.keys())].rename(columns=COLUMNS_MAP)


    station_info = read_station_info()
    if not station_info.empty:
        before = len(result)
        result = result.merge(station_info, on="station_id", how="left")
        missing = result["capacity"].isna().sum()
        if missing:
            print(f"⚠️  {missing} ligne(s) sans correspondance dans bike_station.txt (sur {before})")


    result = result.sort_values(["station_id", "fetched_at"]).reset_index(drop=True)


    result["station_id"] = result["station_id"].astype(int)
    result["fetched_at"] = pd.to_datetime(result["fetched_at"])
    result["num_bikes_available"] = pd.to_numeric(result["num_bikes_available"], errors="coerce")
    for col in ("capacity", "lat", "lon"):
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    result.to_csv(OUTPUT_CSV, index=False)
    result.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"✅ Fichiers écrits : {OUTPUT_CSV} et {OUTPUT_PARQUET} ({len(result)} lignes)")


if __name__ == "__main__":
    main()