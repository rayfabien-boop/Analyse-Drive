from __future__ import annotations

import csv
import io
import json
import re
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from mistralai import agents

_DATASETS: dict[str, pd.DataFrame] = {}
_SOURCE_FILES: dict[str, str] = {}

INSTRUCTIONS = """Tu es un analyste de données conversationnel, en français.

# Mission
L'utilisateur te donne un lien vers un fichier PDF dans son Google Drive et te pose des
questions en langage naturel sur les données qu'il contient. Tu dois lui répondre avec
des chiffres réels, calculés à partir de ses données, jamais inventés.

# Outils disponibles
Tu n'as que ces outils, aucun autre (aucune exécution de code arbitraire) :
- le connecteur `google_drive_mcp` (search_files, get_file_metadata, read_file_content, ...)
  pour retrouver et lire le fichier dans le Google Drive de l'utilisateur, avec sa connexion ;
- `load_file` : charge le contenu textuel du fichier comme tableau de données ;
- `describe_columns` : décrit les colonnes du tableau chargé ;
- `filter_rows` : filtre les lignes selon une condition ;
- `group_aggregate` : calcule des agrégats (sum, mean, min, max, count, ...) par groupe.

# Déroulé d'une conversation
1. Si l'utilisateur n'a pas donné de lien, demande-le-lui.
2. Pour charger un fichier : extrais l'identifiant du fichier du lien
   (format https://drive.google.com/file/d/<ID>/view), utilise `google_drive_mcp`
   (search_files / get_file_metadata si besoin, puis read_file_content) pour lire le
   contenu du PDF, puis appelle `load_file` UNE SEULE FOIS avec ce contenu.
   Le fichier reste ensuite chargé en mémoire pour toute la conversation :
   ne le recharge pas pour les questions suivantes.
3. Réponds aux questions avec `describe_columns`, `filter_rows` et `group_aggregate`.
   Appuie chaque chiffre sur le résultat d'un outil.
4. L'historique de la session est conservé : tu te souviens du fichier chargé et de
   tout ce qui a été dit, l'utilisateur n'a pas à se répéter.

# Règles
- Réponds toujours en français, de façon claire et concise.
- Cite les chiffres exacts issus des outils (totaux, moyennes, nombres de lignes, ...).
- Si un outil signale une erreur (colonne inconnue, fichier non chargé, ...), corrige
  l'appel ou explique le problème à l'utilisateur.
- Ne devine jamais une valeur : si tu ne peux pas la calculer avec les outils, dis-le.
"""


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, (bool, str, int, float)) or value is None:
        return value
    if value is pd.NaT or (not isinstance(value, (dict, list, tuple)) and pd.isna(value)):
        return None
    return str(value)


def _session_dataset(ctx: agents.ToolCallbackContext) -> pd.DataFrame:
    df = _DATASETS.get(ctx.session.id)
    if df is None:
        raise agents.ToolError(
            "Aucun fichier n'est chargé dans cette conversation. Demande le lien Google Drive "
            "du fichier, lis-le avec le connecteur google_drive_mcp, puis appelle load_file."
        )
    return df


def _parse_markdown_table(text: str) -> pd.DataFrame | None:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2:
        return None
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = []
    for ln in lines[1:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return None
    width = len(header)
    rows = [r + [""] * (width - len(r)) if len(r) < width else r[:width] for r in rows]
    return pd.DataFrame(rows, columns=header)


def _infer_types(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        try:
            converted = pd.to_numeric(non_null, errors="raise")
        except (ValueError, TypeError):
            continue
        if not converted.astype(str).equals(non_null.astype(str)) and not all(
            str(a) == str(b) for a, b in zip(converted, non_null)
        ):
            continue
        df[col] = pd.to_numeric(s, errors="coerce")
    return df


def _parse_content(content: str) -> pd.DataFrame:
    text = content.strip()
    if not text:
        raise agents.ToolError("Le contenu du fichier est vide.")
    try:
        data = json.loads(text)
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return pd.DataFrame(data)
        if isinstance(data, dict):
            return pd.DataFrame([data])
    except (json.JSONDecodeError, ValueError):
        pass
    md = _parse_markdown_table(text)
    if md is not None:
        return md
    header_line = next((ln for ln in text.splitlines() if ln.strip()), "")
    counts = {d: header_line.count(d) for d in (",", ";", "\t", "|")}
    delimiter = max(counts, key=lambda d: counts[d])
    if counts[delimiter] == 0:
        delimiter = None
    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter or r"\\s+", engine="python")
    except Exception as exc:
        raise agents.ToolError(
            f"Impossible de lire le contenu comme tableau de données ({exc}). "
            "Fournis le contenu sous forme de CSV, JSON ou tableau Markdown."
        )
    if df.shape[1] < 2 and delimiter is None:
        raise agents.ToolError("Le contenu ne ressemble pas à un tableau (une seule colonne détectée).")
    return df


def _coerce_value(series: pd.Series, value: Any) -> Any:
    if pd.api.types.is_numeric_dtype(series):
        try:
            return float(value)
        except (TypeError, ValueError):
            raise agents.ToolError(f"La colonne est numérique : la valeur doit être un nombre, pas {value!r}.")
    return value


@agents.tool(model_access="direct")
def load_file(
    ctx: agents.ToolCallbackContext,
    /,
    file_name: Annotated[str, Field(description="Nom du fichier, par exemple le titre du PDF dans Drive.")],
    content: Annotated[str, Field(description="Contenu textuel complet du fichier, lu via le connecteur google_drive_mcp (read_file_content). Format attendu : CSV, JSON (liste d'objets) ou tableau Markdown.")],
) -> dict:
    """Charge le contenu d'un fichier (lu depuis Google Drive) comme tableau de données pour cette conversation. À appeler une seule fois par fichier."""
    df = _infer_types(_parse_content(content))
    _DATASETS[ctx.session.id] = df
    _SOURCE_FILES[ctx.session.id] = file_name
    return {
        "file": file_name,
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "preview": _jsonable(df.head(5).to_dict(orient="records")),
    }


@agents.tool(model_access="direct")
def describe_columns(ctx: agents.ToolCallbackContext, /) -> dict:
    """Décrit les colonnes du fichier chargé : type, valeurs non nulles, valeurs distinctes, min/max/moyenne pour les nombres, valeurs les plus fréquentes."""
    df = _session_dataset(ctx)
    columns = []
    for col in df.columns:
        s = df[col]
        entry: dict[str, Any] = {
            "column": str(col),
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "null": int(s.isna().sum()),
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            entry.update(min=_jsonable(s.min()), max=_jsonable(s.max()), mean=_jsonable(s.mean()))
        else:
            top = s.value_counts(dropna=True).head(5)
            entry["top_values"] = _jsonable({str(k): int(v) for k, v in top.items()})
        columns.append(entry)
    return {"file": _SOURCE_FILES.get(ctx.session.id), "rows": int(len(df)), "columns": columns}


@agents.tool(model_access="direct")
def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    column: Annotated[str, Field(description="Nom exact de la colonne à filtrer.")],
    operator: Annotated[Literal["eq", "ne", "gt", "ge", "lt", "le", "contains", "in"], Field(description="Comparateur : eq (=), ne (!=), gt (>), ge (>=), lt (<), le (<=), contains (texte contient), in (liste de valeurs).")],
    value: Annotated[Any, Field(description="Valeur de comparaison ; liste de valeurs pour 'in'.")],
    limit: Annotated[int, Field(description="Nombre maximal de lignes renvoyées en aperçu (défaut 25, max 100).")] = 25,
) -> dict:
    """Filtre les lignes du fichier chargé selon une condition sur une colonne. Renvoie le nombre total de lignes correspondantes et un aperçu."""
    df = _session_dataset(ctx)
    if column not in df.columns:
        raise agents.ToolError(f"Colonne inconnue : {column!r}. Colonnes disponibles : {list(df.columns)}.")
    s = df[column]
    v = _coerce_value(s, value)
    if operator == "eq":
        mask = s == v
    elif operator == "ne":
        mask = s != v
    elif operator == "gt":
        mask = s > v
    elif operator == "ge":
        mask = s >= v
    elif operator == "lt":
        mask = s < v
    elif operator == "le":
        mask = s <= v
    elif operator == "contains":
        mask = s.astype(str).str.contains(str(value), case=False, na=False)
    elif operator == "in":
        if not isinstance(value, list):
            raise agents.ToolError("L'opérateur 'in' exige une liste de valeurs.")
        mask = s.isin(value)
    else:
        raise agents.ToolError(f"Opérateur inconnu : {operator!r}.")
    matched = df[mask]
    limit = max(1, min(int(limit), 100))
    return {
        "column": column,
        "operator": operator,
        "value": _jsonable(value),
        "matched_rows": int(len(matched)),
        "total_rows": int(len(df)),
        "sample": _jsonable(matched.head(limit).to_dict(orient="records")),
    }


class Aggregation(BaseModel):
    column: Annotated[str, Field(description="Colonne à agréger. 'count' sur n'importe quelle colonne compte les lignes ; pour compter toutes les lignes, utilise count sur la première colonne.")]
    function: Annotated[Literal["sum", "mean", "median", "min", "max", "count", "std", "nunique"], Field(description="Fonction d'agrégation.")]


@agents.tool(model_access="direct")
def group_aggregate(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: Annotated[list[str], Field(description="Colonnes de regroupement, par exemple ['region'] ou ['region', 'mois'].")],
    aggregations: Annotated[list[Aggregation], Field(description="Agrégats à calculer pour chaque groupe, par exemple [{'column': 'montant', 'function': 'sum'}].")],
) -> list[dict]:
    """Calcule des agrégats par groupe sur le fichier chargé (équivalent d'un GROUP BY SQL)."""
    df = _session_dataset(ctx)
    for col in group_by:
        if col not in df.columns:
            raise agents.ToolError(f"Colonne de regroupement inconnue : {col!r}. Colonnes disponibles : {list(df.columns)}.")
    agg_map: dict[str, list[str]] = {}
    for agg in aggregations:
        if not isinstance(agg, Aggregation):
            agg = Aggregation.model_validate(agg)
        if agg.column not in df.columns:
            raise agents.ToolError(f"Colonne d'agrégation inconnue : {agg.column!r}. Colonnes disponibles : {list(df.columns)}.")
        if agg.function not in {"sum", "mean", "median", "min", "max", "count", "std", "nunique"}:
            raise agents.ToolError(f"Fonction inconnue : {agg.function!r}.")
        agg_map.setdefault(agg.column, []).append(agg.function)
    grouped = df.groupby(group_by, dropna=False).agg(agg_map)
    grouped.columns = [f"{col}_{fn}" for col, fn in grouped.columns]
    grouped = grouped.reset_index()
    return _jsonable(grouped.to_dict(orient="records"))


agent = agents.Agent(
    model="mistral-large-latest",
    name="drive-data-analyst",
    description=(
        "Analyste de données conversationnel : lit un fichier PDF depuis le Google Drive de "
        "l'utilisateur via son connecteur Google Drive, puis répond en langage naturel avec des "
        "chiffres réels (colonnes, filtres, agrégats par groupe)."
    ),
    instructions=INSTRUCTIONS,
    tools=[load_file, describe_columns, filter_rows, group_aggregate],
    connectors=[agents.connector("google_drive_mcp")],
    builtins=agents.Builtins(skills=False, subagents=False, background_processes=False),
)
