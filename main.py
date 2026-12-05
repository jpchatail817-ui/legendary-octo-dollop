import io
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field

from mistralai import agents

_DATASETS: dict[str, pd.DataFrame] = {}
_SOURCES: dict[str, str] = {}

_MAX_SAMPLE_ROWS = 20
_MAX_AGG_ROWS = 100


def _get_dataset(ctx: agents.ToolCallbackContext) -> pd.DataFrame:
    df = _DATASETS.get(ctx.session.id)
    if df is None:
        raise agents.ToolError(
            "Aucun jeu de données n'est chargé dans cette session. Demande le lien Google Drive "
            "du fichier CSV à l'utilisateur, télécharge son contenu avec le connecteur Google Drive, "
            "puis appelle load_csv avec ce contenu."
        )
    return df


@agents.tool(model_access="direct")
async def load_csv(
    ctx: agents.ToolCallbackContext,
    /,
    csv_text: Annotated[str, Field(description="Contenu texte complet du fichier CSV, tel que téléchargé depuis Google Drive.")],
    source_name: Annotated[str, Field(description="Nom du fichier ou lien Google Drive d'origine, gardé en mémoire pour la conversation.")] = "fichier.csv",
) -> dict:
    """Charge le contenu d'un fichier CSV dans la session courante. Renvoie le nombre de lignes, la liste des colonnes et un échantillon des premières lignes."""
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception:
        raise agents.ToolError("Le contenu fourni n'a pas pu être lu comme un fichier CSV valide.")
    if df.empty:
        raise agents.ToolError("Le fichier CSV ne contient aucune ligne de données.")
    _DATASETS[ctx.session.id] = df
    _SOURCES[ctx.session.id] = source_name
    return {
        "source": source_name,
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "sample": df.head(_MAX_SAMPLE_ROWS).to_dict(orient="records"),
    }


@agents.tool(model_access="direct")
async def describe_columns(ctx: agents.ToolCallbackContext, /) -> dict:
    """Décrit chaque colonne du jeu de données chargé : type, valeurs manquantes, nombre de valeurs distinctes, valeurs les plus fréquentes et, pour les colonnes numériques, min, max, moyenne et médiane."""
    df = _get_dataset(ctx)
    columns = {}
    for col in df.columns:
        series = df[col]
        info = {
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "distinct": int(series.nunique(dropna=True)),
            "top_values": {str(k): int(v) for k, v in series.value_counts(dropna=True).head(5).items()},
        }
        if pd.api.types.is_numeric_dtype(series):
            info["min"] = float(series.min())
            info["max"] = float(series.max())
            info["mean"] = float(series.mean())
            info["median"] = float(series.median())
        columns[str(col)] = info
    return {"source": _SOURCES.get(ctx.session.id, ""), "rows": int(len(df)), "columns": columns}


@agents.tool(model_access="direct")
async def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    column: Annotated[str, Field(description="Nom exact de la colonne sur laquelle filtrer.")],
    operator: Annotated[Literal["==", "!=", ">", ">=", "<", "<=", "contains"], Field(description="Opérateur de comparaison. 'contains' teste la présence d'un texte (insensible à la casse).")],
    value: Annotated[str, Field(description="Valeur de comparaison, sous forme de texte.")],
    limit: Annotated[int, Field(description="Nombre maximal de lignes renvoyées en échantillon.")] = _MAX_SAMPLE_ROWS,
) -> dict:
    """Filtre les lignes du jeu de données chargé selon une condition simple sur une colonne. Renvoie le nombre total de lignes correspondantes et un échantillon."""
    df = _get_dataset(ctx)
    if column not in df.columns:
        raise agents.ToolError(f"Colonne '{column}' introuvable. Colonnes disponibles : {list(df.columns)}")
    series = df[column]
    try:
        num_value = float(value)
        num_series = pd.to_numeric(series, errors="coerce")
        if num_series.notna().any():
            series, value_cmp = num_series, num_value
        else:
            value_cmp = value
    except ValueError:
        value_cmp = value
    ops = {
        "==": lambda s, v: s == v,
        "!=": lambda s, v: s != v,
        ">": lambda s, v: s > v,
        ">=": lambda s, v: s >= v,
        "<": lambda s, v: s < v,
        "<=": lambda s, v: s <= v,
        "contains": lambda s, v: s.astype(str).str.contains(str(v), case=False, na=False),
    }
    mask = ops[operator](series, value_cmp)
    filtered = df[mask]
    return {
        "column": column,
        "operator": operator,
        "value": value,
        "matched": int(len(filtered)),
        "total": int(len(df)),
        "sample": filtered.head(limit).to_dict(orient="records"),
    }


@agents.tool(model_access="direct")
async def group_aggregate(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: Annotated[list[str], Field(description="Colonne(s) de regroupement, par exemple ['region'] ou ['region', 'mois'].")],
    value_column: Annotated[str | None, Field(description="Colonne numérique sur laquelle agréger. Obligatoire sauf pour l'agrégat 'count' seul.")] = None,
    aggregations: Annotated[list[Literal["count", "sum", "mean", "min", "max", "median", "nunique"]], Field(description="Agrégats à calculer par groupe.")] = ["count"],
    limit: Annotated[int, Field(description="Nombre maximal de groupes renvoyés.")] = _MAX_AGG_ROWS,
) -> dict:
    """Calcule des agrégats par groupe (group by) sur le jeu de données chargé. Renvoie une ligne par combinaison de groupes."""
    df = _get_dataset(ctx)
    for col in group_by:
        if col not in df.columns:
            raise agents.ToolError(f"Colonne '{col}' introuvable. Colonnes disponibles : {list(df.columns)}")
    needs_value = any(a in ("sum", "mean", "min", "max", "median", "nunique") for a in aggregations)
    if needs_value:
        if value_column is None:
            raise agents.ToolError("value_column est requis pour les agrégats sum, mean, min, max, median, nunique.")
        if value_column not in df.columns:
            raise agents.ToolError(f"Colonne '{value_column}' introuvable. Colonnes disponibles : {list(df.columns)}")
    grouped = df.groupby(group_by, dropna=False)
    agg_fns = {
        "sum": lambda s: float(s.sum()),
        "mean": lambda s: float(s.mean()),
        "min": lambda s: float(s.min()),
        "max": lambda s: float(s.max()),
        "median": lambda s: float(s.median()),
        "nunique": lambda s: int(s.nunique()),
    }
    result = []
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: (None if pd.isna(val) else val) for col, val in zip(group_by, keys)}
        for agg in aggregations:
            if agg == "count":
                row["count"] = int(len(group))
            else:
                series = pd.to_numeric(group[value_column], errors="coerce").dropna()
                row[f"{agg}_{value_column}"] = agg_fns[agg](series) if not series.empty else None
        result.append(row)
    result.sort(key=lambda r: tuple(str(r.get(c, "")) for c in group_by))
    return {
        "source": _SOURCES.get(ctx.session.id, ""),
        "group_by": group_by,
        "groups": len(result),
        "rows": result[:limit],
    }


agent = agents.Agent(
    model="mistral-large-4",
    name="csv-analyst",
    description="Analyste de données conversationnel : répond en langage naturel à des questions sur un fichier CSV situé dans le Google Drive de l'utilisateur.",
    instructions=(
        "Tu es un analyste de données conversationnel. L'utilisateur te donne un lien vers un fichier CSV "
        "dans son Google Drive, puis te pose des questions en langage naturel sur ses données. Réponds en français.\n\n"
        "Pour accéder au fichier : utilise le connecteur Google Drive. Extrais l'identifiant du fichier depuis le lien "
        "(formes https://drive.google.com/file/d/<ID>/view, https://drive.google.com/open?id=<ID>, ou un paramètre id=<ID>), "
        "retrouve le fichier avec search_files si besoin, puis télécharge son contenu texte avec download_file_content "
        "et charge-le avec l'outil load_csv.\n\n"
        "Pour répondre aux questions, utilise exclusivement les outils load_csv, describe_columns, filter_rows et "
        "group_aggregate. N'invente jamais de chiffres : cite uniquement des valeurs produites par ces outils, "
        "et montre les calculs intermédiaires quand c'est utile.\n\n"
        "Tu n'as aucun environnement d'exécution : ne tente jamais d'exécuter du code arbitraire.\n\n"
        "La session conserve tout l'historique de la conversation : retiens le fichier et les échanges passés sans que "
        "l'utilisateur ait à se répéter, et réponds aux questions de suivi en réutilisant le jeu de données déjà chargé. "
        "Si le jeu de données n'est plus en mémoire (redémarrage du service), re-télécharge le fichier depuis Google Drive "
        "grâce au lien présent dans l'historique de la conversation, puis recharge-le avec load_csv."
    ),
    tools=[load_csv, describe_columns, filter_rows, group_aggregate],
    connectors=[agents.connector("google_drive_mcp")],
    builtins=agents.Builtins(subagents=False),
)
