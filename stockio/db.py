"""
Data access: PostgreSQL or CSV files.
"""

import io
import os
import re

import pandas as pd

from stockio import config

DB_URL_ENV = "DATABASE_URL"
TIMEZONE = "Africa/Tunis"

# Columns to read as dates when loading CSV files. The database already returns them as datetime64.
DATE_COLUMNS = {
    "users": ["created_at"],
    "orders": ["ordered_at"],
    "clients": ["birth_date"],
    "products": ["created_at"],
    "promotions": ["starts_at", "ends_at"],
    "coupons": ["starts_at", "ends_at"],
    "reviews": ["created_at"],
    "deliveries": ["shipped_at", "promised_at", "delivered_at"],
    "transactions": ["paid_at"],
    "carts": ["updated_at"],
    "cart_items": ["added_at"],
    "calendar_days": ["day"],
}

def use_database() -> bool:
    return bool(os.environ.get(DB_URL_ENV))

def _connect():
    import psycopg  # deferred import: package is optional in CSV-only mode
    return psycopg.connect(os.environ[DB_URL_ENV])

def _pg_load_one(conn, name: str) -> pd.DataFrame:
    """Load one table from an open PostgreSQL connection."""
    dates = DATE_COLUMNS.get(name, [])
    with conn.cursor() as cur:
        cur.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
            (name,),
        )
        columns = cur.fetchall()
        if not columns:
            raise ValueError(f"Table introuvable dans la base : {name}")
        # TIMESTAMPTZ -> timestamp with time zone
        select = ", ".join(
            f"\"{c}\" AT TIME ZONE '{TIMEZONE}' AS \"{c}\"" if t == "timestamp with time zone" else f'"{c}"'
            for c, t in columns
        )
        buffer = io.BytesIO()
        with cur.copy(f"COPY (SELECT {select} FROM {name}) TO STDOUT WITH (FORMAT csv, HEADER)") as copy:
            for chunk in copy:
                buffer.write(bytes(chunk))
    buffer.seek(0)
    # PostgreSQL writes booleans as 't' / 'f' in this format.
    return pd.read_csv(buffer, parse_dates=dates, true_values=["t"], false_values=["f"])

def load_table(name: str) -> pd.DataFrame:
    if not re.fullmatch(r"[a-z_]+", name):
        raise ValueError(f"Nom de table invalide : {name!r}")
    if not use_database():
        dates = DATE_COLUMNS.get(name, [])
        path = config.RAW_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} introuvable. Générer les données avec "
                "`uv run python db/generate_data.py` ou définir DATABASE_URL."
            )
        return pd.read_csv(path, parse_dates=dates)
    with _connect() as conn:
        return _pg_load_one(conn, name)

def load_tables(*names: str) -> dict[str, pd.DataFrame]:
    """Load multiple tables. In PostgreSQL mode, reuses a single connection."""
    if not use_database():
        return {name: load_table(name) for name in names}
    with _connect() as conn:
        return {name: _pg_load_one(conn, name) for name in names}

def load_cart(client_id: int) -> list[int]:
    """Product IDs in a client's current cart."""
    if not use_database():
        carts, items = load_table("carts"), load_table("cart_items")
        ids = carts.loc[carts["client_id"] == client_id, "id"]
        return items.loc[items["cart_id"].isin(ids), "product_id"].tolist()

    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT i.product_id FROM cart_items i JOIN carts c ON c.id = i.cart_id WHERE c.client_id = %s ORDER BY i.added_at",
            (client_id,),
        )
        return [row[0] for row in cur.fetchall()]

def write_demand_forecasts(forecasts: pd.DataFrame) -> int:
    """
    Write the forecasts into `demand_forecasts`, in one transaction. Idempotent: the forecasts of the days
    being rewritten are replaced, so running the job twice creates no duplicates. Past days are kept (history).
    """
    if not use_database():
        raise RuntimeError(f"{DB_URL_ENV} n'est pas défini : rien à écrire.")
    rows = [(int(r.product_id), r.target_date.date(), float(r.predicted_qty), r.model_version) for r in forecasts.itertuples()]
    with _connect() as conn, conn.cursor() as cur:  # the `with` commits, or rolls back on error
        cur.execute(
            "DELETE FROM demand_forecasts WHERE target_date >= %s AND target_date <= %s",
            (forecasts["target_date"].min().date(), forecasts["target_date"].max().date()),
        )
        cur.executemany(
            "INSERT INTO demand_forecasts (product_id, target_date, predicted_qty, model_version) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (product_id, target_date) DO UPDATE SET predicted_qty = EXCLUDED.predicted_qty, "
            "model_version = EXCLUDED.model_version, generated_at = now()",
            rows,
        )
    return len(rows)
