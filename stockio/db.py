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
    "demand_forecasts": ["target_date"],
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
    # ISO8601: the application writes microseconds, the imported data does not. With a format inferred
    # from the first value, such a column would silently stay text.
    return pd.read_csv(buffer, parse_dates=dates, date_format="ISO8601", true_values=["t"], false_values=["f"])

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

def load_demand_forecasts() -> pd.DataFrame:
    """Load demand forecasts: table if DATABASE_URL is set, CSV otherwise."""
    if use_database():
        return load_table("demand_forecasts")
    path = config.PROCESSED_DIR / "demand_forecasts.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lancer d'abord `uv run python -m stockio.jobs.demand_forecast`."
        )
    return pd.read_csv(path, parse_dates=["target_date"])


def write_alerts(new_alerts: pd.DataFrame) -> dict:
    """
    Idempotent write of alerts for any entity_type.
    - Resolves open alerts of the same entity_type + alert_types that are no longer active.
    - Creates new alerts where no open alert of that (alert_type, entity_id) exists.
    Returns {"created": n, "resolved": n}.
    Supports M3 (entity_type='product') and M4 (entity_type='delivery').
    """
    if new_alerts.empty:
        return {"created": 0, "resolved": 0}

    rows = [
        (r.alert_type, r.entity_type, int(r.entity_id), r.severity, r.message)
        for r in new_alerts.itertuples(index=False)
    ]
    active = {(r[0], r[2]) for r in rows}  # (alert_type, entity_id)

    entity_type = new_alerts["entity_type"].iloc[0]
    alert_types = list(new_alerts["alert_type"].unique())

    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, alert_type, entity_id FROM alerts "
            "WHERE entity_type = %s AND alert_type = ANY(%s) AND resolved_at IS NULL",
            (entity_type, alert_types),
        )
        open_rows = cur.fetchall()

        to_resolve = [row[0] for row in open_rows if (row[1], row[2]) not in active]
        if to_resolve:
            cur.execute("UPDATE alerts SET resolved_at = now() WHERE id = ANY(%s)", (to_resolve,))

        already_open = {(row[1], row[2]) for row in open_rows}
        to_insert = [r for r in rows if (r[0], r[2]) not in already_open]
        if to_insert:
            cur.executemany(
                "INSERT INTO alerts (alert_type, entity_type, entity_id, severity, message) "
                "VALUES (%s, %s, %s, %s, %s)",
                to_insert,
            )

    return {"created": len(to_insert), "resolved": len(to_resolve)}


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
