"""SQLite 数据库连接、建表、幂等写入与 SQL 脚本执行封装。"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path, schema_path: Path) -> None:
    sql_text = schema_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(sql_text)


def upsert_dataframe(conn: sqlite3.Connection, table_name: str, df: pd.DataFrame) -> int:
    """使用 SQLite INSERT OR REPLACE 幂等批量写入 DataFrame。"""
    if df.empty:
        return 0
    cols = list(df.columns)
    placeholders = ", ".join(["?"] * len(cols))
    col_sql = ", ".join(cols)
    sql = f"INSERT OR REPLACE INTO {table_name} ({col_sql}) VALUES ({placeholders})"

    records = []
    for row in df.itertuples(index=False, name=None):
        clean_row = tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row)
        records.append(clean_row)

    conn.executemany(sql, records)
    return len(records)


def run_sql_file(db_path: Path, sql_path: Path, params: tuple | dict | None = None) -> pd.DataFrame:
    query = sql_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)
