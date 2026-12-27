"""Read-only SQL over the uploaded table using an isolated in-memory DuckDB."""
from __future__ import annotations

import duckdb
import pandas as pd

TABLE = "data"


class UnsafeQuery(ValueError):
    pass


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def check_read_only(sql: str) -> None:
    """Allow exactly one SELECT statement."""
    try:
        statements = duckdb.extract_statements(sql)
    except duckdb.Error as exc:
        raise UnsafeQuery(f"Could not parse the query: {exc}") from exc
    if len(statements) != 1:
        raise UnsafeQuery("Exactly one statement is allowed.")
    # DuckDB rewrites some commands (PRAGMA) into SELECTs, so also check the first word.
    words = sql.lstrip(" \t\r\n(").split(None, 1)
    if statements[0].type != duckdb.StatementType.SELECT or words[0].upper() not in ("SELECT", "WITH"):
        raise UnsafeQuery("Only SELECT queries are allowed.")


class Database:
    """One table, no file or network access, configuration locked."""

    def __init__(self, frame: pd.DataFrame):
        self._connection = duckdb.connect(":memory:")
        self._connection.register("_incoming", frame)
        self._connection.execute(f"CREATE TABLE {TABLE} AS SELECT * FROM _incoming")
        self._connection.unregister("_incoming")
        self._connection.execute("SET enable_external_access = false")
        self._connection.execute("SET lock_configuration = true")

    def query(self, sql: str, parameters: list | None = None) -> pd.DataFrame:
        check_read_only(sql)
        return self._connection.execute(sql, parameters or []).fetch_df()

    def close(self) -> None:
        self._connection.close()
