"""
db_search_tool.py
------------------
Lets the agent query a structured SQL database as a third retrieval
source, alongside vector search (unstructured docs) and web search
(live internet). This is the "structured data" leg of the RAG system —
useful when part of the answer lives in rows/columns rather than prose
(e.g. "how many orders did customer X place last month").

Design:
- The agent gets two tools: `list_db_schema` and `query_database`.
- The agent first calls `list_db_schema` to see what tables/columns
  exist (it can't guess column names reliably otherwise), then writes
  its own SQL and calls `query_database`.
- Only SELECT statements are allowed — a simple guard blocks anything
  that could mutate data (INSERT/UPDATE/DELETE/DROP/ALTER/etc).

This uses SQLite for zero-setup local dev. Swap the connection string
in `get_engine()` for Postgres/MySQL/etc. via SQLAlchemy without
changing anything else.
"""

import os
import re
from sqlalchemy import create_engine, text, inspect

DB_PATH = os.environ.get("RAG_DB_PATH", "./data/example.db")

_engine = None

# Very deliberately conservative: only allow read-only queries.
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|ATTACH|PRAGMA)\b",
    re.IGNORECASE,
)


def get_engine():
    global _engine
    if _engine is None:
        # For Postgres, this would instead be something like:
        #   create_engine("postgresql+psycopg2://user:pass@host:5432/dbname")
        _engine = create_engine(f"sqlite:///{DB_PATH}")
    return _engine


def list_db_schema() -> str:
    """Return a human-readable description of every table and its columns."""
    engine = get_engine()
    inspector = inspect(engine)
    tables = inspector.get_table_names()

    if not tables:
        return "No tables found in the database."

    lines = []
    for table in tables:
        columns = inspector.get_columns(table)
        col_desc = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
        lines.append(f"Table `{table}`: {col_desc}")

    return "\n".join(lines)


def query_database(sql: str, max_rows: int = 50) -> str:
    """
    Execute a read-only SQL query and return results as formatted text.
    Blocks any non-SELECT / mutating statement.
    """
    if _FORBIDDEN_KEYWORDS.search(sql):
        return (
            "Query rejected: only read-only SELECT statements are allowed. "
            "Detected a forbidden keyword (INSERT/UPDATE/DELETE/DROP/etc)."
        )

    if not sql.strip().lower().startswith("select"):
        return "Query rejected: only SELECT statements are allowed."

    engine = get_engine()
    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            rows = result.fetchmany(max_rows)
            columns = list(result.keys())
    except Exception as e:
        return f"Query failed: {e}"

    if not rows:
        return "Query executed successfully but returned no rows."

    # format as a simple text table
    header = " | ".join(columns)
    separator = "-" * len(header)
    body = "\n".join(" | ".join(str(v) for v in row) for row in rows)
    return f"{header}\n{separator}\n{body}"


def create_example_db():
    """
    Creates a small example SQLite DB so you have something to query
    out of the box. Run this once: `python db_search_tool.py`
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY,
                name TEXT,
                country TEXT,
                signup_date TEXT
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER,
                product TEXT,
                amount REAL,
                order_date TEXT
            )
        """))
        conn.execute(text("DELETE FROM customers"))
        conn.execute(text("DELETE FROM orders"))
        conn.execute(text("""
            INSERT INTO customers (id, name, country, signup_date) VALUES
            (1, 'Acme Corp', 'USA', '2023-01-15'),
            (2, 'Globex Inc', 'France', '2023-03-22'),
            (3, 'Initech', 'Germany', '2024-06-10')
        """))
        conn.execute(text("""
            INSERT INTO orders (id, customer_id, product, amount, order_date) VALUES
            (1, 1, 'Widget A', 250.00, '2024-01-10'),
            (2, 1, 'Widget B', 125.50, '2024-02-14'),
            (3, 2, 'Widget A', 300.00, '2024-02-20'),
            (4, 3, 'Widget C', 90.00, '2024-03-05')
        """))
        conn.commit()
    print(f"[db_search_tool] example database created at {DB_PATH}")


if __name__ == "__main__":
    create_example_db()
    print("\n--- Schema ---")
    print(list_db_schema())
    print("\n--- Sample query ---")
    print(query_database("SELECT name, country FROM customers WHERE country = 'France'"))
