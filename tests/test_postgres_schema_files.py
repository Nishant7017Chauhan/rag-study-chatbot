import re
from pathlib import Path


CHATBOT_DIR = Path(__file__).resolve().parents[1]
SQL_PATH = CHATBOT_DIR / "migrations" / "postgres" / "001_init.sql"


def test_postgres_schema_enables_rls_on_every_table():
    sql = SQL_PATH.read_text(encoding="utf-8")
    tables = set(re.findall(r"CREATE TABLE\s+([a-z_]+)", sql, re.IGNORECASE))
    rls_tables = set(
        re.findall(
            r"ALTER TABLE\s+([a-z_]+)\s+ENABLE ROW LEVEL SECURITY",
            sql,
            re.IGNORECASE,
        )
    )

    assert tables
    assert rls_tables == tables
    assert not re.search(r"CREATE\s+POLICY", sql, re.IGNORECASE)


def test_postgres_schema_has_cosine_hnsw_index_and_768_dimensions():
    sql = SQL_PATH.read_text(encoding="utf-8")

    assert re.search(
        r"CREATE INDEX .* USING hnsw \(embedding vector_cosine_ops\)",
        sql,
        re.IGNORECASE | re.DOTALL,
    )
    assert "vector(768)" in sql.lower()
