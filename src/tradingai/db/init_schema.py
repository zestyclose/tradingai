"""Run with: python -m tradingai.db.init_schema"""
import pathlib

from tradingai.db.session import get_engine
from tradingai.utils.logging import get_logger

log = get_logger(__name__)

SCHEMA_PATH = pathlib.Path(__file__).parent / "schema.sql"


def init_schema() -> None:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(__import__("sqlalchemy").text(sql))
    log.info("schema initialized", path=str(SCHEMA_PATH))


if __name__ == "__main__":
    init_schema()
