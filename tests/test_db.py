
from app.db.session import test_db_connection as get_database_name


def test_database_connection():
    assert get_database_name() == "supportiq"
