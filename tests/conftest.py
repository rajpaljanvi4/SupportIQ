
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.models import Base


@pytest.fixture
def db_session():
    from app.core.config import DATABASE_URL

    test_url = DATABASE_URL.rsplit("/", 1)[0] + "/supportiq_test"
    engine = create_engine(test_url, pool_pre_ping=True)

    Base.metadata.create_all(bind=engine)

    try:
        with Session(engine) as session:
            yield session
            session.rollback()
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
