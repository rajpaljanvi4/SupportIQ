
from app.db.models import Base, Ticket, KnowledgeDocument, KnowledgePassage
from app.db.session import engine


def create_tables():
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully!")


if __name__ == "__main__":
    create_tables()












