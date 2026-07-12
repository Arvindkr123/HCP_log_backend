import os
from dotenv import load_dotenv
from sqlalchemy import Column, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

engine = create_engine("sqlite:///interaction.db", connect_args={"check_same_thread": False})

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class InteractionsLogs(Base):
    __tablename__ = "interactions_logs"

    id = Column(Integer, primary_key=True, index=True)
    hcpName = Column(String, nullable=False)
    interactionType = Column(String, nullable=False)
    date = Column(String, nullable=False)
    time = Column(String, nullable=False)
    attendees = Column(String, nullable=False)
    topics = Column(String, nullable=False)
    materials = Column(String, nullable=False)
    outcomes = Column(String, nullable=False)
    sentiment = Column(String, nullable=False)
    samples = Column(Text, nullable=True)
    followUps = Column(Text, nullable=True)
    chatInput = Column(Text, nullable=True)
    messages = Column(Text, nullable=True)


def init_db():
    Base.metadata.create_all(engine)

    inspector = inspect(engine)
    columns = {column["name"] for column in inspector.get_columns("interactions_logs")}

    with engine.begin() as connection:
        if "samples" not in columns:
            connection.execute(text("ALTER TABLE interactions_logs ADD COLUMN samples TEXT"))
        if "followUps" not in columns:
            connection.execute(text("ALTER TABLE interactions_logs ADD COLUMN \"followUps\" TEXT"))
        if "chatInput" not in columns:
            connection.execute(text("ALTER TABLE interactions_logs ADD COLUMN \"chatInput\" TEXT"))
        if "messages" not in columns:
            connection.execute(text("ALTER TABLE interactions_logs ADD COLUMN messages TEXT"))


init_db()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()