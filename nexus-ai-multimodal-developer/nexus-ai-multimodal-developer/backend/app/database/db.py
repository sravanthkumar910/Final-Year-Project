"""
Database layer. Uses SQLite by default (zero-config, works anywhere) via
SQLAlchemy; set DATABASE_URL to a postgres:// URL to use PostgreSQL instead
-- no code changes needed elsewhere. (MongoDB is documented as an alternative
in the README; SQL was chosen as the default here because the result schema
is fixed/structured, which SQLAlchemy models cleanly.)
"""
import datetime
import uuid

from sqlalchemy import create_engine, Column, String, Float, DateTime, JSON, Integer
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import NullPool

from backend.app.core.config import DATABASE_URL

connect_args = {"check_same_thread": False, "timeout": 15} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    poolclass=NullPool if DATABASE_URL.startswith("sqlite") else None,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def new_id() -> str:
    return str(uuid.uuid4())


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id = Column(String, primary_key=True, default=new_id)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    available_modalities = Column(JSON)
    missing_modalities = Column(JSON)
    reliability_scores = Column(JSON)
    fusion_weights = Column(JSON)
    prediction = Column(String)
    confidence = Column(Float)
    class_probabilities = Column(JSON)
    modality_details = Column(JSON)
    input_evidence = Column(JSON)
    synthesis = Column(JSON)
    overall_output = Column(String)
    combined_solution = Column(String)
    evaluation_summary = Column(JSON)
    quality_table = Column(JSON)
    recommendations = Column(JSON)
    output = Column(JSON, nullable=True)
    processing_time_ms = Column(Float)
    device = Column(String)
    encoder_backends = Column(JSON)
    model_note = Column(String)
    report_path = Column(String, nullable=True)


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(String, primary_key=True, default=new_id)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    name = Column(String)
    config = Column(JSON)
    results = Column(JSON)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(String, primary_key=True, default=new_id)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    status = Column(String, default="not_started")
    config = Column(JSON)
    epoch = Column(Integer, default=0)
    metrics = Column(JSON)


def _ensure_sqlite_columns():
    if not DATABASE_URL.startswith("sqlite"):
        return

    with engine.begin() as conn:
        try:
            existing = conn.exec_driver_sql("PRAGMA table_info(analysis_results)").fetchall()
        except Exception:
            existing = []

        columns = {row[1] for row in existing}
        for column_name, column_type in {
            "evaluation_summary": "JSON",
            "quality_table": "JSON",
            "recommendations": "JSON",
            "output": "JSON",
            "input_evidence": "JSON",
            "synthesis": "JSON",
            "overall_output": "TEXT",
            "combined_solution": "TEXT",
        }.items():
            if column_name in columns:
                continue
            try:
                conn.exec_driver_sql(
                    f"ALTER TABLE analysis_results ADD COLUMN {column_name} {column_type}"
                )
            except Exception as exc:  # pragma: no cover - safety net for stale SQLite files
                if "duplicate column name" not in str(exc):
                    raise


_DB_INITIALIZED = False


def init_db():
    global _DB_INITIALIZED
    if _DB_INITIALIZED:
        return
    Base.metadata.create_all(bind=engine)
    _ensure_sqlite_columns()
    _DB_INITIALIZED = True


def get_session():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
