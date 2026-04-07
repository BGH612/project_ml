from sqlalchemy import Column, Integer, Float, String, DateTime
from sqlalchemy.sql import func

from app.db import Base


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(64), unique=True, nullable=False, index=True)

    accidents_count = Column(Integer, nullable=False)
    mileage_km = Column(Float, nullable=False)
    brand = Column(String(100), nullable=False)
    fuel_type = Column(String(50), nullable=False)
    transmission = Column(String(50), nullable=False)
    color = Column(String(100), nullable=False)
    horsepower = Column(Float, nullable=False)
    year = Column(Integer, nullable=False)

    predicted_price = Column(Float, nullable=False)
    currency = Column(String(10), nullable=False, default="USD")

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)