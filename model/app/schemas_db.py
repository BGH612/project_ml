from datetime import datetime
from pydantic import BaseModel, ConfigDict


class PredictionHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    request_id: str
    accidents_count: int
    mileage_km: float
    brand: str
    fuel_type: str
    transmission: str
    color: str
    horsepower: float
    year: int
    predicted_price: float
    currency: str
    created_at: datetime