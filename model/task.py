import os
import time
import uuid
import logging

import joblib
from celery import states
from celery.exceptions import Ignore

from celery_app import celery_app
from model_utils import PricePreprocessor, ONNXPriceModel
from app.db import SessionLocal
from app.models import PredictionRecord
logger = logging.getLogger("car-price-worker")

MODEL_PATH = os.getenv("MODEL_PATH", "price_model.onnx")
MODEL_META_PATH = os.getenv("MODEL_META_PATH", "price_model_meta.pkl")

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        meta = joblib.load(MODEL_META_PATH)
        preprocessor = PricePreprocessor(columns=meta["columns"])
        model = ONNXPriceModel(
            onnx_path=MODEL_PATH,
            columns=meta["columns"],
            onnx_columns=meta["onnx_columns"],
        )
        _pipeline = (preprocessor, model)
    return _pipeline


@celery_app.task(name="task.predict_price_task", bind=True)
def predict_price_task(self, payload: dict):
    started_at = time.time()
    request_id = str(uuid.uuid4())
    logger.info("Task started | task_id=%s | request_id=%s | payload=%s", self.request.id, request_id, payload)
    try:
        self.update_state(
            state="STARTED",
            meta={
                "status": "started",
                "request_id": request_id,
            },
        )

        preprocessor, model = get_pipeline()
        X = preprocessor.transform(payload)
        price = model.predict(X)
        price = round(float(price), 2)

        db = SessionLocal()
        try:
            record = PredictionRecord(
                request_id=request_id,
                accidents_count=int(payload["accidents_count"]),
                mileage_km=float(payload["mileage_km"]),
                brand=str(payload["brand"]),
                fuel_type=str(payload["fuel_type"]),
                transmission=str(payload["transmission"]),
                color=str(payload["color"]),
                horsepower=float(payload["horsepower"]),
                year=int(payload["year"]),
                predicted_price=price,
                currency="USD",
            )
            db.add(record)
            db.commit()
            db.refresh(record)
        finally:
            db.close()

        result = {
            "status": "completed",
            "request_id": request_id,
            "predicted_price": price,
            "currency": "USD",
            "duration_sec": round(time.time() - started_at, 3),
        }

        logger.info(
            "Task finished successfully | task_id=%s | request_id=%s | result=%s",
            self.request.id,
            request_id,
            result,
        )

        return result
        

    except Exception as e:
        logger.exception(
            "Task failed | task_id=%s | request_id=%s | error=%s",
            self.request.id,
            request_id,
            repr(e),
        )

        self.update_state(
            state=states.FAILURE,
            meta={
                "status": "failed",
                "request_id": request_id,
                "error": repr(e),
            },
        )

        raise