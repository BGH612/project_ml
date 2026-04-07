import logging
import time
import uuid
from contextlib import asynccontextmanager
import os
import joblib
from task import predict_price_task
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict
import asyncio
from fastapi import HTTPException
import uuid
from celery.result import AsyncResult
from fastapi import WebSocket, WebSocketDisconnect
from prometheus_fastapi_instrumentator import Instrumentator
from celery_app import celery_app
from fastapi import Depends
from sqlalchemy.orm import Session
from sqlalchemy import text
import redis
from app.db import get_db
from app.models import PredictionRecord
from app.schemas_db import PredictionHistoryItem

from model_utils import PricePreprocessor, PricePipeline, ONNXPriceModel

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))

MODEL_PATH = os.getenv("MODEL_PATH", "price_model.onnx")
MODEL_META_PATH = os.getenv("MODEL_META_PATH", "price_model_meta.pkl")

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


# Справочники

BRANDS = [
    "BMW", "Audi", "Mercedes-Benz", "Porsche", "Volkswagen", "Toyota",
    "Honda", "Nissan", "Mazda", "Subaru", "Mitsubishi", "Hyundai", "Kia",
    "Ford", "Chevrolet", "Jeep", "Dodge", "Cadillac", "Lincoln", "Lexus",
    "Infiniti", "Acura", "Genesis", "Jaguar", "Land Rover", "Mini",
    "Alfa Romeo", "Maserati", "Tesla", "Rivian", "Lucid", "Polestar",
    "Geely", "Chery", "Haval", "Great Wall", "BYD", "Omoda", "Exeed",
    "Lada", "UAZ", "GAZ", "Moskvich", "Bentley", "Rolls-Royce",
    "Ferrari", "Lamborghini", "Bugatti", "McLaren",
]

FUELS = ["Gasoline", "Diesel", "Hybrid", "Electric", "other"]
TRANSMISSIONS = ["automatic", "manual", "robot", "other"]

COLORS = [
    "black", "white", "gray", "silver", "beige", "blue", "red", "green",
    "yellow", "orange", "brown", "dark blue", "light blue", "navy",
    "sky blue", "dark green", "light green", "olive", "burgundy", "wine",
    "turquoise", "cyan", "gold", "bronze", "pink", "purple", "violet",
    "metallic", "pearl", "matte black", "matte gray", "other",
]



# Логирование
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("car-price-api")


##Сериализация задач
def serialize_task_result(task: AsyncResult) -> dict:
    state = task.state

    base = {
        "task_id": task.id,
        "state": state,
        "ready": task.ready(),
        "successful": task.successful(),
        "failed": task.failed(),
        "result": None,
        "error": None,
    }

    if state == "PENDING":
        return base

    if state == "STARTED":
        info = task.info if isinstance(task.info, dict) else {}
        base["result"] = info
        return base

    if state == "SUCCESS":
        base["result"] = task.result if isinstance(task.result, dict) else {"value": task.result}
        return base

    if state == "FAILURE":
        if isinstance(task.info, dict):
            base["error"] = task.info.get("error", "Task failed")
            base["result"] = task.info
        else:
            base["error"] = str(task.info)
        return base

    if isinstance(task.info, dict):
        base["result"] = task.info

    return base

# Pydantic-схемы

class PredictRequest(BaseModel):
    # Валидация данных
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "accidents_count": 1,
                "mileage_km": 85000,
                "brand": "BMW",
                "fuel_type": "Gasoline",
                "transmission": "automatic",
                "color": "black",
                "horsepower": 190,
                "year": 2020,
            }
        }
    )

    accidents_count: int = Field(
        ...,
        ge=0,
        le=20,
        description="Количество зарегистрированных ДТП в истории автомобиля.",
        examples=[1],
    )
    mileage_km: float = Field(
        ...,
        ge=0,
        le=1_500_000,
        description="Пробег автомобиля в километрах.",
        examples=[85000],
    )
    brand: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Марка автомобиля.",
        examples=["BMW"],
    )
    fuel_type: str = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Тип топлива.",
        examples=["Gasoline"],
    )
    transmission: str = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Тип трансмиссии.",
        examples=["automatic"],
    )
    color: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Цвет автомобиля.",
        examples=["black"],
    )
    horsepower: float = Field(
        ...,
        gt=0,
        le=2500,
        description="Мощность двигателя в лошадиных силах.",
        examples=[190],
    )
    year: int = Field(
        ...,
        ge=1951,
        le=2026,
        description="Год выпуска автомобиля.",
        examples=[2020],
    )


class PredictResponse(BaseModel):
    # Валидация данных
    predicted_price: float = Field(
        ...,
        description="Предсказанная стоимость автомобиля.",
        examples=[24500.75],
    )
    currency: str = Field(
        default="USD",
        description="Валюта результата.",
        examples=["USD"],
    )
    request_id: str = Field(
        ...,
        description="Уникальный идентификатор запроса для трассировки в логах.",
        examples=["5c978abc-4fd8-4f00-9adf-fd1fdb58b76a"],
    )


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool = Field(..., examples=[True])
    db_ok: bool = Field(..., examples=[True])
    redis_ok: bool = Field(..., examples=[True])
    service: str = Field(..., examples=["car-price-api"])

##Pydantic схемы
class ReferenceDataResponse(BaseModel):
    brands: list[str] = Field(description="Список поддерживаемых марок автомобилей.")
    fuels: list[str] = Field(description="Список поддерживаемых типов топлива.")
    transmissions: list[str] = Field(description="Список поддерживаемых типов трансмиссии.")
    colors: list[str] = Field(description="Список поддерживаемых цветов.")


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Машиночитаемый код ошибки.", examples=["validation_error"])
    message: str = Field(..., description="Описание ошибки.", examples=["Некорректные входные данные"])
    details: list | None = Field(default=None, description="Детали ошибки, если доступны.")
    request_id: str | None = Field(default=None, description="Идентификатор запроса.")


class AsyncTaskCreatedResponse(BaseModel):
    task_id: str = Field(..., description="ID задачи Celery", examples=["a1b2c3"])
    status: str = Field(..., description="Начальный статус задачи", examples=["PENDING"])


class AsyncTaskStatusResponse(BaseModel):
    task_id: str = Field(..., description="ID задачи Celery")
    state: str = Field(..., description="Текущее состояние задачи", examples=["PENDING"])
    ready: bool = Field(..., description="Готов ли результат")
    successful: bool = Field(..., description="Завершилась ли задача успешно")
    failed: bool = Field(..., description="Завершилась ли задача с ошибкой")
    result: dict | None = Field(default=None, description="Результат, если задача завершена")
    error: str | None = Field(default=None, description="Ошибка, если задача завершилась с ошибкой")

# Обертка над pipeline с логированием этапов

class LoggedPricePipeline:
    # Логирование
    def __init__(self, preprocessor: PricePreprocessor, model: ONNXPriceModel):
        self.preprocessor = preprocessor
        self.model = model

    def predict(self, payload: dict) -> float:
        total_start = time.perf_counter()

        preprocess_start = time.perf_counter()
        prepared = self.preprocessor.transform(payload)
        preprocess_ms = (time.perf_counter() - preprocess_start) * 1000

        inference_start = time.perf_counter()
        prediction = self.model.predict(prepared)
        inference_ms = (time.perf_counter() - inference_start) * 1000

        total_ms = (time.perf_counter() - total_start) * 1000

        logger.info(
            "Prediction completed | preprocess_ms=%.2f | inference_ms=%.2f | total_ms=%.2f",
            preprocess_ms,
            inference_ms,
            total_ms,
        )

        return float(prediction)



# Lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Управление жизненным циклом
    startup_start = time.perf_counter()
    logger.info("Application startup: loading model artifacts")

    try:
        meta_load_start = time.perf_counter()
        meta = joblib.load(MODEL_META_PATH)
        meta_load_ms = (time.perf_counter() - meta_load_start) * 1000
        logger.info("Metadata loaded | duration_ms=%.2f", meta_load_ms)

        preprocessor = PricePreprocessor(columns=meta["columns"])

        model_load_start = time.perf_counter()
        model = ONNXPriceModel(
            MODEL_PATH,
            columns=meta["columns"],
            onnx_columns=meta["onnx_columns"],
        )
        model_load_ms = (time.perf_counter() - model_load_start) * 1000
        logger.info("ONNX model loaded | duration_ms=%.2f", model_load_ms)

        pipeline = LoggedPricePipeline(preprocessor, model)
        app.state.pipeline = pipeline

        startup_ms = (time.perf_counter() - startup_start) * 1000
        logger.info("Application startup completed | total_duration_ms=%.2f", startup_ms)

    except Exception as e:
        app.state.pipeline = None
        logger.exception("Model loading error: %s", e)

    yield

    logger.info("Application shutdown started")
    logger.info("Application shutdown completed")


app = FastAPI(
    title="Car Price API",
    description="REST API для оценки стоимости автомобиля на основе признаков и ONNX-модели.",
    version="1.0.0",
    lifespan=lifespan,
)

Instrumentator(
    should_group_status_codes=False,
    should_ignore_untemplated=True,
    should_respect_env_var=False,
    should_instrument_requests_inprogress=True,
    excluded_handlers=["/metrics"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


# Middleware: request_id + время запроса
@app.middleware("http")
async def add_request_context(request: Request, call_next):
    # Логирование
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled exception | request_id=%s | path=%s", request_id, request.url.path)
        raise

    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id

    logger.info(
        "HTTP request processed | request_id=%s | method=%s | path=%s | status_code=%s | duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


# Обработчики ошибок

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Обработка ошибок
    request_id = getattr(request.state, "request_id", None)
    logger.warning(
        "Validation error | request_id=%s | path=%s | errors=%s",
        request_id,
        request.url.path,
        exc.errors(),
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "Некорректные входные данные",
            "details": exc.errors(),
            "request_id": request_id,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    # Обработка ошибок
    request_id = getattr(request.state, "request_id", None)
    logger.warning(
        "HTTP exception | request_id=%s | path=%s | status_code=%s | detail=%s",
        request_id,
        request.url.path,
        exc.status_code,
        exc.detail,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "http_error",
            "message": exc.detail,
            "details": None,
            "request_id": request_id,
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    # Обработка ошибок
    request_id = getattr(request.state, "request_id", None)
    logger.exception(
        "Unhandled application error | request_id=%s | path=%s | error=%s",
        request_id,
        request.url.path,
        repr(exc),
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "message": "Внутренняя ошибка сервиса",
            "details": None,
            "request_id": request_id,
        },
    )


# Эндпоинты
REDIS_URL = os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0")
@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": ErrorResponse}},
)
async def health(db: Session = Depends(get_db)):
    model_loaded = app.state.pipeline is not None

    db_ok = False
    redis_ok = False

    # Проверка БД
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    # Проверка Redis
    try:
        r = redis.Redis.from_url(REDIS_URL)
        redis_ok = r.ping()
    except Exception:
        redis_ok = False

    if not (model_loaded and db_ok and redis_ok):
        raise HTTPException(
            status_code=503,
            detail={
                "status": "degraded",
                "model_loaded": model_loaded,
                "db_ok": db_ok,
                "redis_ok": redis_ok,
                "service": "car-price-api",
            },
        )

    return {
        "status": "ok",
        "model_loaded": True,
        "db_ok": True,
        "redis_ok": True,
        "service": "car-price-api",
    }


@app.get("/reference-data", response_model=ReferenceDataResponse)
async def reference_data():
    return {
        "brands": BRANDS,
        "fuels": FUELS,
        "transmissions": TRANSMISSIONS,
        "colors": COLORS,
    }


@app.get("/predictions", response_model=list[PredictionHistoryItem])
async def get_predictions(db: Session = Depends(get_db)):
    items = db.query(PredictionRecord).order_by(PredictionRecord.id.desc()).limit(50).all()
    return items

@app.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    task = AsyncResult(task_id, app=celery_app)

    logger.info(
        "Task status checked | task_id=%s | state=%s | ready=%s | failed=%s | info=%s",
        task.id,
        task.state,
        task.ready(),
        task.failed(),
        repr(task.info),
    )

    return serialize_task_result(task)







#Вебсокет эндпоинт
@app.websocket("/ws/tasks/{task_id}")
async def websocket_task_status(websocket: WebSocket, task_id: str):
    await websocket.accept()
    try:
        while True:
            task = AsyncResult(task_id, app=celery_app)
            payload = serialize_task_result(task)
            await websocket.send_json(payload)

            if payload["ready"]:
                break

            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
    finally:
        await websocket.close()
#Асинхронный предикт отдельно

@app.post("/predict/async", response_model=AsyncTaskCreatedResponse)
async def predict_async(payload: PredictRequest):
    task_result = predict_price_task.delay(payload.model_dump())

    logger.info(
        "Async prediction task created | task_id=%s | payload=%s",
        task_result.id,
        payload.model_dump(),
    )

    return AsyncTaskCreatedResponse(
        task_id=task_result.id,
        status="PENDING",
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)

async def predict(request: Request, payload: PredictRequest, db: Session = Depends(get_db)):
    
    request_id = getattr(request.state, "request_id", None)

    if app.state.pipeline is None:
        raise HTTPException(status_code=503, detail="Service temporarily unavailable")

    total_start = time.perf_counter()

    try:
        price = await asyncio.wait_for(
            asyncio.to_thread(app.state.pipeline.predict, payload.model_dump()),
            timeout=5.0
        )

        total_ms = (time.perf_counter() - total_start) * 1000
        logger.info(
            "Predict endpoint succeeded | request_id=%s | total_ms=%.2f",
            request_id,
            total_ms,
        )


        record = PredictionRecord(
            request_id=request_id,
            accidents_count=payload.accidents_count,
            mileage_km=payload.mileage_km,
            brand=payload.brand,
            fuel_type=payload.fuel_type,
            transmission=payload.transmission,
            color=payload.color,
            horsepower=payload.horsepower,
            year=payload.year,
            predicted_price=round(price, 2),
            currency="USD",
        )

        db.add(record)
        db.commit()
        db.refresh(record)

        return {
            "predicted_price": round(price, 2),
            "currency": "USD",
            "request_id": request_id,
        }

    except asyncio.TimeoutError:
        logger.warning("Prediction timeout | request_id=%s", request_id)
        raise HTTPException(status_code=504, detail="Prediction timeout")

    except Exception as e:
        db.rollback()  
        logger.exception("Prediction failed | request_id=%s | error=%s", request_id, repr(e))
        raise HTTPException(status_code=500, detail="Prediction failed")