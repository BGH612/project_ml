import os
from typing import Any

import gradio as gr
import requests
import time


# Конфигурация

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_SHORT = int(os.getenv("REQUEST_TIMEOUT_SHORT", 3))
REQUEST_TIMEOUT_MEDIUM = int(os.getenv("REQUEST_TIMEOUT_MEDIUM", 5))
REQUEST_TIMEOUT_PREDICT = int(os.getenv("REQUEST_TIMEOUT_PREDICT", 15))
TASK_POLL_INTERVAL = float(os.getenv("TASK_POLL_INTERVAL", 1.0))
TASK_POLL_TIMEOUT = int(os.getenv("TASK_POLL_TIMEOUT", 30))


# Вспомогательные функции

def extract_backend_message(response: requests.Response, default_message: str) -> str:
    """
    Пытается аккуратно достать message из JSON-ответа backend.
    Если не получается — возвращает default_message.
    """
    try:
        data = response.json()
        if isinstance(data, dict):
            message = data.get("message")
            if isinstance(message, str) and message.strip():
                return message
    except Exception:
        pass
    return default_message


def backend_available() -> bool:
    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=REQUEST_TIMEOUT_SHORT,
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def empty_reference_updates(status_text: str):
    return (
        gr.update(choices=[], value=None),
        gr.update(choices=[], value=None),
        gr.update(choices=[], value=None),
        gr.update(choices=[], value=None),
        status_text,
    )


def init_page():
    """
    При загрузке страницы:
    1) проверяем доступность backend через /health
    2) загружаем справочники через /reference-data
    """
    try:
        health_response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=REQUEST_TIMEOUT_MEDIUM,
        )

        if health_response.status_code == 503:
            return empty_reference_updates("Сервис временно недоступен")

        if health_response.status_code != 200:
            message = extract_backend_message(
                health_response,
                "Ошибка проверки состояния backend",
            )
            return empty_reference_updates(message)

        ref_response = requests.get(
            f"{API_BASE_URL}/reference-data",
            timeout=REQUEST_TIMEOUT_MEDIUM,
        )

        if ref_response.status_code == 503:
            return empty_reference_updates("Сервис временно недоступен")

        if ref_response.status_code != 200:
            message = extract_backend_message(
                ref_response,
                "Не удалось загрузить справочники",
            )
            return empty_reference_updates(message)

        data = ref_response.json()

        brands = data.get("brands", [])
        fuels = data.get("fuels", [])
        transmissions = data.get("transmissions", [])
        colors = data.get("colors", [])

        if not brands or not fuels or not transmissions or not colors:
            return empty_reference_updates("Справочники загружены некорректно")

        return (
            gr.update(choices=brands, value=brands[0]),
            gr.update(choices=fuels, value=fuels[0]),
            gr.update(choices=transmissions, value=transmissions[0]),
            gr.update(choices=colors, value=colors[0]),
            "Backend доступен",
        )

    except requests.RequestException:
        return empty_reference_updates("Сервис временно недоступен")
    except Exception:
        return empty_reference_updates("Ошибка инициализации страницы")


def start_calc():
    """
    Промежуточный статус перед вызовом модели.
    """
    return "Идет расчет...", ""


def validate_inputs(
    accidents_count: Any,
    mileage_km: Any,
    brand: Any,
    fuel_type: Any,
    transmission: Any,
    color: Any,
    horsepower: Any,
    year: Any,
):
    if accidents_count is None:
        return "Введите количество ДТП", ""
    if mileage_km is None:
        return "Введите пробег", ""
    if not brand:
        return "Введите марку", ""
    if not fuel_type:
        return "Выберите топливо", ""
    if not transmission:
        return "Выберите коробку", ""
    if not color:
        return "Введите цвет", ""
    if horsepower is None:
        return "Введите мощность", ""
    if year is None:
        return "Введите год", ""

    if accidents_count < 0:
        return "Количество ДТП не может быть отрицательным", ""
    if mileage_km < 0:
        return "Некорректные значения пробега", ""
    if horsepower <= 0:
        return "Некорректные значения мощности", ""
    if year <= 1950:
        return "Не рассчитываем стоимость для ретро автомобилей", ""
    if year > 2026:
        return "Не рассчитываем стоимость для автомобилей из будущего", ""

    return None


def predict_price(
    accidents_count,
    mileage_km,
    brand,
    fuel_type,
    transmission,
    color,
    horsepower,
    year,
):
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if r.status_code == 503:
            return "Сервис временно недоступен", ""
    except:
        return "Сервис временно недоступен", ""
    # 1. Локальная валидация UI
    validation_result = validate_inputs(
        accidents_count,
        mileage_km,
        brand,
        fuel_type,
        transmission,
        color,
        horsepower,
        year,
    )
    if validation_result is not None:
        return validation_result

    # 2. Быстрая проверка доступности backend
    try:
        health_response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=REQUEST_TIMEOUT_SHORT,
        )
        if health_response.status_code == 503:
            return "Сервис временно недоступен", ""
        if health_response.status_code != 200:
            message = extract_backend_message(
                health_response,
                "Backend недоступен",
            )
            return message, ""
    except requests.RequestException:
        return "Сервис временно недоступен", ""

    # 3. Подготовка payload
    payload = {
        "accidents_count": int(accidents_count),
        "mileage_km": float(mileage_km),
        "brand": str(brand).strip(),
        "fuel_type": str(fuel_type).strip(),
        "transmission": str(transmission).strip(),
        "color": str(color).strip(),
        "horsepower": float(horsepower),
        "year": int(year),
    }

    # 4. Запрос на предсказание

    try:
        # 1. Старт асинхронной задачи
        response = requests.post(
            f"{API_BASE_URL}/predict/async",
            json=payload,
            timeout=REQUEST_TIMEOUT_SHORT,
        )

        if response.status_code == 503:
            return "Сервис временно недоступен", ""

        if response.status_code == 422:
            message = extract_backend_message(
                response,
                "Некорректные входные данные",
            )
            return message, ""

        if response.status_code >= 500:
            message = extract_backend_message(
                response,
                "Ошибка сервиса при запуске расчета",
            )
            return message, ""

        response.raise_for_status()
        data = response.json()
        task_id = data.get("task_id")

        if not task_id:
            return "Backend не вернул task_id", ""

        # 2. Polling статуса
        started_at = time.time()

        while time.time() - started_at < TASK_POLL_TIMEOUT:
            status_response = requests.get(
                f"{API_BASE_URL}/tasks/{task_id}",
                timeout=REQUEST_TIMEOUT_SHORT,
            )

            if status_response.status_code >= 500:
                message = extract_backend_message(
                    status_response,
                    "Ошибка сервиса при проверке статуса",
                )
                return message, ""

            status_response.raise_for_status()
            status_data = status_response.json()

            state = status_data.get("state")
            ready = status_data.get("ready", False)
            failed = status_data.get("failed", False)
            result_data = status_data.get("result")
            error = status_data.get("error")

            if failed:
                return error or "Ошибка выполнения задачи", ""

            if ready:
                if not isinstance(result_data, dict):
                    return "Backend вернул некорректный результат задачи", ""

                predicted_price = result_data.get("predicted_price")
                currency = result_data.get("currency", "USD")

                if predicted_price is None:
                    return "В результате задачи отсутствует цена", ""

                price_text = f"{round(predicted_price):,} {currency}".replace(",", " ")
                return "✅ Расчет завершен", price_text

            time.sleep(TASK_POLL_INTERVAL)

        return "Превышено время ожидания результата", ""

    except requests.RequestException:
        return "Сервис временно недоступен", ""
    except Exception:
        return "Ошибка обработки запроса", ""

# UI

with gr.Blocks(title="Оценка стоимости автомобиля") as demo:
    gr.Markdown("## Оценка стоимости автомобиля")
    gr.Markdown("Введите параметры автомобиля и нажмите **Рассчитать**.")

    with gr.Row():
        with gr.Column():
            accidents_count = gr.Number(
                label="Количество ДТП",
                value=0,
                precision=0
            )
            mileage_km = gr.Number(
                label="Пробег, км",
                value=0,
                precision=0
            )
            brand = gr.Dropdown(
                label="Марка, выберите из списка или введите марку машины",
                choices=[],
                allow_custom_value=True,
            )
            fuel_type = gr.Dropdown(
                label="Тип топлива",
                choices=[],
            )

        with gr.Column():
            transmission = gr.Dropdown(
                label="Трансмиссия",
                choices=[],
            )
            color = gr.Dropdown(
                label="Цвет, выберите из списка или введите цвет машины",
                choices=[],
                allow_custom_value=True,
            )
            horsepower = gr.Number(
                label="Мощность, л.с.",
                value=150
            )
            year = gr.Number(
                label="Год выпуска",
                value=2020,
                precision=0
            )

    calc_btn = gr.Button("Рассчитать", variant="primary")
    status = gr.Textbox(label="Статус", interactive=False)
    result = gr.Textbox(label="Оценочная цена", interactive=False)

    demo.load(
        fn=init_page,
        inputs=[],
        outputs=[brand, fuel_type, transmission, color, status],
    )

    calc_btn.click(
        fn=start_calc,
        inputs=[],
        outputs=[status, result],
        queue=False,
    ).then(
        fn=predict_price,
        inputs=[
            accidents_count,
            mileage_km,
            brand,
            fuel_type,
            transmission,
            color,
            horsepower,
            year,
        ],
        outputs=[status, result],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)