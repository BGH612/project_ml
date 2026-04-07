#!/bin/sh
set -e

echo "Ждем миграции..."
sleep 3

echo "Применяем миграцию БД..."
alembic -c /app/alembic.ini upgrade head

echo "🚀 Starting FastAPI..."
exec "$@"