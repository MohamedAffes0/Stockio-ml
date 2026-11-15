"""
Point d'entrée uvicorn pour l'API Stockio.

    uv run uvicorn stockio.api.main:app --port 8000
    DATABASE_URL=postgresql://... uv run uvicorn stockio.api.main:app --port 8000
"""

from stockio.api.app import app  # noqa: F401
