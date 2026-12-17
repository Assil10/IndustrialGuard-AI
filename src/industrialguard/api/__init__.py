"""FastAPI service exposing RUL predictions, uncertainty, and monitoring status."""

from .service import create_app

__all__ = ["create_app"]
