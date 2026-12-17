"""ASGI entrypoint: ``uvicorn industrialguard.api.main:app``."""

from .service import create_app

app = create_app()
