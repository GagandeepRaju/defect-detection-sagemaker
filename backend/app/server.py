"""Entry point for gunicorn: `gunicorn app.server:app`."""

from .main import create_app

app = create_app()
