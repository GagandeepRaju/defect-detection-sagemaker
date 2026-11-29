"""The web API: checks a product photo for defects and reports how the model did in testing."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from .config import Settings
from .images import BadImage, prepare, tiny_image
from .limits import RateLimiter
from .predictor import PredictorError, SageMakerPredictor

# A serverless endpoint goes cold after a few idle minutes. If nothing has
# called it for this long, opening the page wakes it in the background.
_WARM_AFTER_SECONDS = 240


def _load_report(artifacts_dir: Path) -> dict | None:
    """The training notebook's metrics.json, or None before the model is trained."""
    try:
        report = json.loads((artifacts_dir / "metrics.json").read_text())
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) else None


def create_app(settings: Settings | None = None, predictor=None) -> Flask:
    settings = settings or Settings.from_env()
    if predictor is None and settings.endpoint_name:
        predictor = SageMakerPredictor(settings.endpoint_name, settings.region)

    report = _load_report(settings.artifacts_dir)
    samples_dir = settings.artifacts_dir / "samples"
    samples = {
        sample["file"]: sample
        for sample in (report or {}).get("samples", [])
        if isinstance(sample, dict) and (samples_dir / str(sample.get("file"))).is_file()
    }
    threshold = float((report or {}).get("threshold", 0.5))

    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    # The app runs behind one reverse proxy, which reports the visitor's address.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)

    hourly = RateLimiter(settings.checks_per_hour, 3600)
    daily = RateLimiter(settings.checks_per_day, 86400)
    # The monotonic clock can start near zero, so "never" must not be 0.
    last_call = {"at": float("-inf")}
    warm_lock = threading.Lock()

    def fail(message: str, status: int):
        return jsonify({"error": message}), status

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException):
        if error.code == 413:
            return fail(f"That photo is larger than {settings.max_upload_mb} MB. Use a smaller one.", 413)
        if request.path.startswith("/api/"):
            return fail(error.description or error.name, error.code or 500)
        return error

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "model_connected": predictor is not None})

    @app.get("/api/info")
    def info():
        return jsonify(
            {
                "model_connected": predictor is not None,
                "threshold": threshold,
                "report": {key: value for key, value in (report or {}).items() if key != "samples"} or None,
                # In a fixed but arbitrary order, so position doesn't give the label away.
                "samples": sorted(samples.values(), key=lambda s: hashlib.sha1(s["file"].encode()).hexdigest()),
                "limits": {"max_upload_mb": settings.max_upload_mb, "checks_per_hour": settings.checks_per_hour},
            }
        )

    @app.post("/api/warm")
    def warm():
        """Wakes the endpoint in the background so the first real check is quick."""
        if predictor is None:
            return jsonify({"warming": False}), 200
        with warm_lock:
            due = time.monotonic() - last_call["at"] > _WARM_AFTER_SECONDS
            if due:
                last_call["at"] = time.monotonic()
        if due:

            def wake():
                try:
                    predictor.predict(tiny_image())
                except PredictorError:
                    pass  # the visitor's own check will report any real problem

            threading.Thread(target=wake, daemon=True).start()
        return jsonify({"warming": due}), 202 if due else 200

    @app.post("/api/predict")
    def predict():
        if predictor is None:
            return fail("The model isn't connected yet. It is being deployed to SageMaker.", 503)

        sample_name = request.form.get("sample", "")
        if sample_name:
            if sample_name not in samples:
                return fail("That sample doesn't exist.", 404)
            data = (samples_dir / sample_name).read_bytes()
        else:
            upload = request.files.get("image")
            data = upload.read() if upload else b""
        try:
            image = prepare(data, settings.send_max_side)
        except BadImage as error:
            return fail(str(error), 400)

        visitor = request.remote_addr or "unknown"
        if not hourly.allow(visitor):
            return fail("You've reached this demo's hourly limit. Come back in a little while.", 429)
        if not daily.allow("everyone"):
            return fail("This demo has reached its limit for today. Try again tomorrow.", 429)

        started = time.monotonic()
        try:
            prediction = predictor.predict(image)
        except PredictorError as error:
            return fail(str(error), error.status)
        finished = time.monotonic()
        last_call["at"] = finished

        return jsonify(
            {
                "probability": round(prediction.probability, 4),
                "defective": prediction.probability >= threshold,
                "threshold": threshold,
                "heatmap": prediction.heatmap,
                "model_ms": round((finished - started) * 1000),
                # For test-set samples, what an inspector labelled the product.
                "truth": samples[sample_name]["label"] if sample_name else None,
            }
        )

    @app.get("/samples/<path:name>")
    def sample_image(name: str):
        if name not in samples:
            abort(404)
        return send_from_directory(samples_dir, name, max_age=86400)

    if settings.static_dir:
        static_dir = settings.static_dir.resolve()

        @app.get("/")
        @app.get("/<path:path>")
        def frontend(path: str = "index.html"):
            if path.startswith("api/"):
                abort(404)
            if (static_dir / path).is_file():
                return send_from_directory(static_dir, path)
            return send_from_directory(static_dir, "index.html")

    return app
