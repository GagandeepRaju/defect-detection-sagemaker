"""API tests. SageMaker is replaced by a fake runtime client, so no AWS account is needed."""

import base64
import io
import json
from dataclasses import replace

import pytest
from botocore.exceptions import ClientError, NoCredentialsError, ReadTimeoutError
from PIL import Image

from app.config import Settings
from app.images import BadImage, prepare
from app.limits import RateLimiter
from app.main import create_app
from app.predictor import PredictorError, SageMakerPredictor, _parse

HEATMAP = [[0.0, 0.5], [1.0, 0.25]]


class FakeRuntime:
    """Stands in for boto3's sagemaker-runtime client."""

    def __init__(self, probability=0.9, error=None, payload=None):
        self.probability = probability
        self.error = error
        self.payload = payload
        self.requests = []

    def invoke_endpoint(self, **kwargs):
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        payload = self.payload or {
            "predictions": [{"defect_probability": self.probability, "heatmap": HEATMAP}]
        }
        return {"Body": io.BytesIO(json.dumps(payload).encode())}


def picture(size=(200, 120), fmt="PNG", color=(200, 30, 30)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format=fmt)
    return out.getvalue()


@pytest.fixture
def artifacts(tmp_path):
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "candle_defective.jpg").write_bytes(picture(fmt="JPEG"))
    report = {
        "threshold": 0.4,
        "test": {"auc": 0.95},
        "samples": [
            {"file": "candle_defective.jpg", "category": "candle", "label": "defective"},
            {"file": "missing.jpg", "category": "candle", "label": "good"},
        ],
    }
    (tmp_path / "metrics.json").write_text(json.dumps(report))
    return tmp_path


@pytest.fixture
def settings(artifacts):
    return Settings(endpoint_name="defect-detection", artifacts_dir=artifacts)


def client_for(settings, runtime=None):
    runtime = runtime or FakeRuntime()
    predictor = SageMakerPredictor(settings.endpoint_name, settings.region, client=runtime)
    return create_app(settings, predictor).test_client(), runtime


def upload(client, data=None, name="part.png"):
    return client.post(
        "/api/predict",
        data={"image": (io.BytesIO(picture() if data is None else data), name)},
        content_type="multipart/form-data",
    )


def test_upload_is_scored_against_the_trained_threshold(settings):
    client, runtime = client_for(settings, FakeRuntime(probability=0.9))
    body = upload(client).get_json()
    assert body["defective"] is True
    assert body["probability"] == 0.9
    assert body["threshold"] == 0.4
    assert body["heatmap"] == HEATMAP
    assert body["truth"] is None

    sent = runtime.requests[0]
    assert sent["EndpointName"] == "defect-detection"
    assert sent["ContentType"] == "application/json"
    image = base64.b64decode(json.loads(sent["Body"])["instances"][0]["image_bytes"]["b64"])
    assert Image.open(io.BytesIO(image)).format == "JPEG"  # PNG upload was converted


def test_score_below_threshold_is_good(settings):
    client, _ = client_for(settings, FakeRuntime(probability=0.39))
    assert upload(client).get_json()["defective"] is False


def test_sample_reports_the_inspectors_label(settings):
    client, _ = client_for(settings)
    response = client.post("/api/predict", data={"sample": "candle_defective.jpg"})
    assert response.status_code == 200
    assert response.get_json()["truth"] == "defective"


@pytest.mark.parametrize("name", ["nope.jpg", "../metrics.json", "missing.jpg"])
def test_unknown_sample_is_refused(settings, name):
    client, runtime = client_for(settings)
    assert client.post("/api/predict", data={"sample": name}).status_code == 404
    assert client.get(f"/samples/{name}").status_code == 404
    assert runtime.requests == []


def test_sample_image_is_served(settings):
    client, _ = client_for(settings)
    response = client.get("/samples/candle_defective.jpg")
    assert response.status_code == 200 and response.mimetype == "image/jpeg"


def test_file_that_is_not_an_image_is_refused(settings):
    client, runtime = client_for(settings)
    response = upload(client, data=b"not an image at all", name="notes.txt")
    assert response.status_code == 400
    assert "photo" in response.get_json()["error"]
    assert runtime.requests == []


def test_missing_file_is_refused(settings):
    client, _ = client_for(settings)
    assert client.post("/api/predict", data={}).status_code == 400


def test_oversized_upload_is_refused(settings):
    client, _ = client_for(replace(settings, max_upload_mb=1))
    response = upload(client, data=b"x" * (2 * 1024 * 1024))
    assert response.status_code == 413
    assert "1 MB" in response.get_json()["error"]


def test_hourly_limit(settings):
    client, runtime = client_for(replace(settings, checks_per_hour=2))
    assert [upload(client).status_code for _ in range(3)] == [200, 200, 429]
    assert len(runtime.requests) == 2


def test_without_an_endpoint_the_app_says_so(artifacts):
    client = create_app(Settings(artifacts_dir=artifacts)).test_client()
    assert client.get("/api/info").get_json()["model_connected"] is False
    assert upload(client).status_code == 503
    assert client.post("/api/warm").get_json() == {"warming": False}


def test_info_includes_the_report_and_only_samples_that_exist(settings):
    client, _ = client_for(settings)
    body = client.get("/api/info").get_json()
    assert body["model_connected"] is True
    assert body["report"]["test"]["auc"] == 0.95
    assert "samples" not in body["report"]
    assert [sample["file"] for sample in body["samples"]] == ["candle_defective.jpg"]


def test_info_before_training(tmp_path):
    client = create_app(Settings(artifacts_dir=tmp_path)).test_client()
    body = client.get("/api/info").get_json()
    assert body["report"] is None and body["samples"] == [] and body["threshold"] == 0.5


def error(code):
    return ClientError({"Error": {"Code": code, "Message": "internal detail"}}, "InvokeEndpoint")


@pytest.mark.parametrize(
    "failure, status",
    [
        (error("ThrottlingException"), 429),
        (error("ModelNotReadyException"), 503),
        (error("ValidationError"), 503),
        (error("ModelError"), 502),
        (error("SomethingNew"), 502),
        (ReadTimeoutError(endpoint_url="https://runtime"), 504),
        (NoCredentialsError(), 503),
    ],
)
def test_aws_failures_become_plain_messages(settings, failure, status):
    client, _ = client_for(settings, FakeRuntime(error=failure))
    response = upload(client)
    assert response.status_code == status
    assert "internal detail" not in response.get_json()["error"]


def test_warm_wakes_the_endpoint_once(settings):
    client, runtime = client_for(settings)
    assert client.post("/api/warm").get_json() == {"warming": True}
    assert client.post("/api/warm").get_json() == {"warming": False}
    for _ in range(50):  # the wake-up call runs on a background thread
        if runtime.requests:
            break
        import time

        time.sleep(0.02)
    assert len(runtime.requests) == 1


def test_column_format_response_is_understood():
    prediction = _parse({"outputs": {"defect_probability": [0.2], "heatmap": [HEATMAP]}})
    assert prediction.probability == 0.2 and prediction.heatmap == HEATMAP


@pytest.mark.parametrize("payload", [{}, {"predictions": []}, {"predictions": [{"defect_probability": 7, "heatmap": HEATMAP}]}])
def test_unexpected_model_output_is_an_error(payload):
    with pytest.raises(PredictorError):
        _parse(payload)


def test_prepare_shrinks_large_photos_and_keeps_shape():
    image = Image.open(io.BytesIO(prepare(picture(size=(4000, 2000)), 1024)))
    assert image.size == (1024, 512) and image.mode == "RGB"


def test_prepare_rejects_empty_upload():
    with pytest.raises(BadImage):
        prepare(b"", 1024)


def test_rate_limiter_window_slides():
    now = [0.0]
    limiter = RateLimiter(2, 60, clock=lambda: now[0])
    assert [limiter.allow("a"), limiter.allow("a"), limiter.allow("a")] == [True, True, False]
    assert limiter.allow("b") is True
    now[0] = 61
    assert limiter.allow("a") is True


def test_frontend_is_served_with_a_fallback(settings, tmp_path):
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<h1>app</h1>")
    (static / "assets" / "app.js").write_text("console.log(1)")
    client, _ = client_for(replace(settings, static_dir=static))
    assert b"app" in client.get("/").data
    assert b"console" in client.get("/assets/app.js").data
    assert b"app" in client.get("/anything/else").data
    assert client.get("/api/unknown").status_code == 404
    assert client.get("/api/unknown").is_json
