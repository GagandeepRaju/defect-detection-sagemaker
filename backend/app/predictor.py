"""Calls the model on its SageMaker endpoint."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    NoCredentialsError,
    ReadTimeoutError,
)


class PredictorError(Exception):
    """A failure with a message that is safe to show to a visitor."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Prediction:
    probability: float
    heatmap: list[list[float]]


_WAKING = "The model is starting up after a quiet spell. Try again in a few seconds."

# Error codes from SageMaker, mapped to (message, HTTP status).
_KNOWN_ERRORS = {
    "ValidationError": ("The model endpoint isn't deployed right now.", 503),
    "ModelNotReadyException": (_WAKING, 503),
    "ThrottlingException": ("The model is busy with other checks. Try again in a few seconds.", 429),
    "ServiceUnavailable": (_WAKING, 503),
    "ModelError": ("The model couldn't process that photo. Try a different one.", 502),
    "AccessDeniedException": ("This app isn't allowed to call the model. Its AWS key needs attention.", 503),
    "UnrecognizedClientException": ("This app's AWS key was rejected.", 503),
    "InvalidSignatureException": ("This app's AWS key was rejected.", 503),
}


class SageMakerPredictor:
    """Sends image bytes to a TensorFlow Serving model behind a SageMaker endpoint."""

    def __init__(self, endpoint_name: str, region: str, client=None):
        self.endpoint_name = endpoint_name
        self._client = client or boto3.client(
            "sagemaker-runtime",
            region_name=region,
            # A cold serverless endpoint can take most of a minute to answer.
            # No automatic retries: a retry would double the wait and the cost.
            config=Config(connect_timeout=5, read_timeout=70, retries={"total_max_attempts": 1}),
        )

    def predict(self, image_bytes: bytes) -> Prediction:
        # TensorFlow Serving's JSON format: binary inputs travel as {"b64": ...}.
        body = json.dumps(
            {"instances": [{"image_bytes": {"b64": base64.b64encode(image_bytes).decode("ascii")}}]}
        )
        try:
            response = self._client.invoke_endpoint(
                EndpointName=self.endpoint_name,
                ContentType="application/json",
                Accept="application/json",
                Body=body,
            )
            payload = json.loads(response["Body"].read())
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code", "")
            message, status = _KNOWN_ERRORS.get(code, ("The model service returned an error.", 502))
            raise PredictorError(message, status) from error
        except (ReadTimeoutError, ConnectTimeoutError) as error:
            raise PredictorError(_WAKING, 504) from error
        except NoCredentialsError as error:
            raise PredictorError("This app has no AWS key yet, so it can't reach the model.", 503) from error
        except (BotoCoreError, ValueError) as error:
            raise PredictorError("The model service couldn't be reached.", 502) from error
        return _parse(payload)


def _parse(payload: dict) -> Prediction:
    """Reads either of TensorFlow Serving's response shapes (row or column)."""
    try:
        if "predictions" in payload:
            first = payload["predictions"][0]
            probability, heatmap = first["defect_probability"], first["heatmap"]
        else:
            outputs = payload["outputs"]
            probability, heatmap = outputs["defect_probability"][0], outputs["heatmap"][0]
        probability = float(probability)
        heatmap = [[round(float(value), 4) for value in row] for row in heatmap]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise PredictorError("The model returned an answer this app didn't understand.", 502) from error
    if not 0.0 <= probability <= 1.0 or not heatmap:
        raise PredictorError("The model returned an answer this app didn't understand.", 502)
    return Prediction(probability=probability, heatmap=heatmap)
