"""Settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    # Name of the SageMaker endpoint. Empty means the model is not connected yet.
    endpoint_name: str = ""
    region: str = "us-west-2"
    # Folder with metrics.json and samples/ from the training notebook.
    artifacts_dir: Path = _REPO_ROOT / "artifacts"
    # Folder with the built frontend. None when the frontend runs separately.
    static_dir: Path | None = None
    max_upload_mb: int = 8
    # Photos are shrunk to this many pixels on the long side before they are sent.
    send_max_side: int = 1024
    # Every check costs a little on SageMaker, so the public demo is capped.
    checks_per_hour: int = 40
    checks_per_day: int = 2000

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        static = env.get("STATIC_DIR", "")
        return cls(
            endpoint_name=env.get("SAGEMAKER_ENDPOINT", "").strip(),
            region=env.get("AWS_REGION", "").strip() or cls.region,
            artifacts_dir=Path(env.get("ARTIFACTS_DIR", "") or cls.artifacts_dir),
            static_dir=Path(static) if static else None,
            max_upload_mb=int(env.get("MAX_UPLOAD_MB", cls.max_upload_mb)),
            send_max_side=int(env.get("SEND_MAX_SIDE", cls.send_max_side)),
            checks_per_hour=int(env.get("CHECKS_PER_HOUR", cls.checks_per_hour)),
            checks_per_day=int(env.get("CHECKS_PER_DAY", cls.checks_per_day)),
        )
