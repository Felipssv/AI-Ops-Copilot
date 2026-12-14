from pathlib import Path
import re

import joblib
from sklearn.pipeline import Pipeline

from ai_ops_copilot.domain.exceptions import (
    DatasetNotFoundError,
    InvalidFeaturesError,
    InvalidFileFormatError,
)

_SAFE_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def save_model_pipeline(pipeline: Pipeline, output_dir: Path | str, model_id: str) -> Path:
    if not _SAFE_MODEL_ID_RE.fullmatch(model_id or ""):
        raise InvalidFeaturesError(
            message="Identificador de modelo inválido para gravação em disco.",
            details={"model_id": model_id},
        )
    path = Path(output_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    artifact_path = (path / f"{model_id}.joblib").resolve()
    if not artifact_path.is_relative_to(path):
        raise InvalidFileFormatError(
            message="Caminho de artefato fora do diretório autorizado.",
            details={"model_id": model_id},
        )

    joblib.dump(pipeline, artifact_path)
    return artifact_path


def load_model_pipeline(
    artifact_path: Path | str,
    allowed_dir: Path | str | None = None,
) -> Pipeline:
    path = Path(artifact_path).resolve()
    if allowed_dir is not None:
        base_dir = Path(allowed_dir).resolve()
        if not path.is_relative_to(base_dir):
            raise InvalidFileFormatError(
                message="Caminho do modelo fora do diretório autorizado.",
                details={"file_name": path.name},
            )

    if not path.exists():
        raise DatasetNotFoundError(path.name)

    return joblib.load(path)