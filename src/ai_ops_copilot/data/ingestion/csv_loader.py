import csv
import hashlib
import io
from pathlib import Path
import pandas as pd

from ai_ops_copilot.domain.exceptions import InvalidFileFormatError
from ai_ops_copilot.domain.orders import REQUIRED_ORDER_COLUMNS

_ALLOWED_CSV_MIME_TYPES = frozenset(
    {
        "",
        "text/csv",
        "application/csv",
        "text/plain",
        "application/vnd.ms-excel",
        "application/octet-stream",
    }
)

_FORBIDDEN_MAGIC_PREFIXES = (
    b"mz",  # Executável Windows PE/EXE/DLL
    b"\x7felf",  # Binário ELF Linux
    b"pk\x03\x04",  # Arquivo ZIP / XLSX / JAR / DOCX
    b"%pdf",  # PDF
    b"\x89png",  # PNG
    b"\xff\xd8\xff",  # JPEG
    b"gif8",  # GIF
    b"<!doctype",  # HTML
    b"<html",  # HTML
    b"<script",  # JS/XSS
    b"<?php",  # Script PHP
    b"#!/",  # Shebang script shell/python
)

_TEXT_COLUMNS_TO_SANITIZE = (
    "order_id",
    "created_at",
    "region",
    "order_category",
    "vehicle_type",
    "weather_condition",
)

_NUMERIC_COLUMNS = (
    "order_value",
    "estimated_prep_minutes",
    "estimated_delivery_minutes",
    "actual_prep_minutes",
    "actual_delivery_minutes",
)

_BOOLEAN_COLUMNS = ("is_late",)

_ALLOWED_BOOL_TOKENS = frozenset(
    {"true", "false", "1", "0", "1.0", "0.0", "yes", "no", "sim", "nao", "não"}
)

_MAX_CELL_LENGTH = 128

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_NUMERIC_FORBIDDEN_PREFIXES = ("=", "+", "@", "\t", "\r")


def compute_file_sha256(file_path: Path | str) -> str:
    path = Path(file_path)
    if not path.exists():
        raise InvalidFileFormatError(
            message="O path do arquivo não existe!",
            details={"file_name": path.name},
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_orders_dataframe_structure(df: pd.DataFrame, file_label: str) -> pd.DataFrame:
    if df.empty:
        raise InvalidFileFormatError(
            message="O arquivo csv não há registros(arquivo vazio)!",
            details={"file_name": file_label},
        )

    missing_cols = [col for col in REQUIRED_ORDER_COLUMNS if col not in df.columns]
    if missing_cols:
        raise InvalidFileFormatError(
            message=f"As seguintes colunas estão faltando: {missing_cols}",
            details={"file_name": file_label, "missing_columns": missing_cols},
        )
    return df


def _check_csv_injection_and_scripts(df: pd.DataFrame, file_label: str) -> None:
    """Bloqueia fórmulas, XSS/HTML, células gigantes e tipos malformados em TODAS as 12 colunas oficiais."""
    for col in REQUIRED_ORDER_COLUMNS:
        if col not in df.columns:
            continue
        series = df[col].dropna().astype(str).str.strip()
        series = series[series != ""]
        if series.empty:
            continue

        if (series.str.len() > _MAX_CELL_LENGTH).any():
            raise InvalidFileFormatError(
                message=f"Célula excede o limite máximo de {_MAX_CELL_LENGTH} caracteres na coluna '{col}'.",
                details={"file_name": file_label, "column": col},
            )

        lowered = series.str.lower()
        if lowered.str.contains(r"<script|javascript:|</?[a-z][^>]*>", regex=True).any():
            raise InvalidFileFormatError(
                message=f"Conteúdo de script ou HTML não permitido detectado na coluna '{col}'.",
                details={"file_name": file_label, "column": col},
            )

        first_chars = series.str[:1]
        if col in _TEXT_COLUMNS_TO_SANITIZE:
            if first_chars.isin(_FORMULA_PREFIXES).any():
                raise InvalidFileFormatError(
                    message=f"Conteúdo potencialmente malicioso detectado na coluna '{col}' (injeção de fórmula).",
                    details={"file_name": file_label, "column": col},
                )
        elif col in _NUMERIC_COLUMNS:
            if first_chars.isin(_NUMERIC_FORBIDDEN_PREFIXES).any() or pd.to_numeric(series, errors="coerce").isna().any():
                raise InvalidFileFormatError(
                    message=f"Valor não numérico ou potencialmente malicioso detectado na coluna numérica '{col}'.",
                    details={"file_name": file_label, "column": col},
                )
        elif col in _BOOLEAN_COLUMNS:
            if not lowered.isin(_ALLOWED_BOOL_TOKENS).all():
                raise InvalidFileFormatError(
                    message=f"Valor inválido detectado na coluna booleana '{col}'.",
                    details={"file_name": file_label, "column": col},
                )


def inspect_uploaded_csv_bytes(
    content: bytes,
    filename: str | None,
    content_type: str | None = None,
    max_bytes: int = 10 * 1024 * 1024,
    max_rows: int = 50_000,
    max_columns: int = 50,
    *,
    truncate_excess: bool = False,
) -> tuple[pd.DataFrame, bool, bool]:
    """Valida extensão, assinatura binária, tamanho, UTF-8, schema e injecções antes de gravar no disco.

    Quando ``truncate_excess=True``, arquivos CSV válidos que excedam ``max_bytes`` ou ``max_rows``
    são cortados de forma segura (na fronteira da última linha completa) em vez de rejeitados.
    """
    safe_name = (filename or "").strip()
    if not safe_name or ".." in safe_name or "/" in safe_name or "\\" in safe_name:
        raise InvalidFileFormatError(
            message="Nome de arquivo inválido para upload.",
            details={"file_name": safe_name},
        )
    if not safe_name.lower().endswith(".csv"):
        raise InvalidFileFormatError(
            message="Apenas arquivos com extensão '.csv' são permitidos.",
            details={"file_name": safe_name},
        )

    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    if normalized_mime not in _ALLOWED_CSV_MIME_TYPES:
        raise InvalidFileFormatError(
            message=f"Tipo MIME não permitido para upload: '{normalized_mime}'.",
            details={"file_name": safe_name, "content_type": normalized_mime},
        )

    if not content:
        raise InvalidFileFormatError(
            message="O arquivo CSV enviado está vazio.",
            details={"file_name": safe_name},
        )

    head_lower = content[:64].lstrip().lower()
    for magic in _FORBIDDEN_MAGIC_PREFIXES:
        if head_lower.startswith(magic):
            raise InvalidFileFormatError(
                message="Arquivo rejeitado: assinatura binária ou de script malicioso incompatível com CSV.",
                details={"file_name": safe_name},
            )

    truncated_by_bytes = False
    if len(content) > max_bytes:
        if not truncate_excess:
            raise InvalidFileFormatError(
                message=f"Arquivo excede o limite máximo permitido de {max(1, max_bytes // (1024 * 1024))} MB.",
                details={"file_name": safe_name, "size_bytes": len(content), "max_bytes": max_bytes},
            )
        sliced = content[:max_bytes]
        last_nl = sliced.rfind(b"\n")
        if last_nl <= 0:
            raise InvalidFileFormatError(
                message="Arquivo excede o limite de tamanho sem quebras de linha válidas para corte seguro.",
                details={"file_name": safe_name, "max_bytes": max_bytes},
            )
        content = sliced[:last_nl]
        truncated_by_bytes = True

    if b"\x00" in content:
        raise InvalidFileFormatError(
            message="Arquivo rejeitado: contém bytes nulos binários incompatíveis com CSV UTF-8.",
            details={"file_name": safe_name},
        )

    try:
        decoded_text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidFileFormatError(
            message="O arquivo enviado deve estar codificado estritamente em UTF-8.",
            details={"file_name": safe_name, "reason": str(exc)},
        ) from exc

    # Pré-checagem leve do cabeçalho ANTES do Pandas para barrar "column bombs" e colunas faltantes em O(1) RAM
    try:
        header = next(csv.reader(io.StringIO(decoded_text)), [])
    except csv.Error as exc:
        raise InvalidFileFormatError(
            message=f"Cabeçalho CSV malformado em '{safe_name}'.",
            details={"file_name": safe_name, "reason": str(exc)},
        ) from exc

    if not header:
        raise InvalidFileFormatError(
            message="O arquivo csv não há registros(arquivo vazio)!",
            details={"file_name": safe_name},
        )
    if len(header) > max_columns:
        raise InvalidFileFormatError(
            message=f"O arquivo CSV excede o limite máximo permitido de {max_columns} colunas.",
            details={"file_name": safe_name, "columns": len(header), "max_columns": max_columns},
        )
    if len(set(header)) != len(header):
        raise InvalidFileFormatError(
            message="O arquivo CSV contém colunas duplicadas no cabeçalho.",
            details={"file_name": safe_name},
        )
    missing_cols = [col for col in REQUIRED_ORDER_COLUMNS if col not in header]
    if missing_cols:
        raise InvalidFileFormatError(
            message=f"As seguintes colunas estão faltando: {missing_cols}",
            details={"file_name": safe_name, "missing_columns": missing_cols},
        )

    try:
        df = pd.read_csv(
            io.StringIO(decoded_text),
            usecols=list(REQUIRED_ORDER_COLUMNS),
            nrows=max_rows + 1,
        )
    except Exception as exc:
        raise InvalidFileFormatError(
            message=f"Não foi possível interpretar o conteúdo como CSV válido: '{safe_name}'.",
            details={"file_name": safe_name, "reason": str(exc)},
        ) from exc

    _validate_orders_dataframe_structure(df, safe_name)
    truncated_by_rows = False
    if len(df) > max_rows:
        if not truncate_excess:
            raise InvalidFileFormatError(
                message=f"O dataset excede o limite máximo de {max_rows} registros permitido neste ambiente.",
                details={"file_name": safe_name, "rows": len(df), "max_rows": max_rows},
            )
        df = df.iloc[:max_rows].copy()
        truncated_by_rows = True

    _check_csv_injection_and_scripts(df, safe_name)
    return df, truncated_by_bytes, truncated_by_rows


def validate_uploaded_csv_bytes(
    content: bytes,
    filename: str | None,
    content_type: str | None = None,
    max_bytes: int = 10 * 1024 * 1024,
    max_rows: int = 50_000,
    max_columns: int = 50,
) -> pd.DataFrame:
    """Valida estritamente bytes CSV enviados (sem truncamento)."""
    df, _, _ = inspect_uploaded_csv_bytes(
        content=content,
        filename=filename,
        content_type=content_type,
        max_bytes=max_bytes,
        max_rows=max_rows,
        max_columns=max_columns,
        truncate_excess=False,
    )
    return df


def load_orders_csv(file_path: Path | str) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise InvalidFileFormatError(
            message="O path do arquivo não existe!",
            details={"file_name": path.name},
        )
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except Exception as e:
        raise InvalidFileFormatError(
            message=f"Não foi possível ler o arquivo CSV '{path.name}'.",
            details={"file_name": path.name, "reason": str(e)},
        ) from e

    return _validate_orders_dataframe_structure(df, path.name)