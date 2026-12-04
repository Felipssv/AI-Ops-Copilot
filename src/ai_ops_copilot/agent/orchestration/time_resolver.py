from calendar import monthrange
from datetime import datetime, timedelta
import re

from pydantic import BaseModel, Field


class ResolvedTimeRange(BaseModel):
    """Intervalo de datas e/ou horas extraído deterministicamente ([start_hour, end_hour) semiaberto)."""

    start_date: str | None = None
    end_date: str | None = None
    start_hour: int | None = Field(default=None, ge=0, le=23)
    end_hour: int | None = Field(default=None, ge=1, le=24)
    matched_expression: str | None = None

    @property
    def has_filter(self) -> bool:
        return any(
            v is not None
            for v in (self.start_date, self.end_date, self.start_hour, self.end_hour)
        )


_DATE_RANGE_BR_RE = re.compile(
    r"(\d{2}/\d{2}/\d{4})\s*(?:a|ate|até|e|-)\s*(\d{2}/\d{2}/\d{4})",
    re.IGNORECASE,
)
_DATE_RANGE_ISO_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})\s*(?:a|ate|até|e)\s*(\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_SINGLE_DATE_BR_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
_SINGLE_DATE_ISO_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

_HOUR_RANGE_RE = re.compile(
    r"(?:das|de|entre)\s+(\d{1,2})\s*(?:h|horas?|:00)?\s*(?:as|às|a|ate|até|e|-)\s*(\d{1,2})\s*(?:h|horas?|:00)?",
    re.IGNORECASE,
)
_SINGLE_HOUR_RE = re.compile(
    r"(?:(?:às|as|na\s+hora|hora)\s*(\d{1,2})(?:\s*(?:h|horas?|:00))?\b|\b(\d{1,2})\s*(?:h|horas|:00)\b)",
    re.IGNORECASE,
)


def resolve_time_expression(
    text: str,
    reference_dt: datetime | None = None,
) -> ResolvedTimeRange:
    """Resolve expressões temporais relativas, intervalos e datas/horas pontuais."""
    now = reference_dt or datetime.now()
    today = now.date()
    # Analisa apenas a pergunta principal antes de tags injetadas '[Continuação...'
    clean_text = text.split("[Continuação")[0].split("[Filtro")[0]
    lowered = " ".join(clean_text.strip().lower().split())

    start_date: str | None = None
    end_date: str | None = None
    start_hour: int | None = None
    end_hour: int | None = None
    matched: list[str] = []

    br_match = _DATE_RANGE_BR_RE.search(lowered)
    iso_match = _DATE_RANGE_ISO_RE.search(lowered)
    single_br = _SINGLE_DATE_BR_RE.search(lowered)
    single_iso = _SINGLE_DATE_ISO_RE.search(lowered)

    if br_match:
        d1 = datetime.strptime(br_match.group(1), "%d/%m/%Y").date()
        d2 = datetime.strptime(br_match.group(2), "%d/%m/%Y").date()
        start_date, end_date = min(d1, d2).isoformat(), max(d1, d2).isoformat()
        matched.append(br_match.group(0))
    elif iso_match:
        d1 = datetime.strptime(iso_match.group(1), "%Y-%m-%d").date()
        d2 = datetime.strptime(iso_match.group(2), "%Y-%m-%d").date()
        start_date, end_date = min(d1, d2).isoformat(), max(d1, d2).isoformat()
        matched.append(iso_match.group(0))
    elif single_br:
        d1 = datetime.strptime(single_br.group(1), "%d/%m/%Y").date()
        start_date = end_date = d1.isoformat()
        matched.append(single_br.group(0))
    elif single_iso:
        d1 = datetime.strptime(single_iso.group(1), "%Y-%m-%d").date()
        start_date = end_date = d1.isoformat()
        matched.append(single_iso.group(0))
    elif "anteontem" in lowered:
        target = today - timedelta(days=2)
        start_date = end_date = target.isoformat()
        matched.append("anteontem")
    elif "ontem" in lowered:
        target = today - timedelta(days=1)
        start_date = end_date = target.isoformat()
        matched.append("ontem")
    elif "hoje" in lowered:
        start_date = end_date = today.isoformat()
        matched.append("hoje")
    elif "semana passada" in lowered or "ultima semana" in lowered or "última semana" in lowered:
        start_of_this_week = today - timedelta(days=today.weekday())
        last_monday = start_of_this_week - timedelta(days=7)
        last_sunday = start_of_this_week - timedelta(days=1)
        start_date, end_date = last_monday.isoformat(), last_sunday.isoformat()
        matched.append("semana passada")
    elif any(
        kw in lowered
        for kw in ("mes passado", "mês passado", "ultimo mes", "último mês", "ultimo mês", "último mes")
    ):
        first_of_this_month = today.replace(day=1)
        last_day_prev_month = first_of_this_month - timedelta(days=1)
        first_day_prev_month = last_day_prev_month.replace(day=1)
        start_date = first_day_prev_month.isoformat()
        end_date = last_day_prev_month.replace(
            day=monthrange(last_day_prev_month.year, last_day_prev_month.month)[1]
        ).isoformat()
        matched.append("último mês")
    elif "ano passado" in lowered or "ultimo ano" in lowered or "último ano" in lowered:
        prev_year = today.year - 1
        start_date = f"{prev_year}-01-01"
        end_date = f"{prev_year}-12-31"
        matched.append("ano passado")

    hour_range_match = _HOUR_RANGE_RE.search(lowered)
    if hour_range_match:
        h1, h2 = int(hour_range_match.group(1)), int(hour_range_match.group(2))
        if h2 == 0 and 0 < h1 <= 23:
            h2 = 24
        if 0 <= h1 <= 23 and 0 <= h2 <= 24:
            low_h, high_h = min(h1, h2), max(h1, h2)
            if low_h == high_h and low_h < 24:
                high_h = low_h + 1
            if 0 <= low_h < high_h <= 24:
                start_hour, end_hour = low_h, high_h
                matched.append(hour_range_match.group(0))
    else:
        single_hour_match = _SINGLE_HOUR_RE.search(lowered)
        if single_hour_match:
            raw_h = single_hour_match.group(1) or single_hour_match.group(2)
            h_val = int(raw_h)
            if 0 <= h_val <= 23:
                start_hour = h_val
                end_hour = h_val + 1
                matched.append(single_hour_match.group(0).strip())

    return ResolvedTimeRange(
        start_date=start_date,
        end_date=end_date,
        start_hour=start_hour,
        end_hour=end_hour,
        matched_expression=", ".join(matched) if matched else None,
    )
