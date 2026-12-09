from pathlib import Path

import numpy as np
import pandas as pd

from ai_ops_copilot.domain.orders import (
    DEFAULT_LATE_TOLERANCE_MINUTES,
    REQUIRED_ORDER_COLUMNS,
)

_CATEGORY_MAP = {
    "Meal": "meal",
    "Snack": "snack",
    "Buffet": "buffet",
    "Drinks": "drinks",
}

_CATEGORY_BASE_VALUE = {
    "meal": 82.0,
    "snack": 42.0,
    "buffet": 135.0,
    "drinks": 28.0,
}

_CATEGORY_EST_PREP = {
    "meal": 15,
    "snack": 10,
    "buffet": 18,
    "drinks": 8,
}

_VEHICLE_MAP = {
    "motorcycle": "motorcycle",
    "scooter": "scooter",
    "electric_scooter": "electric_scooter",
    "bicycle": "bicycle",
}

_WEATHER_MAP = {
    "sunny": "sunny",
    "cloudy": "cloudy",
    "windy": "windy",
    "fog": "fog",
    "stormy": "stormy",
    "sandstorms": "sandstorms",
}


def _haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def adapt_food_delivery_dataset(
    input_path: Path | str = "data/samples/food-delivery-dataset/train.csv",
    output_path: Path | str = "data/samples/food_delivery_adapted.csv",
    late_tolerance_minutes: int = DEFAULT_LATE_TOLERANCE_MINUTES,
    random_seed: int = 42,
) -> Path:
    """Converte o dataset real do Kaggle (45k pedidos) para o schema oficial de 10 colunas."""
    raw = pd.read_csv(input_path, encoding="utf-8")

    # Limpa espaços extras e strings 'NaN'
    for col in raw.select_dtypes(exclude="number").columns:
        raw[col] = raw[col].astype(str).str.strip()
    raw = raw.replace({"NaN": np.nan, "nan": np.nan, "": np.nan})

    # Remove linhas sem horários/data/clima/veículo válidos
    raw["weather_clean"] = (
        raw["Weatherconditions"]
        .astype(str)
        .str.replace(r"^conditions\s+", "", regex=True, case=False)
        .str.strip()
        .str.lower()
        .map(_WEATHER_MAP)
    )
    raw["vehicle_clean"] = (
        raw["Type_of_vehicle"].astype(str).str.strip().str.lower().map(_VEHICLE_MAP)
    )
    raw = raw.dropna(
        subset=[
            "ID",
            "Order_Date",
            "Time_Orderd",
            "Time_Order_picked",
            "Time_taken(min)",
            "weather_clean",
            "vehicle_clean",
        ]
    ).copy()

    order_date = pd.to_datetime(raw["Order_Date"], format="%d-%m-%Y", errors="coerce")
    t_ordered = pd.to_timedelta(raw["Time_Orderd"], errors="coerce")
    t_picked = pd.to_timedelta(raw["Time_Order_picked"], errors="coerce")

    valid_dt_mask = order_date.notna() & t_ordered.notna() & t_picked.notna()
    raw = raw.loc[valid_dt_mask].copy()
    order_date = order_date.loc[valid_dt_mask]
    t_ordered = t_ordered.loc[valid_dt_mask]
    t_picked = t_picked.loc[valid_dt_mask]

    order_dt = order_date + t_ordered
    picked_dt = order_date + t_picked
    picked_dt = picked_dt.where(t_picked >= t_ordered, picked_dt + pd.Timedelta(days=1))

    actual_prep = ((picked_dt - order_dt).dt.total_seconds() / 60.0).round().astype(int).clip(1, 180)
    actual_delivery = (
        raw["Time_taken(min)"].str.extract(r"(\d+)")[0].astype(int).clip(1, 360)
    )

    rest_lat = raw["Restaurant_latitude"].abs().to_numpy(dtype=float)
    rest_lon = raw["Restaurant_longitude"].abs().to_numpy(dtype=float)
    deliv_lat = raw["Delivery_location_latitude"].abs().to_numpy(dtype=float)
    deliv_lon = raw["Delivery_location_longitude"].abs().to_numpy(dtype=float)

    dist_km = np.clip(_haversine_km(rest_lat, rest_lon, deliv_lat, deliv_lon), 0.5, 30.0)

    # Centroide geográfico (mediana de lat/lon) por cidade extraída do código Delivery_person_ID
    city_code = raw["Delivery_person_ID"].str.extract(r"^([A-Z]+?)RES")[0].fillna("GLOBAL")
    geo_df = pd.DataFrame(
        {
            "city": city_code.to_numpy(),
            "lat": np.where(deliv_lat > 1.0, deliv_lat, np.nan),
            "lon": np.where(deliv_lon > 1.0, deliv_lon, np.nan),
        }
    )
    center_lat = (
        geo_df.groupby("city")["lat"]
        .transform("median")
        .fillna(float(np.nanmedian(geo_df["lat"])))
        .to_numpy(dtype=float)
    )
    center_lon = (
        geo_df.groupby("city")["lon"]
        .transform("median")
        .fillna(float(np.nanmedian(geo_df["lon"])))
        .to_numpy(dtype=float)
    )

    dlat_center = deliv_lat - center_lat
    dlon_center = deliv_lon - center_lon
    dist_from_center = _haversine_km(center_lat, center_lon, deliv_lat, deliv_lon)
    geo_df["dist_center"] = dist_from_center
    central_radius = (
        geo_df.groupby("city")["dist_center"]
        .transform(lambda s: min(float(s.quantile(0.20)), 5.0))
        .to_numpy(dtype=float)
    )

    regions = np.where(
        (dist_from_center <= central_radius) | (deliv_lat <= 1.0) | (deliv_lon <= 1.0),
        "central",
        np.where(
            np.abs(dlat_center) >= np.abs(dlon_center),
            np.where(dlat_center >= 0, "north", "south"),
            np.where(dlon_center >= 0, "east", "west"),
        ),
    )

    categories = raw["Type_of_order"].map(_CATEGORY_MAP).fillna("meal")
    vehicles = raw["vehicle_clean"].to_numpy()
    weathers = raw["weather_clean"].to_numpy()

    rng = np.random.default_rng(random_seed)
    base_val = categories.map(_CATEGORY_BASE_VALUE).to_numpy(dtype=float)
    order_value = np.round(np.clip(base_val + rng.normal(0.0, 12.0, size=len(raw)), 10.0, 500.0), 2)

    est_prep = categories.map(_CATEGORY_EST_PREP).astype(int)
    est_delivery = np.clip(np.round(12.0 + dist_km * 1.1), 10, 60).astype(int)

    is_late = (actual_prep + actual_delivery) > (est_prep + est_delivery + late_tolerance_minutes)

    adapted = pd.DataFrame(
        {
            "order_id": raw["ID"].drop_duplicates(),
            "created_at": order_dt.dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "region": regions,
            "order_category": categories.to_numpy(),
            "vehicle_type": vehicles,
            "weather_condition": weathers,
            "order_value": order_value,
            "estimated_prep_minutes": est_prep.to_numpy(),
            "estimated_delivery_minutes": est_delivery,
            "actual_prep_minutes": actual_prep.to_numpy(),
            "actual_delivery_minutes": actual_delivery.to_numpy(),
            "is_late": is_late.to_numpy(dtype=bool),
        }
    )
    adapted = adapted.dropna(subset=["order_id"])[list(REQUIRED_ORDER_COLUMNS)]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    adapted.to_csv(out, index=False, encoding="utf-8")
    return out


if __name__ == "__main__":
    out_file = adapt_food_delivery_dataset()
    print(f"Arquivo adaptado gerado em: {out_file}")
