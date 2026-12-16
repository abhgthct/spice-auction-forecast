"""Zero-key external data sources for the Small Cardamom dashboard."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import html
from io import StringIO
import json
import logging
import os
import re
import tempfile
from threading import Lock
from time import monotonic, sleep
from pathlib import Path
from typing import List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests


YOUTUBE_STREAMS_URL = (
    "https://www.youtube.com/@spicesboardindia-marketing4818/streams"
)
SPICES_BOARD_URLS = [
    "https://www.indianspices.com/marketing/price/domestic/daily-price.html",
    "https://www.indianspices.com/marketing/price/domestic/daily-price-small.html",
]
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SEASONAL_FORECAST_URL = "https://seasonal-api.open-meteo.com/v1/seasonal"
TIMEZONE = "Asia/Kolkata"
INTRADAY_CACHE_TTL_SECONDS = 60
SPICES_BOARD_TIMEOUT_SECONDS = 15
SPICES_BOARD_ATTEMPTS = 2
PROJECT_ROOT = Path(__file__).resolve().parent
INTRADAY_CACHE_PATH = PROJECT_ROOT / "data" / "latest_intraday_cache.json"
_INTRADAY_CACHE_LOCK = Lock()
_INTRADAY_CACHE = {}
_INTRADAY_CACHE_GENERATION = 0
_LOGGER = logging.getLogger(__name__)
AUCTION_COLUMNS = [
    "Date",
    "Auctioneer",
    "No_of_Lots",
    "Qty_Arrived_Kg",
    "Qty_Sold_Kg",
    "Max_Price",
    "Min_Price",
    "Avg_Price",
]

WEATHER_LOCATIONS = {
    "Puttady / Idukki": {
        "latitude": 9.7364,
        "longitude": 77.1204,
    },
    "Bodinayakanur": {
        "latitude": 10.01171,
        "longitude": 77.34976,
    },
}

NEWS_FEEDS = [
    (
        "The Hindu BusinessLine — Agri Business",
        "https://www.thehindubusinessline.com/economy/agri-business/feeder/default.rss",
    ),
    (
        "The Hindu — Agri Business",
        "https://www.thehindu.com/business/agri-business/feeder/default.rss",
    ),
    (
        "The Hindu BusinessLine — Commodities",
        "https://www.thehindubusinessline.com/markets/commodities/feeder/default.rss",
    ),
]

CARDAMOM_PATTERN = re.compile(r"\b(?:cardamom(?:s)?|elaichi|elakkai)\b", re.I)
LOCAL_NEWS_PATTERN = re.compile(
    r"\b(?:india|indian|kerala|idukki|puttady|bodinayakanur|"
    r"spices board|e-auctions?|auctions?|auctioneer)\b",
    re.I,
)
INTERNATIONAL_NEWS_PATTERN = re.compile(
    r"\b(?:guatemala|sri lanka|indonesia|vietnam|global|international|"
    r"worldwide|exports?|imports?|trade|supply)\b",
    re.I,
)

WEATHER_CODE_LABELS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


@dataclass(frozen=True)
class StreamVideo:
    video_id: str
    title: str
    is_live: bool
    published: str

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


@dataclass(frozen=True)
class StreamResult:
    video: Optional[StreamVideo]
    message: Optional[str]


def normalize_auction_table(table: pd.DataFrame) -> pd.DataFrame:
    """Normalizes Spices Board auction tables to their eight source columns."""
    normalized = table.copy()
    if normalized.empty:
        return pd.DataFrame(columns=AUCTION_COLUMNS)

    first_row = " ".join(normalized.iloc[0].astype(str).values)
    if re.search(r"Date of Auction|Auctioneer", first_row, re.I):
        normalized.columns = normalized.iloc[0].astype(str).str.strip()
        normalized = normalized.iloc[1:].reset_index(drop=True)
    else:
        normalized.columns = [str(column).strip() for column in normalized.columns]

    first_column = str(normalized.columns[0]).lower()
    if (
        "sno" in first_column
        or "s.no" in first_column
        or normalized.shape[1] >= 9
    ):
        normalized = normalized.iloc[:, 1:]
    normalized = normalized.iloc[:, :8].copy()
    if normalized.shape[1] != len(AUCTION_COLUMNS):
        raise ValueError("Spices Board auction table has an unexpected shape.")
    normalized.columns = AUCTION_COLUMNS
    normalized["Date"] = pd.to_datetime(
        normalized["Date"], format="mixed", dayfirst=True, errors="coerce"
    )
    normalized["Auctioneer"] = normalized["Auctioneer"].astype(str).str.strip()

    numeric_columns = AUCTION_COLUMNS[2:]
    for column in numeric_columns:
        normalized[column] = pd.to_numeric(
            normalized[column]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip(),
            errors="coerce",
        )
    for column in ("Max_Price", "Min_Price", "Avg_Price"):
        normalized.loc[normalized[column] <= 0, column] = np.nan
    normalized["Qty_Sold_Kg"] = np.minimum(
        normalized["Qty_Sold_Kg"], normalized["Qty_Arrived_Kg"]
    )
    normalized = normalized.dropna(
        subset=["Date", "Auctioneer", "Avg_Price"]
    ).copy()
    normalized["Date"] = normalized["Date"].dt.strftime("%Y-%m-%d")
    return normalized.reset_index(drop=True)


def fetch_live_spices_board() -> pd.DataFrame:
    """Fetches current Small Cardamom auction rows without writing local files."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.indianspices.com/",
    }
    last_error = None
    for url in SPICES_BOARD_URLS:
        for attempt in range(SPICES_BOARD_ATTEMPTS):
            try:
                response = requests.get(
                    url,
                    headers=headers,
                    timeout=SPICES_BOARD_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                tables = pd.read_html(StringIO(response.text))
                for table in tables:
                    flat_text = " ".join(
                        [str(column) for column in table.columns]
                        + [
                            str(value)
                            for value in table.to_numpy().flatten()
                        ]
                    )
                    is_small_cardamom = (
                        "daily-price-small.html" in url
                        or re.search(r"small\s+cardamom", flat_text, re.I)
                    )
                    if (
                        is_small_cardamom
                        and not re.search(r"large\s+cardamom", flat_text, re.I)
                        and re.search(r"Auctioneer", flat_text, re.I)
                        and re.search(r"Avg\.?\s*Price", flat_text, re.I)
                        and not table.empty
                    ):
                        parsed = normalize_auction_table(table)
                        if not parsed.empty:
                            return parsed
                last_error = ValueError(
                    f"No Small Cardamom auction table found at {url}"
                )
            except (requests.RequestException, ValueError, TypeError) as exc:
                last_error = exc

            if attempt + 1 < SPICES_BOARD_ATTEMPTS:
                sleep(0.5 * (attempt + 1))
    raise RuntimeError(
        f"Could not parse live Small Cardamom auction rows: {last_error}"
    )


def aggregate_daily_vwap(raw_rows: pd.DataFrame) -> pd.DataFrame:
    """Aggregates auctioneer rows to daily, sold-volume-weighted prices."""
    if raw_rows.empty:
        return pd.DataFrame(
            columns=[
                "Date",
                "Auction_Count",
                "Total_Lots",
                "Qty_Arrived",
                "Qty_Sold",
                "Max_Price",
                "Min_Price",
                "Price",
            ]
        )
    rows = raw_rows.copy()
    rows["Date"] = pd.to_datetime(rows["Date"], errors="coerce").dt.normalize()
    rows = rows.dropna(subset=["Date", "Avg_Price"]).copy()
    rows["Trade_Value"] = (
        pd.to_numeric(rows["Avg_Price"], errors="coerce")
        * pd.to_numeric(rows["Qty_Sold_Kg"], errors="coerce").fillna(0)
    )
    daily = (
        rows.groupby("Date", sort=True)
        .agg(
            Auction_Count=("Auctioneer", "count"),
            Total_Lots=("No_of_Lots", "sum"),
            Qty_Arrived=("Qty_Arrived_Kg", "sum"),
            Qty_Sold=("Qty_Sold_Kg", "sum"),
            Total_Value=("Trade_Value", "sum"),
            Max_Price=("Max_Price", "max"),
            Min_Price=("Min_Price", "min"),
            Simple_Avg=("Avg_Price", "mean"),
        )
        .sort_index()
    )
    daily["Price"] = np.where(
        daily["Qty_Sold"] > 0,
        daily["Total_Value"] / daily["Qty_Sold"],
        daily["Simple_Avg"],
    )
    daily["Max_Price"] = daily["Max_Price"].ffill()
    daily["Min_Price"] = daily["Min_Price"].ffill()
    daily = daily.drop(columns=["Total_Value", "Simple_Avg"]).reset_index()
    daily["Date"] = daily["Date"].dt.strftime("%Y-%m-%d")
    return daily


def aggregate_intraday_auction_price(raw_rows: pd.DataFrame) -> dict:
    """Returns the latest auction date's running sold-volume-weighted price."""
    daily = aggregate_daily_vwap(raw_rows)
    if daily.empty:
        raise ValueError("No usable Spices Board auction rows were returned.")
    latest = daily.iloc[-1]
    row = latest.to_dict()
    row["Date"] = pd.to_datetime(row["Date"]).strftime("%Y-%m-%d")
    for key, value in row.items():
        if pd.isna(value):
            row[key] = None
        elif isinstance(value, np.generic):
            row[key] = value.item()
    return {
        "date": row["Date"],
        "price": float(row["Price"]),
        "provenance": "Spices Board live auction rows · running VWAP",
        "row": row,
    }


def _copy_intraday_snapshot(snapshot: dict) -> dict:
    copied = dict(snapshot)
    copied["row"] = dict(snapshot["row"])
    return copied


def _validated_intraday_snapshot(value: object) -> Optional[dict]:
    if not isinstance(value, dict):
        return None
    row = value.get("row")
    if not isinstance(row, dict):
        return None
    try:
        price = float(value["price"])
        date = pd.to_datetime(value["date"], errors="raise").strftime("%Y-%m-%d")
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(price) or price <= 0:
        return None
    if "Price" not in row:
        return None
    normalized_row = dict(row)
    normalized_row["Date"] = date
    normalized_row["Price"] = price
    return {
        "date": date,
        "price": price,
        "provenance": str(
            value.get(
                "provenance",
                "Spices Board live auction rows · running VWAP",
            )
        ),
        "row": normalized_row,
    }


def load_cached_intraday_auction_price() -> Optional[dict]:
    """Loads the last successfully persisted live price, if it is valid."""
    try:
        with INTRADAY_CACHE_PATH.open("r", encoding="utf-8") as cache_file:
            cached = json.load(cache_file)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        _LOGGER.warning("Could not read intraday price cache: %s", exc)
        return None

    snapshot = _validated_intraday_snapshot(cached)
    if snapshot is None:
        _LOGGER.warning(
            "Ignoring invalid intraday price cache at %s",
            INTRADAY_CACHE_PATH,
        )
        return None
    return snapshot


def clear_intraday_auction_price_cache() -> None:
    """Clears only the in-memory cache; the disk snapshot remains as fallback."""
    global _INTRADAY_CACHE_GENERATION
    with _INTRADAY_CACHE_LOCK:
        _INTRADAY_CACHE.clear()
        _INTRADAY_CACHE_GENERATION += 1


def _persist_intraday_snapshot(snapshot: dict) -> None:
    cache_path = INTRADAY_CACHE_PATH
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f"{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as cache_file:
            temporary_path = Path(cache_file.name)
            json.dump(snapshot, cache_file, ensure_ascii=False)
        os.replace(temporary_path, cache_path)
    except OSError:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
        raise


def _remember_intraday_snapshot(
    cache_key: Optional[int],
    snapshot: dict,
    generation: int,
) -> None:
    with _INTRADAY_CACHE_LOCK:
        if generation != _INTRADAY_CACHE_GENERATION:
            return
        now = monotonic()
        expired = [
            key
            for key, (expires_at, _) in _INTRADAY_CACHE.items()
            if now >= expires_at
        ]
        for key in expired:
            del _INTRADAY_CACHE[key]
        _INTRADAY_CACHE[cache_key] = (
            now + INTRADAY_CACHE_TTL_SECONDS,
            _copy_intraday_snapshot(snapshot),
        )


def fetch_intraday_auction_price(
    data_mtime_ns: Optional[int] = None,
    force_refresh: bool = False,
) -> dict:
    """Fetches, briefly caches, and persists the latest running auction VWAP."""
    cache_key = data_mtime_ns
    with _INTRADAY_CACHE_LOCK:
        generation = _INTRADAY_CACHE_GENERATION
        cached = _INTRADAY_CACHE.get(cache_key)
        if (
            not force_refresh
            and cached is not None
            and monotonic() < cached[0]
        ):
            return _copy_intraday_snapshot(cached[1])
        _INTRADAY_CACHE.pop(cache_key, None)

    persisted_snapshot = load_cached_intraday_auction_price()
    try:
        snapshot = aggregate_intraday_auction_price(fetch_live_spices_board())
    except (requests.RequestException, RuntimeError, ValueError) as exc:
        if persisted_snapshot is None:
            raise
        _LOGGER.warning(
            "Live Spices Board fetch failed; using persisted price %s: %s",
            persisted_snapshot["date"],
            exc,
        )
        _remember_intraday_snapshot(cache_key, persisted_snapshot, generation)
        result = _copy_intraday_snapshot(persisted_snapshot)
        result["stale_fallback"] = True
        result["fetch_error"] = str(exc)
        return result

    if persisted_snapshot is not None and pd.to_datetime(
        persisted_snapshot["date"]
    ) > pd.to_datetime(snapshot["date"]):
        older_live_date = snapshot["date"]
        _LOGGER.warning(
            "Ignoring older live price dated %s; retaining saved price dated %s",
            older_live_date,
            persisted_snapshot["date"],
        )
        snapshot = _copy_intraday_snapshot(persisted_snapshot)
        snapshot["stale_fallback"] = True
        snapshot["fetch_error"] = (
            f"Live data was dated {older_live_date}"
        )
    else:
        with _INTRADAY_CACHE_LOCK:
            if generation == _INTRADAY_CACHE_GENERATION:
                try:
                    _persist_intraday_snapshot(snapshot)
                except OSError as exc:
                    _LOGGER.warning("Could not persist live auction price: %s", exc)

    _remember_intraday_snapshot(cache_key, snapshot, generation)
    return _copy_intraday_snapshot(snapshot)


def _extract_initial_data(page_html: str) -> Optional[dict]:
    marker = re.compile(r"(?:var\s+)?ytInitialData\s*=\s*", re.IGNORECASE)
    decoder = json.JSONDecoder()
    for match in marker.finditer(page_html):
        start = match.end()
        try:
            data, _ = decoder.raw_decode(page_html, start)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _walk_renderers(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                key in {"videoRenderer", "gridVideoRenderer"}
                and isinstance(item, dict)
            ):
                yield item
            elif (
                key == "lockupViewModel"
                and isinstance(item, dict)
                and isinstance(item.get("contentId"), str)
            ):
                yield item
            else:
                yield from _walk_renderers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_renderers(item)


def _get_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if "simpleText" in value:
            return str(value["simpleText"])
        if "content" in value:
            return _get_text(value["content"])
        runs = value.get("runs")
        if isinstance(runs, list):
            return "".join(str(run.get("text", "")) for run in runs)
    return ""


def _stream_state(renderer: dict) -> Tuple[bool, bool]:
    is_live = False
    is_upcoming = False

    for badge in renderer.get("badges", []):
        if not isinstance(badge, dict):
            continue
        for details in badge.values():
            if not isinstance(details, dict):
                continue
            style = str(details.get("style", "")).upper()
            label = _get_text(details.get("label", "")).upper()
            is_live = is_live or "LIVE_NOW" in style or label == "LIVE"
            is_upcoming = is_upcoming or "UPCOMING" in style or label == "UPCOMING"

    for overlay in renderer.get("thumbnailOverlays", []):
        if not isinstance(overlay, dict):
            continue
        for key, details in overlay.items():
            if key == "thumbnailOverlayNowPlayingRenderer":
                is_live = True
            elif key == "thumbnailOverlayTimeStatusRenderer":
                if isinstance(details, dict):
                    style = str(details.get("style", "")).upper()
                    is_live = is_live or style == "LIVE"
                    is_upcoming = is_upcoming or "UPCOMING" in style

    return is_live, is_upcoming


def _lockup_stream_state(renderer: dict) -> Tuple[bool, bool]:
    is_live = False
    is_upcoming = False
    overlays = (
        renderer.get("contentImage", {})
        .get("thumbnailViewModel", {})
        .get("overlays", [])
    )
    for overlay in overlays:
        badges = (
            overlay.get("thumbnailBottomOverlayViewModel", {}).get("badges", [])
        )
        for badge in badges:
            details = badge.get("thumbnailBadgeViewModel", {})
            text = str(details.get("text", "")).upper()
            style = str(details.get("badgeStyle", "")).upper()
            is_upcoming = is_upcoming or "UPCOMING" in text or "UPCOMING" in style
            is_live = is_live or (
                not is_upcoming
                and (
                    text in {"LIVE", "LIVE NOW"}
                    or ("LIVE" in style and "UPCOMING" not in style)
                )
            )
    return is_live, is_upcoming


def _lockup_published(renderer: dict) -> str:
    metadata = renderer.get("metadata", {}).get("lockupMetadataViewModel", {})
    rows = (
        metadata.get("metadata", {})
        .get("contentMetadataViewModel", {})
        .get("metadataRows", [])
    )
    for row in rows:
        for part in row.get("metadataParts", []):
            text = _get_text(part.get("text", ""))
            is_view_count = re.fullmatch(r"\d+(?:\.\d+)?[KMB]?", text, re.I)
            if (
                text
                and not is_view_count
                and not re.search(r"\b(?:views?|watching)\b", text, re.I)
            ):
                return text
    return ""


def parse_youtube_streams(page_html: str) -> StreamResult:
    initial_data = _extract_initial_data(page_html)
    if initial_data is None:
        return StreamResult(
            None,
            "YouTube did not provide readable stream data; it may be blocking the request or its page markup changed.",
        )

    candidates = []
    seen_ids = set()
    for renderer in _walk_renderers(initial_data):
        is_lockup = isinstance(renderer.get("contentId"), str)
        video_id = renderer.get("contentId") if is_lockup else renderer.get("videoId")
        if (
            not isinstance(video_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id)
            or video_id in seen_ids
        ):
            continue
        seen_ids.add(video_id)
        if is_lockup:
            is_live, is_upcoming = _lockup_stream_state(renderer)
            metadata = renderer.get("metadata", {}).get("lockupMetadataViewModel", {})
            title = _get_text(metadata.get("title", {}).get("content"))
            published = _lockup_published(renderer)
        else:
            is_live, is_upcoming = _stream_state(renderer)
            title = _get_text(renderer.get("title"))
            published = _get_text(renderer.get("publishedTimeText"))
        title = title or "Spices Board India stream"
        candidates.append(
            (StreamVideo(video_id, title, is_live, published), is_upcoming)
        )

    live_video = next(
        (video for video, upcoming in candidates if video.is_live and not upcoming),
        None,
    )
    if live_video is not None:
        return StreamResult(live_video, None)

    archived_video = next(
        (video for video, upcoming in candidates if not upcoming),
        None,
    )
    if archived_video is not None:
        return StreamResult(archived_video, None)

    return StreamResult(
        None,
        "No active or archived streams were found on the channel's Streams page.",
    )


def fetch_youtube_stream() -> StreamResult:
    try:
        response = requests.get(
            YOUTUBE_STREAMS_URL,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/124.0 Safari/537.36"
                )
            },
            timeout=5,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        return StreamResult(None, f"YouTube stream is unavailable: {exc}")

    return parse_youtube_streams(response.text)


def _weather_location(location_name: str) -> dict:
    try:
        return WEATHER_LOCATIONS[location_name]
    except KeyError as exc:
        raise ValueError(f"Unknown weather location: {location_name}") from exc


def weather_description(code) -> str:
    if code is None:
        return "Unknown"
    try:
        return WEATHER_CODE_LABELS.get(int(code), "Unknown conditions")
    except (TypeError, ValueError):
        return "Unknown conditions"


def _get_open_meteo_json(url: str, params: dict) -> dict:
    response = requests.get(
        url,
        params=params,
        headers={"User-Agent": "SmallCardamomForecast/1.0"},
        timeout=6,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("error"):
        reason = payload.get("reason", "Invalid response") if isinstance(payload, dict) else "Invalid response"
        raise RuntimeError(f"Open-Meteo returned an error: {reason}")
    return payload


def fetch_weather_forecast(location_name: str) -> dict:
    location = _weather_location(location_name)
    payload = _get_open_meteo_json(
        WEATHER_FORECAST_URL,
        {
            **location,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,weather_code,wind_speed_10m"
            ),
            "hourly": "temperature_2m,precipitation_probability,precipitation",
            "daily": (
                "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                "precipitation_probability_max"
            ),
            "forecast_days": 7,
            "timezone": TIMEZONE,
        },
    )
    if not payload.get("current") or not payload.get("daily"):
        raise ValueError("Open-Meteo response is missing current or daily weather.")
    return payload


def fetch_seasonal_outlook(location_name: str) -> dict:
    location = _weather_location(location_name)
    payload = _get_open_meteo_json(
        SEASONAL_FORECAST_URL,
        {
            **location,
            "daily": "temperature_2m_mean,precipitation_sum",
            "timezone": TIMEZONE,
        },
    )
    daily = payload.get("daily") or {}
    dates = daily.get("time") or []
    temperatures = daily.get("temperature_2m_mean") or []
    precipitation = daily.get("precipitation_sum") or []
    if not dates or not temperatures or not precipitation:
        raise ValueError("Open-Meteo seasonal response contains no daily outlook.")

    monthly_values = defaultdict(lambda: {"temperatures": [], "precipitation": []})
    for day, temperature, rain in zip(dates, temperatures, precipitation):
        if temperature is None and rain is None:
            continue
        month = datetime.strptime(day, "%Y-%m-%d").strftime("%Y-%m")
        if temperature is not None:
            monthly_values[month]["temperatures"].append(float(temperature))
        if rain is not None:
            monthly_values[month]["precipitation"].append(float(rain))

    monthly = []
    for month, values in sorted(monthly_values.items()):
        parsed_month = datetime.strptime(month, "%Y-%m")
        temps = values["temperatures"]
        rain_values = values["precipitation"]
        monthly.append(
            {
                "month": parsed_month.strftime("%b %Y"),
                "temperature_mean": sum(temps) / len(temps) if temps else None,
                "precipitation_sum": sum(rain_values) if rain_values else None,
            }
        )
    if not monthly:
        raise ValueError("Open-Meteo seasonal outlook contains no usable values.")
    return {"monthly": monthly, "timezone": payload.get("timezone", TIMEZONE)}


def _xml_text(parent: ET.Element, tag: str) -> str:
    element = parent.find(tag)
    if element is None:
        return ""
    return "".join(element.itertext()).strip()


def _clean_summary(value: str) -> str:
    without_tags = re.sub(r"<[^>]+>", " ", html.unescape(value))
    return re.sub(r"\s+", " ", without_tags).strip()


def _published_datetime(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def is_cardamom_related(title: str, summary: str = "") -> bool:
    return bool(CARDAMOM_PATTERN.search(f"{title} {summary}"))


def classify_cardamom_news(
    title: str,
    summary: str = "",
    source: str = "",
) -> str:
    text = f"{title} {summary}"
    if INTERNATIONAL_NEWS_PATTERN.search(text):
        return "International / Trade"
    if LOCAL_NEWS_PATTERN.search(text) or "the hindu" in source.casefold():
        return "Local (India / Auctions)"
    return "International / Trade"


def fetch_agro_news(limit: int = 8) -> Tuple[List[dict], List[str]]:
    items = []
    errors = []
    seen_urls = set()
    for source_name, feed_url in NEWS_FEEDS:
        try:
            response = requests.get(
                feed_url,
                headers={
                    "User-Agent": "SmallCardamomForecast/1.0 (+RSS reader)"
                },
                timeout=5,
            )
            response.raise_for_status()
            root = ET.fromstring(response.content)
        except (requests.RequestException, ET.ParseError) as exc:
            errors.append(f"{source_name}: {exc}")
            continue

        for item in root.findall(".//item"):
            title = _xml_text(item, "title")
            summary = _clean_summary(_xml_text(item, "description"))
            if not is_cardamom_related(title, summary):
                continue
            url = _xml_text(item, "link")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            published = _published_datetime(_xml_text(item, "pubDate"))
            source = _xml_text(item, "source") or source_name
            items.append(
                {
                    "title": title,
                    "summary": summary,
                    "url": url,
                    "source": source,
                    "published_at": published,
                    "scope": classify_cardamom_news(
                        title, summary, source_name
                    ),
                    "feed": source_name,
                }
            )

    items.sort(
        key=lambda item: item["published_at"]
        or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return items[:limit], errors
