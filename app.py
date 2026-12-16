import sys
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Optional

import pandas as pd
import streamlit as st

# ==============================================================================
# 1. PROJECT ROOT & MODULE IMPORT SETUP
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import model_pipeline as mp  # noqa: E402
import live_sources as sources  # noqa: E402
from dashboard_charts import (  # noqa: E402
    build_forecast_figure,
    build_price_figure,
    build_terminal_distribution_figure,
    build_theme_css,
)

INDIA_TIMEZONE = timezone(timedelta(hours=5, minutes=30))


class _BackgroundSourceCache:
    def __init__(self):
        self._executor = ThreadPoolExecutor(
            max_workers=5,
            thread_name_prefix="cardamom-source",
        )
        self._entries = {}
        self._lock = Lock()

    def submit(self, key: str, fetch, ttl_seconds: float) -> Future:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                future, expires_at = entry
                if not future.done():
                    return future
                if expires_at is None:
                    expires_at = monotonic() + ttl_seconds
                    self._entries[key] = (future, expires_at)
                    return future
                if monotonic() < expires_at:
                    return future

            future = self._executor.submit(fetch)
            self._entries[key] = (future, None)
            return future

    def invalidate(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)


@st.cache_resource
def _background_source_cache() -> _BackgroundSourceCache:
    return _BackgroundSourceCache()


def _source_future(key: str, fetch, ttl_seconds: float) -> Future:
    return _background_source_cache().submit(key, fetch, ttl_seconds)


def _completed_result(future: Future):
    if not future.done():
        return None, None
    try:
        return future.result(), None
    except Exception as exc:
        return None, exc


class _SourcePendingError(RuntimeError):
    pass


def _background_result(key: str, fetch, ttl_seconds: float):
    future = _source_future(key, fetch, ttl_seconds)
    if not future.done():
        raise _SourcePendingError("Source request is still in progress.")
    result, error = _completed_result(future)
    if error:
        raise RuntimeError(str(error)) from error
    return result


st.set_page_config(
    page_title="Small Cardamom Auction Forecast",
    page_icon="🌿",
    layout="wide",
)


def _default_data_path() -> str:
    """Resolves default daily data relative to PROJECT_ROOT with XLS fallback."""
    return str(mp.resolve_data_path())


def _default_bundle_path() -> str:
    """Resolves default joblib bundle relative to PROJECT_ROOT."""
    return str(mp.resolve_bundle_path())


@st.cache_resource
def get_bundle(bundle_path: str, bundle_mtime_ns: int, device: str = "cpu"):
    """Caches the loaded BiGRU + LightGBM + scaler bundle across reruns."""
    _ = bundle_mtime_ns
    return mp.load_inference_bundle(bundle_path, device=device)


@st.cache_data(ttl=900)
def get_daily_series(data_path: str, data_mtime_ns: int) -> pd.DataFrame:
    """Caches cleaned daily VWAP data for 15 minutes."""
    _ = data_mtime_ns
    df = mp.load_and_clean_daily(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def _settled_price_snapshot(daily_df: pd.DataFrame) -> dict:
    if daily_df.empty:
        raise ValueError("The daily auction dataset contains no price rows.")
    latest = daily_df.sort_values("Date", kind="mergesort").iloc[-1]
    return {
        "date": pd.to_datetime(latest["Date"]).strftime("%Y-%m-%d"),
        "price": float(latest["Price"]),
        "provenance": "Settled daily VWAP",
    }


def _with_intraday_row(
    daily_df: pd.DataFrame,
    snapshot: dict,
) -> pd.DataFrame:
    forecast_df = daily_df.copy()
    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"]).dt.normalize()
    intraday_date = pd.to_datetime(snapshot["date"]).normalize()
    if forecast_df.empty or intraday_date < forecast_df["Date"].max():
        return forecast_df

    intraday_row = dict(snapshot["row"])
    intraday_row["Date"] = intraday_date
    forecast_df = forecast_df.loc[forecast_df["Date"] != intraday_date]
    forecast_df = pd.concat(
        [forecast_df, pd.DataFrame([intraday_row])],
        ignore_index=True,
        sort=False,
    )
    return (
        forecast_df.sort_values("Date", kind="mergesort")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )


def _apply_spot_override(
    daily_df: pd.DataFrame,
    override_price: float,
) -> tuple[pd.DataFrame, Optional[dict]]:
    forecast_df = daily_df.copy()
    if override_price <= 0 or forecast_df.empty:
        return forecast_df, None
    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"]).dt.normalize()
    latest_index = forecast_df["Date"].idxmax()
    forecast_df.loc[latest_index, "Price"] = float(override_price)
    snapshot = {
        "date": forecast_df.loc[latest_index, "Date"].strftime("%Y-%m-%d"),
        "price": float(override_price),
        "provenance": "Manual live stream spot override",
    }
    return forecast_df, snapshot


def _query_spot_override() -> float:
    value = st.query_params.get("live_spot_override")
    try:
        price = float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
    return price if math.isfinite(price) and price > 0 else 0.0


def _sync_spot_override_query_param(price: float) -> None:
    if price > 0 and math.isfinite(price):
        st.query_params["live_spot_override"] = f"{price:.2f}"
    elif "live_spot_override" in st.query_params:
        del st.query_params["live_spot_override"]


@st.cache_data(ttl=900)
def get_forecast(
    horizon: int,
    daily_df: pd.DataFrame,
    bundle_path: str,
    bundle_mtime_ns: int,
    n_sims: int,
    seed: int,
    draw_counter: int,
) -> dict:
    _ = draw_counter
    return mp.forecast_next_days(
        D=horizon,
        daily_df=daily_df,
        bundle=get_bundle(bundle_path, bundle_mtime_ns, device="cpu"),
        n_sims=n_sims,
        seed=seed,
    )


@st.fragment(run_every=1)
def render_live_status(paused: bool):
    if not paused:
        st.session_state["live_clock"] = datetime.now(INDIA_TIMEZONE)

    clock = st.session_state.get("live_clock", datetime.now(INDIA_TIMEZONE))
    status_col, clock_col = st.columns([1, 1])
    status_text = "PAUSED" if paused else "LIVE TICK"
    status_class = "paused" if paused else "tick"
    status_col.markdown(
        f'<span class="status-badge status-badge--{status_class}">'
        f"{status_text}</span>",
        unsafe_allow_html=True,
    )
    status_col.caption("One-second status / clock")
    clock_col.metric("India time", clock.strftime("%H:%M:%S"))
    st.caption(
        "The status and clock tick every second; prices and inference update "
        "independently."
    )


@st.fragment(run_every=3)
def render_current_price(
    snapshot: dict,
    override_price: float,
    data_mtime_ns: int,
):
    current_snapshot = snapshot
    feed_error = None
    future = _source_future(
        f"intraday:{data_mtime_ns}",
        lambda: sources.fetch_intraday_auction_price(data_mtime_ns),
        60,
    )
    if override_price > 0:
        current_snapshot = {
            **snapshot,
            "price": float(override_price),
            "provenance": "Manual live stream spot override",
        }
    else:
        intraday_snapshot, feed_error = _completed_result(future)
        if intraday_snapshot is not None:
            if pd.to_datetime(intraday_snapshot["date"]) >= pd.to_datetime(
                snapshot["date"]
            ):
                current_snapshot = {
                    key: intraday_snapshot[key]
                    for key in ("date", "price", "provenance")
                }
                needs_forecast_refresh = (
                    current_snapshot["date"] != snapshot["date"]
                    or current_snapshot["price"] != snapshot["price"]
                )
                if needs_forecast_refresh:
                    applied_id = st.session_state.get(
                        "intraday_applied_future_id"
                    )
                    if applied_id != id(future):
                        st.session_state["intraday_applied_future_id"] = id(
                            future
                        )
                        st.rerun(scope="app")
                else:
                    st.session_state["intraday_applied_future_id"] = id(
                        future
                    )

    if (
        st.session_state.get("force_sync_pending")
        and future.done()
        and st.session_state.get("force_sync_completed_future_id")
        != id(future)
    ):
        st.session_state["force_sync_completed_future_id"] = id(future)
        st.rerun(scope="app")

    if current_snapshot:
        st.metric(
            "Current Average Price (VWAP / intraday running average)",
            f"₹{current_snapshot['price']:,.2f}/kg",
            f"Origin: {current_snapshot['date']} · "
            f"{current_snapshot['provenance']}",
            delta_color="off",
        )
    else:
        st.warning("Current auction price is unavailable.")
    if feed_error:
        st.caption(
            f"Using the latest cached/settled VWAP; live feed detail: {feed_error}"
        )
    elif override_price <= 0 and not future.done():
        st.caption(
            "Checking Spices Board auction rows in the background; showing the "
            "latest settled VWAP meanwhile."
        )


@st.fragment(run_every=15)
def render_daily_data_watcher(data_path: str, data_mtime_ns: int):
    try:
        current_mtime_ns = Path(data_path).stat().st_mtime_ns
    except OSError as exc:
        st.warning(f"Could not check for updated auction data: {exc}")
        return
    if current_mtime_ns != data_mtime_ns:
        st.rerun(scope="app")


@st.fragment(run_every=0.2)
def render_progressive_monte_carlo(
    daily_df: pd.DataFrame,
    forecast: dict,
    lookback_days: int,
    theme: str,
    draw_key: str,
):
    step = int(st.session_state.get("mc_animation_step", 1))
    horizon = len(forecast["trajectory"])
    figure = build_forecast_figure(
        daily_df,
        forecast,
        lookback_days,
        theme,
        sample_path_limit=20,
        visible_steps=step,
        revision_key=draw_key,
    )
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True},
        key=f"mc-progressive-{draw_key}",
    )
    if step >= horizon:
        st.session_state["mc_animation_active"] = False
        st.rerun(scope="app")
    else:
        st.session_state["mc_animation_step"] = step + 1


def render_stream():
    with st.container(border=True, key="stream-card"):
        st.subheader("Spices Board India — Live Auction Stream")
        future = _source_future(
            "youtube",
            sources.fetch_youtube_stream,
            45,
        )
        if not future.done():
            st.info("Checking for the current live auction or latest stream…")
            st.link_button(
                "Open Spices Board streams on YouTube",
                sources.YOUTUBE_STREAMS_URL,
            )
            _rerun_when_stream_ready()
            return
        result, fetch_error = _completed_result(future)
        if fetch_error:
            st.warning(f"YouTube stream lookup failed: {fetch_error}")
            st.link_button(
                "Open Spices Board streams on YouTube",
                sources.YOUTUBE_STREAMS_URL,
            )
            return
        if result.video is None:
            st.warning(
                result.message or "The auction stream is currently unavailable."
            )
            st.link_button(
                "Open Spices Board streams on YouTube",
                sources.YOUTUBE_STREAMS_URL,
            )
            return

        player_col, details_col = st.columns([4, 1])
        with player_col:
            st.video(result.video.url)
        with details_col:
            if result.video.is_live:
                st.markdown(
                    '<span class="status-badge status-badge--live">'
                    "LIVE AUCTION</span>",
                    unsafe_allow_html=True,
                )
            else:
                published = (
                    f" · {result.video.published}"
                    if result.video.published
                    else ""
                )
                st.markdown(
                    '<span class="status-badge status-badge--latest">'
                    f"LATEST STREAM{published}</span>",
                    unsafe_allow_html=True,
                )
            st.link_button("Open on YouTube", result.video.url)


@st.fragment(run_every=2)
def _rerun_when_stream_ready():
    future = _source_future(
        "youtube",
        sources.fetch_youtube_stream,
        45,
    )
    if future.done():
        ready_id = st.session_state.get("stream_ready_future_id")
        if ready_id != id(future):
            st.session_state["stream_ready_future_id"] = id(future)
            st.rerun(scope="app")


def _render_weather_content(location_name: str):
    st.subheader(f"Weather — {location_name}")
    weather_future = _source_future(
        f"weather:{location_name}",
        lambda: sources.fetch_weather_forecast(location_name),
        600,
    )
    seasonal_future = _source_future(
        f"seasonal:{location_name}",
        lambda: sources.fetch_seasonal_outlook(location_name),
        1200,
    )
    if not weather_future.done():
        st.info("Loading current weather in the background…")
        _render_seasonal_outlook(location_name)
        return
    weather, weather_error = _completed_result(weather_future)
    if weather_error:
        st.warning(f"Weather forecast unavailable: {weather_error}")
        _render_seasonal_outlook(location_name)
        return

    current = weather["current"]
    st.caption(
        f"{sources.weather_description(current.get('weather_code'))} · "
        f"as of {current.get('time', 'latest update')} local time"
    )
    current_cols = st.columns(2)
    with current_cols[0]:
        st.metric(
            "Temperature",
            f"{current.get('temperature_2m', float('nan')):.1f} °C",
        )
        st.metric(
            "Feels like",
            f"{current.get('apparent_temperature', float('nan')):.1f} °C",
        )
    with current_cols[1]:
        st.metric(
            "Humidity",
            f"{current.get('relative_humidity_2m', float('nan')):.0f}%",
        )
        st.metric(
            "Precipitation",
            f"{current.get('precipitation', float('nan')):.1f} mm",
        )
        st.metric(
            "Wind",
            f"{current.get('wind_speed_10m', float('nan')):.1f} km/h",
        )

    daily = weather["daily"]
    daily_df = pd.DataFrame(
        {
            "Maximum °C": daily.get("temperature_2m_max", []),
            "Minimum °C": daily.get("temperature_2m_min", []),
            "Precipitation mm": daily.get("precipitation_sum", []),
        },
        index=pd.to_datetime(daily.get("time", [])),
    )
    if not daily_df.empty:
        temperature_col, rain_col = st.columns(2)
        temperature_col.caption("7-day temperature trend")
        temperature_col.line_chart(daily_df[["Maximum °C", "Minimum °C"]])
        rain_col.caption("7-day precipitation trend")
        rain_col.bar_chart(daily_df[["Precipitation mm"]])

    with st.expander("Long-term seasonal climate outlook", expanded=True):
        try:
            outlook = _background_result(
                f"seasonal:{location_name}",
                lambda: sources.fetch_seasonal_outlook(location_name),
                1200,
            )
        except _SourcePendingError:
            st.caption("Loading seasonal outlook in the background…")
        except Exception as exc:
            st.warning(f"Seasonal outlook unavailable: {exc}")
        else:
            monthly_df = pd.DataFrame(outlook["monthly"])
            monthly_df["month"] = pd.to_datetime(
                monthly_df["month"], format="%b %Y"
            )
            monthly_df = monthly_df.set_index("month")
            temperature_col, rain_col = st.columns(2)
            temperature_col.caption("Projected monthly mean temperature (°C)")
            temperature_col.line_chart(monthly_df[["temperature_mean"]])
            rain_col.caption("Projected monthly precipitation (mm)")
            rain_col.bar_chart(monthly_df[["precipitation_sum"]])
            st.caption(
                "Open-Meteo seasonal model guidance aggregated by month, up to "
                "about seven months ahead. Seasonal outlooks are broad-area "
                "signals, not precise local predictions."
            )


def _render_seasonal_outlook(location_name: str):
    with st.expander("Long-term seasonal climate outlook", expanded=True):
        try:
            outlook = _background_result(
                f"seasonal:{location_name}",
                lambda: sources.fetch_seasonal_outlook(location_name),
                1200,
            )
        except _SourcePendingError:
            st.caption("Loading seasonal outlook in the background…")
        except Exception as exc:
            st.warning(f"Seasonal outlook unavailable: {exc}")
        else:
            try:
                monthly_df = pd.DataFrame(outlook["monthly"])
                monthly_df["month"] = pd.to_datetime(
                    monthly_df["month"], format="%b %Y"
                )
                monthly_df = monthly_df.set_index("month")
                temperature_col, rain_col = st.columns(2)
                temperature_col.caption(
                    "Projected monthly mean temperature (°C)"
                )
                temperature_col.line_chart(monthly_df[["temperature_mean"]])
                rain_col.caption(
                    "Projected monthly precipitation (mm)"
                )
                rain_col.line_chart(monthly_df[["precipitation_sum"]])
                st.caption(
                    "Open-Meteo seasonal model guidance aggregated by "
                    "month, up to about seven months ahead. Seasonal outlooks "
                    "are broad-area signals, not precise local predictions."
                )
            except Exception as exc:
                st.warning(f"Seasonal data could not be rendered: {exc}")


@st.fragment(run_every=5)
def render_weather(location_name: str):
    try:
        _render_weather_content(location_name)
    except Exception as exc:
        st.warning(f"Weather/climate section could not be rendered: {exc}")


def _render_agro_news_content():
    st.subheader("Cardamom Market News")
    try:
        items, errors = _background_result(
            "news",
            sources.fetch_agro_news,
            60,
        )
    except _SourcePendingError:
        st.info("Loading cardamom news in the background…")
        return
    except Exception as exc:
        st.warning(f"Cardamom news is unavailable: {exc}")
        return
    tabs = st.tabs(
        [
            "All Cardamom",
            "Local (India / Auctions)",
            "International / Trade",
        ]
    )
    scopes = (
        None,
        "Local (India / Auctions)",
        "International / Trade",
    )
    for tab, scope in zip(tabs, scopes):
        matching = [
            item for item in items if scope is None or item["scope"] == scope
        ]
        with tab:
            if not matching:
                st.info(
                    "No recent cardamom-related articles in this view. "
                    "Unrelated agriculture and commodity headlines are excluded."
                )
                continue
            for item in matching:
                with st.container(border=True):
                    headline_col, link_col = st.columns([5, 1])
                    headline_col.markdown(f"**{item['title']}**")
                    link_col.link_button("Read ↗", item["url"])
                    published = (
                        item["published_at"]
                        .astimezone(INDIA_TIMEZONE)
                        .strftime("%d %b %Y, %H:%M IST")
                        if item["published_at"]
                        else "Timestamp unavailable"
                    )
                    st.caption(
                        f"{item['source']} · {published} · {item['scope']}"
                    )
                    if item["summary"]:
                        st.write(item["summary"])
    for error in errors:
        st.caption(f"News feed warning: {error}")


@st.fragment(run_every=5)
def render_agro_news():
    try:
        _render_agro_news_content()
    except Exception as exc:
        st.warning(f"Cardamom news could not be rendered: {exc}")


def main():
    st.sidebar.header("Display")
    theme_mode = st.sidebar.segmented_control(
        "Appearance",
        options=["Light Mode", "Dark Mode"],
        default="Dark Mode",
        key="dashboard_theme",
    )
    theme = "dark" if theme_mode == "Dark Mode" else "light"
    st.markdown(build_theme_css(theme), unsafe_allow_html=True)

    st.title("Small Cardamom e-Auction Price Forecast (t+D)")
    st.caption(
        "50/50 LightGBM + BiGRU 15-session drift with volatility-regime-scaled "
        "empirical Monte Carlo trajectories (Puttady / Bodinayakanur VWAP)."
    )

    paused = st.toggle("Pause one-second updates", key="pause_live_status")
    render_live_status(paused)
    render_stream()

    data_path = _default_data_path()
    bundle_path = _default_bundle_path()

    with st.status("Preparing model and historical auction data…", expanded=False) as status:
        try:
            data_mtime_ns = Path(data_path).stat().st_mtime_ns
            bundle_mtime_ns = Path(bundle_path).stat().st_mtime_ns
            get_bundle(bundle_path, bundle_mtime_ns, device="cpu")
            daily_df = get_daily_series(data_path, data_mtime_ns)
        except Exception as exc:
            status.update(
                label="Could not prepare the forecast",
                state="error",
                expanded=True,
            )
            st.error("Failed to load the model bundle or auction dataset.")
            st.code(
                f"Data path: {data_path}\n"
                f"Bundle path: {bundle_path}\n"
                f"Error: {exc}"
            )
            st.stop()
        status.update(label="Model and auction data ready", state="complete")

    render_daily_data_watcher(data_path, data_mtime_ns)
    intraday_cache_key = f"intraday:{data_mtime_ns}"
    intraday_future = _source_future(
        intraday_cache_key,
        lambda: sources.fetch_intraday_auction_price(data_mtime_ns),
        60,
    )

    # Sidebar controls
    st.sidebar.header("Forecast Controls")
    horizon_d = st.sidebar.slider(
        "Forecast Horizon (D Auction Days)",
        min_value=1,
        max_value=30,
        value=15,
        step=1,
    )
    n_sims = st.sidebar.select_slider(
        "Monte Carlo Paths",
        options=[500, 1000, 2000, 5000],
        value=2000,
    )
    lookback_days = st.sidebar.slider(
        "Historical Sessions Shown",
        min_value=30,
        max_value=240,
        value=60,
        step=15,
    )
    seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1)
    weather_location = st.sidebar.selectbox(
        "Weather location",
        options=list(sources.WEATHER_LOCATIONS),
        index=0,
    )

    override_cols = st.sidebar.columns([4, 1])
    if "live_spot_override" not in st.session_state:
        st.session_state["live_spot_override"] = _query_spot_override()
    if override_cols[1].button("Reset", key="reset_live_spot_override"):
        st.session_state["live_spot_override"] = 0.0
    override_price = override_cols[0].number_input(
        "Live Stream Spot / Override (₹/kg)",
        min_value=0.0,
        step=1.0,
        format="%.2f",
        key="live_spot_override",
        help="Enter a spot price to use as the forecast origin; 0 uses fetched VWAP.",
    )
    _sync_spot_override_query_param(float(override_price))

    if "force_sync_pending" not in st.session_state:
        st.session_state["force_sync_pending"] = False
    if st.sidebar.button("Force Sync Live Price", key="force_sync_live_price"):
        sources.clear_intraday_auction_price_cache()
        _background_source_cache().invalidate(intraday_cache_key)
        st.session_state["intraday_applied_future_id"] = None
        st.session_state["force_sync_pending"] = True
        st.session_state["force_sync_completed_future_id"] = None
        intraday_future = _source_future(
            intraday_cache_key,
            lambda: sources.fetch_intraday_auction_price(
                data_mtime_ns,
                force_refresh=True,
            ),
            60,
        )

    forecast_daily_df = daily_df.copy()
    price_snapshot = _settled_price_snapshot(daily_df)
    cached_intraday_snapshot = sources.load_cached_intraday_auction_price()
    if (
        cached_intraday_snapshot is not None
        and pd.to_datetime(cached_intraday_snapshot["date"])
        >= pd.to_datetime(price_snapshot["date"])
    ):
        forecast_daily_df = _with_intraday_row(
            forecast_daily_df,
            cached_intraday_snapshot,
        )
        price_snapshot = {
            key: cached_intraday_snapshot[key]
            for key in ("date", "price", "provenance")
        }
    intraday_error = None
    intraday_snapshot, source_error = _completed_result(intraday_future)
    if source_error:
        intraday_error = str(source_error)
    elif intraday_snapshot is not None:
        if intraday_snapshot.get("stale_fallback"):
            st.caption(
                "Live price refresh was unavailable or older; using the "
                f"persisted live price from {intraday_snapshot['date']}."
            )
        if pd.to_datetime(intraday_snapshot["date"]) >= pd.to_datetime(
            price_snapshot["date"]
        ):
            forecast_daily_df = _with_intraday_row(
                forecast_daily_df, intraday_snapshot
            )
            price_snapshot = {
                key: intraday_snapshot[key]
                for key in ("date", "price", "provenance")
            }
            st.session_state["intraday_applied_future_id"] = id(
                intraday_future
            )
    if st.session_state["force_sync_pending"]:
        if source_error is not None:
            st.error(f"Force Sync Live Price failed: {source_error}")
            st.session_state["force_sync_pending"] = False
        elif intraday_snapshot is None:
            st.info(
                "Force Sync Live Price is fetching Spices Board auction rows "
                "in the background."
            )
        elif intraday_snapshot.get("stale_fallback"):
            st.warning(
                "Live refresh did not produce newer data; retaining the saved "
                "live price "
                f"from {intraday_snapshot['date']}. "
                f"Detail: {intraday_snapshot.get('fetch_error', 'unavailable')}"
            )
            st.session_state["force_sync_pending"] = False
        else:
            st.success(
                "Live price synchronized: "
                f"{intraday_snapshot['date']} · "
                f"₹{intraday_snapshot['price']:,.2f}/kg"
            )
            st.session_state["force_sync_pending"] = False
    forecast_daily_df, override_snapshot = _apply_spot_override(
        forecast_daily_df, float(override_price)
    )
    if override_snapshot is not None:
        price_snapshot = override_snapshot
    if intraday_error:
        st.caption(
            "Live Spices Board price unavailable; using the latest available "
            f"auction VWAP. Feed detail: {intraday_error}"
        )

    render_current_price(
        price_snapshot,
        float(override_price),
        data_mtime_ns,
    )

    if "mc_refresh_count" not in st.session_state:
        st.session_state["mc_refresh_count"] = 0
    if "mc_animation_active" not in st.session_state:
        st.session_state["mc_animation_active"] = False
    refresh_animate = st.button(
        "Refresh & Animate Monte Carlo",
        key="refresh_animate_monte_carlo",
    )
    if refresh_animate:
        st.session_state["mc_refresh_count"] += 1
        st.session_state["mc_animation_active"] = True
        st.session_state["mc_animation_step"] = 1
    simulation_seed = int(seed) + int(st.session_state["mc_refresh_count"])

    try:
        with st.spinner(f"Simulating {n_sims:,} paths across t+{horizon_d} auction sessions..."):
            forecast = get_forecast(
                int(horizon_d),
                forecast_daily_df,
                bundle_path,
                bundle_mtime_ns,
                int(n_sims),
                simulation_seed,
                int(st.session_state["mc_refresh_count"]),
            )
    except Exception as exc:
        st.error(f"Forecast simulation failed for t+{horizon_d}.")
        st.exception(exc)
        st.stop()

    animation_signature = (
        forecast["origin_date"],
        float(forecast["origin_price"]),
        int(horizon_d),
        int(n_sims),
        simulation_seed,
    )
    if (
        st.session_state["mc_animation_active"]
        and st.session_state.get("mc_animation_signature")
        != animation_signature
    ):
        st.session_state["mc_animation_signature"] = animation_signature
        st.session_state["mc_animation_step"] = 1
    draw_key = (
        f"{forecast['origin_date']}-{forecast['origin_price']}-"
        f"{horizon_d}-{n_sims}-{simulation_seed}"
    )

    traj_df = forecast["trajectory"].copy()

    # Top KPI summary row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"t+{horizon_d} Median (P50)",
        f"₹{forecast['terminal_p50']:,.2f}/kg",
        f"{forecast['expected_D_day_pct']:+.2f}% mean simulated return",
        delta_color="off",
    )
    k2.metric(
        f"t+{horizon_d} Bearish (P10)",
        f"₹{forecast['terminal_p10']:,.2f}/kg",
    )
    k3.metric(
        f"t+{horizon_d} Bullish (P90)",
        f"₹{forecast['terminal_p90']:,.2f}/kg",
    )
    k4.metric(
        "Prob(Price > Today)",
        f"{forecast['prob_up_pct']:.1f}%",
        f"Origin: ₹{forecast['origin_price']:,.2f}/kg",
        delta_color="off",
    )

    analytics_cols = st.columns(4)
    analytics_cols[0].metric(
        "Probability of gain ≥ 3%",
        f"{forecast['prob_gain_3pct']:.1f}%",
    )
    analytics_cols[1].metric(
        "Probability of drop ≤ -3%",
        f"{forecast['prob_drop_3pct']:.1f}%",
    )
    analytics_cols[2].metric(
        "Terminal P10–P90 band width",
        f"₹{forecast['terminal_band_width']:,.2f}/kg",
        f"{forecast['terminal_band_width_pct']:.2f}% of origin",
        delta_color="off",
    )
    analytics_cols[3].metric(
        "Volatility regime multiplier",
        f"{forecast['vol_multiplier']:.2f}x",
    )

    st.info(
        f"**15-session model signals:** "
        f"LightGBM `{forecast['pred_lgb_15d_pct']:+.2f}%` | "
        f"BiGRU `{forecast['pred_gru_15d_pct']:+.2f}%` | "
        f"50/50 blended return `{forecast['blended_15d_pct']:+.2f}%`"
    )
    st.caption(
        f"Forecast origin: {forecast['origin_date']} at "
        f"₹{forecast['origin_price']:,.2f}/kg · {price_snapshot['provenance']}. "
        "P10/P25/P50/P75/P90 are empirical simulation percentiles; nominal "
        "percentile ranks do not imply calibrated out-of-sample coverage."
    )

    # Interactive historical VWAP and Monte Carlo charts.
    st.subheader("Auction Price History")
    try:
        price_figure = build_price_figure(
            forecast_daily_df, lookback_days, theme
        )
        if not st.session_state["mc_animation_active"]:
            fan_figure = build_forecast_figure(
                forecast_daily_df,
                forecast,
                lookback_days,
                theme,
                sample_path_limit=20,
                revision_key=draw_key,
            )
        terminal_figure = build_terminal_distribution_figure(
            forecast,
            theme,
            revision_key=draw_key,
        )
    except Exception as exc:
        st.error(f"Could not render the interactive price charts: {exc}")
        st.exception(exc)
    else:
        try:
            st.plotly_chart(
                price_figure,
                width="stretch",
                config={"displaylogo": False, "scrollZoom": True},
            )
            chart_col, distribution_col = st.columns([2.2, 1])
            if st.session_state["mc_animation_active"]:
                with chart_col:
                    render_progressive_monte_carlo(
                        forecast_daily_df,
                        forecast,
                        lookback_days,
                        theme,
                        draw_key,
                    )
            else:
                chart_col.plotly_chart(
                    fan_figure,
                    width="stretch",
                    config={"displaylogo": False, "scrollZoom": True},
                    key=f"mc-progressive-{draw_key}",
                )
            distribution_col.plotly_chart(
                terminal_figure,
                width="stretch",
                config={"displaylogo": False, "scrollZoom": True},
            )
        except Exception as exc:
            st.error(f"Could not render the forecast charts: {exc}")
            st.exception(exc)

    # Trajectory table & CSV export
    st.subheader(f"Session-by-Session Trajectory (t+1 to t+{horizon_d})")
    try:
        st.dataframe(traj_df, width="stretch", hide_index=True)

        csv_bytes = traj_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Download t+{horizon_d} Trajectory CSV",
            data=csv_bytes,
            file_name=f"cardamom_forecast_t{horizon_d}.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Could not render the forecast trajectory: {exc}")
        st.exception(exc)

    st.divider()
    render_weather(weather_location)
    render_agro_news()

    st.caption(
        "Weather source: Open-Meteo. Cardamom news feeds: The Hindu "
        "BusinessLine and The Hindu; non-cardamom stories are excluded."
    )


if __name__ == "__main__":
    main()