import os
import warnings
from pathlib import Path
from typing import Optional, Union

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "daily_vwap.csv"
SEED_DATA_PATH = PROJECT_ROOT / "data" / "SmallCardamom_Dataset.xls"
DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "models" / "cardamom_t15_bundle.joblib"


def _project_path(path: Union[str, Path]) -> Path:
    resolved_path = Path(path).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = PROJECT_ROOT / resolved_path
    return resolved_path.resolve()


def resolve_data_path(data_path: Optional[Union[str, Path]] = None) -> Path:
    if data_path is not None:
        return _project_path(data_path)

    override = os.environ.get("CARDAMOM_DATA_PATH")
    if override:
        return _project_path(override)

    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH
    return SEED_DATA_PATH


def resolve_bundle_path(bundle_path: Optional[Union[str, Path]] = None) -> Path:
    if bundle_path is not None:
        return _project_path(bundle_path)

    override = os.environ.get("CARDAMOM_BUNDLE_PATH")
    return _project_path(override) if override else DEFAULT_BUNDLE_PATH


# ==============================================================================
# 1. EXACT HYPERPARAMETERS (Unchanged from Card (1).ipynb)
# ==============================================================================
CFG = {
    "horizon": 15,
    "seq_len": 15,
    "test_ratio": 0.20,
    "batch_size": 32,
    "epochs": 40,
    "lr": 1e-3,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "seed": 42,
}

MC_CFG = {
    "horizon": 15,
    "n_sims": 2000,
    "w_lgb": 0.50,
    "w_gru": 0.50,
    "vol_window": 20,
    "vol_clip": (0.60, 1.60),
    "seed": 42,
}

FEATURES = [
    "Log_Return", "Sell_Through_Ratio", "Avg_Lot_Size",
    "Arrival_ZScore_30", "Price_Spread_Pct",
    "Cum_Ret_1d", "Cum_Ret_3d", "Cum_Ret_5d", "Cum_Ret_10d", "Cum_Ret_15d",
    "Price_to_MA_5", "Roll_Vol_5", "Price_to_MA_14", "Roll_Vol_14",
    "Price_to_MA_30", "Roll_Vol_30", "Price_to_MA_60", "Roll_Vol_60",
    "Month_Sin", "Month_Cos", "DOY_Sin", "DOY_Cos",
]


# ==============================================================================
# 2. MODEL ARCHITECTURE
# ==============================================================================
class BiGRURegressor(nn.Module):
    def __init__(self, input_dim, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# ==============================================================================
# 3. DATA LOADING & FEATURE ENGINEERING
# ==============================================================================
def load_and_clean_daily(
    data_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Loads either cleaned daily CSV or raw Spices Board HTML/.xls export."""
    data_path = resolve_data_path(data_path)
    if data_path.suffix.lower() == ".csv":
        daily = pd.read_csv(data_path)
    else:
        tables = pd.read_html(data_path, header=0)
        daily = tables[0]

    daily.columns = [str(col).strip() for col in daily.columns]

    column_mapping = {
        "Date of Auction": "Date",
        "Average Price": "Price",
        "Average Price (Rs./Kg.)": "Price",
        "Avg.Price": "Price",
        "Avg Price": "Price",
        "Avg_Price": "Price",
        "AvgPrice": "Price",
        "Qty Arrived (Kgs)": "Qty_Arrived",
        "Qty Arrived": "Qty_Arrived",
        "Total Qty Arrived": "Qty_Arrived",
        "Qty_Arrived_Kg": "Qty_Arrived",
        "Quantity Arrived": "Qty_Arrived",
        "Qty Sold (Kgs)": "Qty_Sold",
        "Qty Sold": "Qty_Sold",
        "Qty_Sold_Kg": "Qty_Sold",
        "Quantity Sold": "Qty_Sold",
        "Max Price (Rs./Kg.)": "Max_Price",
        "Max Price": "Max_Price",
        "MaxPrice": "Max_Price",
        "Min Price (Rs./Kg.)": "Min_Price",
        "Min Price": "Min_Price",
        "MinPrice": "Min_Price",
        "No. of Lots": "Total_Lots",
        "No.of Lots": "Total_Lots",
        "Total Lots": "Total_Lots",
    }

    rename_dict = {}
    for raw_col in daily.columns:
        for pattern, target in column_mapping.items():
            if pattern.lower() in raw_col.lower():
                rename_dict[raw_col] = target
                break

    daily = daily.rename(columns=rename_dict)

    if "Total_Lots" not in daily.columns:
        daily["Total_Lots"] = 1.0
    for column in ("Qty_Arrived", "Qty_Sold"):
        if column not in daily.columns:
            daily[column] = 0.0
    if "Max_Price" not in daily.columns:
        daily["Max_Price"] = daily["Price"]
    if "Min_Price" not in daily.columns:
        daily["Min_Price"] = daily["Price"]

    numeric_columns = [
        "Price",
        "Qty_Arrived",
        "Qty_Sold",
        "Max_Price",
        "Min_Price",
        "Total_Lots",
    ]
    for col in numeric_columns:
        if col in daily.columns:
            daily[col] = pd.to_numeric(
                daily[col].astype(str).str.replace(",", "", regex=False), errors="coerce"
            )

    daily = daily.dropna(subset=["Date", "Price"]).copy()
    daily["Date"] = pd.to_datetime(daily["Date"]).dt.normalize()
    daily = daily.drop_duplicates().sort_values(
        "Date", kind="mergesort"
    )
    if daily["Date"].duplicated().any():
        daily["_Weighted_Value"] = (
            daily["Price"] * daily["Qty_Sold"].fillna(0)
        )
        aggregations = {
            "Price": "mean",
            "_Weighted_Value": "sum",
            "Qty_Arrived": "sum",
            "Qty_Sold": "sum",
            "Total_Lots": "sum",
            "Max_Price": "max",
            "Min_Price": "min",
        }
        for column in daily.columns:
            if column not in {"Date", *aggregations}:
                aggregations[column] = "last"
        daily = daily.groupby("Date", sort=True).agg(aggregations)
        daily["Price"] = np.where(
            daily["Qty_Sold"] > 0,
            daily["_Weighted_Value"] / daily["Qty_Sold"],
            daily["Price"],
        )
        daily = daily.drop(columns="_Weighted_Value").reset_index()
    else:
        daily = daily.reset_index(drop=True)
    return daily


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Log_Return"] = np.log(d["Price"] / d["Price"].shift(1))
    d["Sell_Through_Ratio"] = d["Qty_Sold"] / (d["Qty_Arrived"] + 1e-6)
    d["Avg_Lot_Size"] = d["Qty_Arrived"] / (d["Total_Lots"] + 1e-6)
    d["Arrival_ZScore_30"] = (
        (d["Qty_Arrived"] - d["Qty_Arrived"].rolling(30).mean()) /
        (d["Qty_Arrived"].rolling(30).std() + 1e-6)
    )
    d["Price_Spread_Pct"] = (d["Max_Price"] - d["Min_Price"]) / (d["Price"] + 1e-6)

    for lag in [1, 3, 5, 10, 15]:
        d[f"Cum_Ret_{lag}d"] = np.log(d["Price"] / d["Price"].shift(lag))

    for win in [5, 14, 30, 60]:
        roll_mean = d["Price"].rolling(win).mean()
        d[f"Price_to_MA_{win}"] = d["Price"] / roll_mean - 1
        d[f"Roll_Vol_{win}"] = d["Log_Return"].rolling(win).std()

    d["Month_Sin"] = np.sin(2 * np.pi * d["Date"].dt.month / 12)
    d["Month_Cos"] = np.cos(2 * np.pi * d["Date"].dt.month / 12)
    d["DOY_Sin"] = np.sin(2 * np.pi * d["Date"].dt.dayofyear / 365.25)
    d["DOY_Cos"] = np.cos(2 * np.pi * d["Date"].dt.dayofyear / 365.25)
    return d


def make_sequences(X_scaled: np.ndarray, df_sub: pd.DataFrame, seq_len: int):
    X_seq, X_tab, y = [], [], []
    raw_X = df_sub[FEATURES].values.astype(np.float32)
    y_vals = df_sub["Target_Ret"].values.astype(np.float32)

    for i in range(seq_len - 1, len(df_sub)):
        X_seq.append(X_scaled[i - seq_len + 1 : i + 1])
        X_tab.append(raw_X[i])
        y.append(y_vals[i])

    return (
        np.array(X_seq, dtype=np.float32),
        np.array(X_tab, dtype=np.float32),
        np.array(y, dtype=np.float32),
    )


# ==============================================================================
# 4. TRAIN & SAVE PORTABLE INFERENCE BUNDLE
# ==============================================================================
def train_and_save_bundle(
    data_path: Optional[Union[str, Path]] = None,
    bundle_path: Optional[Union[str, Path]] = None,
) -> dict:
    np.random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    daily = load_and_clean_daily(data_path)
    df_feat = build_features(daily)
    df_feat["Future_Price"] = df_feat["Price"].shift(-CFG["horizon"])
    df_feat["Target_Ret"] = np.log(df_feat["Future_Price"] / df_feat["Price"])
    df_model = df_feat.dropna(subset=FEATURES + ["Target_Ret"]).reset_index(drop=True)

    split_idx = int(len(df_model) * (1 - CFG["test_ratio"]))
    train_df = df_model.iloc[:split_idx].reset_index(drop=True)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[FEATURES])
    X_tr_seq, X_tr_tab, y_tr = make_sequences(X_train_scaled, train_df, CFG["seq_len"])

    # 1. Train LightGBM (exact hyperparameters)
    lgbm = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=CFG["seed"],
        verbose=-1,
    )
    lgbm.fit(X_tr_tab, y_tr)

    # 2. Train BiGRU (exact hyperparameters)
    bigru = BiGRURegressor(
        input_dim=len(FEATURES),
        hidden_size=CFG["hidden_size"],
        num_layers=CFG["num_layers"],
        dropout=CFG["dropout"],
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_seq), torch.tensor(y_tr)),
        batch_size=CFG["batch_size"],
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(bigru.parameters(), lr=CFG["lr"], weight_decay=1e-4)
    criterion = nn.HuberLoss()

    bigru.train()
    for _ in range(CFG["epochs"]):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(bigru(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(bigru.parameters(), 1.0)
            optimizer.step()

    # Compute empirical shock pool for Monte Carlo trajectory simulation
    daily["Daily_LogRet"] = np.log(daily["Price"] / daily["Price"].shift(1))
    hist_daily_rets = daily["Daily_LogRet"].dropna()
    centered_daily_shocks = (hist_daily_rets - hist_daily_rets.mean()).values
    baseline_daily_vol = float(np.std(centered_daily_shocks))

    # Save portable CPU bundle
    bundle_path = resolve_bundle_path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    bigru_cpu_state = {k: v.detach().cpu() for k, v in bigru.state_dict().items()}

    bundle = {
        "bigru_state_dict": bigru_cpu_state,
        "bigru_config": {
            "input_dim": len(FEATURES),
            "hidden_size": CFG["hidden_size"],
            "num_layers": CFG["num_layers"],
            "dropout": CFG["dropout"],
        },
        "lgbm_model": lgbm,
        "scaler": scaler,
        "features": FEATURES,
        "cfg": CFG,
        "mc_cfg": MC_CFG,
        "centered_daily_shocks": centered_daily_shocks,
        "baseline_daily_vol": baseline_daily_vol,
    }

    joblib.dump(bundle, bundle_path, compress=3)
    print(f"Saved model bundle -> {bundle_path}")
    return bundle


# ==============================================================================
# 5. LIVE INFERENCE ACROSS SPECIFIED DAYS `D`
# ==============================================================================
def load_inference_bundle(
    bundle_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
) -> dict:
    """Loads saved LightGBM + BiGRU + scaler bundle once (cache this in Streamlit)."""
    bundle = joblib.load(resolve_bundle_path(bundle_path))
    model = BiGRURegressor(**bundle["bigru_config"]).to(device)
    model.load_state_dict(bundle["bigru_state_dict"])
    model.eval()
    bundle["bigru_model"] = model
    bundle["device"] = device
    return bundle


def forecast_next_days(
    D: int,
    daily_df: pd.DataFrame,
    bundle: dict,
    n_sims: int = None,
    seed: int = None,
) -> dict:
    """
    Predicts cardamom price movement across `D` future auction days using
    the saved LightGBM + BiGRU drift and regime-scaled Monte Carlo trajectories.
    """
    if D < 1:
        raise ValueError("D must be >= 1 auction day.")

    daily = daily_df.copy()
    if "Date" not in daily.columns or "Price" not in daily.columns:
        raise ValueError("Auction data must contain Date and Price columns.")
    daily["Date"] = pd.to_datetime(daily["Date"], errors="coerce").dt.normalize()
    daily["Price"] = pd.to_numeric(daily["Price"], errors="coerce")
    daily = (
        daily.dropna(subset=["Date", "Price"])
        .sort_values("Date", kind="mergesort")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )
    if daily.empty:
        raise ValueError("Auction data contains no valid dated prices.")
    if (daily["Price"] <= 0).any():
        raise ValueError("Auction prices must be greater than zero.")

    cfg = bundle["cfg"]
    mc_cfg = bundle["mc_cfg"]
    features = bundle["features"]
    base_horizon = cfg["horizon"]  # 15 auction days
    seq_len = cfg["seq_len"]
    sims = n_sims if n_sims is not None else mc_cfg["n_sims"]
    if sims < 1:
        raise ValueError("n_sims must be at least one.")
    rng = np.random.default_rng(seed if seed is not None else mc_cfg["seed"])

    d_live = build_features(daily)
    d_live_clean = d_live.dropna(subset=features).reset_index(drop=True)
    if len(d_live_clean) < seq_len:
        raise ValueError(f"Need at least {seq_len} valid rows after feature warmup.")

    # Model predictions for base 15-day horizon -> per-session drift rate
    latest_tab = d_live_clean[features].iloc[[-1]].values.astype(np.float32)
    latest_seq = bundle["scaler"].transform(
        d_live_clean[features].iloc[-seq_len:]
    ).astype(np.float32)

    pred_lgb_15d = float(bundle["lgbm_model"].predict(latest_tab)[0])
    seq_tensor = torch.tensor(
        latest_seq[np.newaxis, :, :], dtype=torch.float32, device=bundle["device"]
    )
    with torch.no_grad():
        pred_gru_15d = float(bundle["bigru_model"](seq_tensor).cpu().numpy()[0])

    blended_15d_ret = mc_cfg["w_lgb"] * pred_lgb_15d + mc_cfg["w_gru"] * pred_gru_15d
    per_step_drift = blended_15d_ret / base_horizon

    # Current volatility regime scaling
    daily_rets = np.log(daily["Price"] / daily["Price"].shift(1)).dropna()
    current_daily_vol = float(daily_rets.tail(mc_cfg["vol_window"]).std())
    baseline_daily_vol = float(bundle["baseline_daily_vol"])
    if not np.isfinite(current_daily_vol):
        current_daily_vol = baseline_daily_vol
    raw_vol_multiplier = (
        current_daily_vol / baseline_daily_vol
        if baseline_daily_vol > 0
        else 1.0
    )
    vol_multiplier = float(
        np.clip(
            raw_vol_multiplier,
            mc_cfg["vol_clip"][0],
            mc_cfg["vol_clip"][1],
        )
    )
    regime_shocks = np.asarray(
        bundle["centered_daily_shocks"], dtype=float
    ).reshape(-1)
    regime_shocks = regime_shocks[np.isfinite(regime_shocks)] * vol_multiplier
    if regime_shocks.size == 0:
        raise ValueError("The inference bundle contains no usable Monte Carlo shocks.")

    # Generate next D auction dates (Mon–Sat, skipping Sundays)
    last_date = pd.Timestamp(daily["Date"].iloc[-1]).normalize()
    last_price = float(daily["Price"].iloc[-1])

    future_dates = []
    curr_dt = last_date
    while len(future_dates) < D:
        curr_dt += pd.Timedelta(days=1)
        if curr_dt.weekday() != 6:
            future_dates.append(curr_dt)

    # Simulate trajectories across D steps
    paths = np.zeros((sims, D + 1), dtype=np.float64)
    paths[:, 0] = last_price
    step_shocks = rng.choice(regime_shocks, size=(sims, D), replace=True)

    for step in range(1, D + 1):
        paths[:, step] = paths[:, step - 1] * np.exp(per_step_drift + step_shocks[:, step - 1])

    p10 = np.percentile(paths, 10, axis=0)
    p25 = np.percentile(paths, 25, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p75 = np.percentile(paths, 75, axis=0)
    p90 = np.percentile(paths, 90, axis=0)

    trajectory_df = pd.DataFrame({
        "Step": [f"t+{s}" for s in range(1, D + 1)],
        "Est_Auction_Date": [dt.strftime("%Y-%m-%d") for dt in future_dates],
        "P10_Bearish": np.round(p10[1:], 2),
        "P25_Lower": np.round(p25[1:], 2),
        "P50_Median": np.round(p50[1:], 2),
        "P75_Upper": np.round(p75[1:], 2),
        "P90_Bullish": np.round(p90[1:], 2),
    })

    terminal_prices = paths[:, -1]
    step_returns_pct = (paths[:, 1:] / last_price - 1) * 100
    trajectory_df["Expected_Return_Pct"] = np.mean(
        step_returns_pct, axis=0
    )
    trajectory_df["Probability_Above_Origin_Pct"] = np.mean(
        paths[:, 1:] > last_price, axis=0
    ) * 100
    trajectory_df["Probability_Gain_3pct"] = np.mean(
        paths[:, 1:] >= last_price * 1.03, axis=0
    ) * 100
    trajectory_df["Probability_Drop_3pct"] = np.mean(
        paths[:, 1:] <= last_price * 0.97, axis=0
    ) * 100
    trajectory_df["P10_P90_Band_Width_Rs"] = p90[1:] - p10[1:]
    trajectory_df["P10_P90_Band_Width_Pct"] = (
        (p90[1:] - p10[1:]) / last_price * 100
    )
    trajectory_df["P25_P75_Band_Width_Rs"] = p75[1:] - p25[1:]
    expected_D_day_pct = float(
        np.mean((terminal_prices / last_price - 1) * 100)
    )
    terminal_band_width = float(p90[-1] - p10[-1])
    return {
        "origin_date": last_date.strftime("%Y-%m-%d"),
        "origin_price": round(last_price, 2),
        "horizon_days": D,
        "pred_lgb_15d_pct": round(pred_lgb_15d * 100, 2),
        "pred_gru_15d_pct": round(pred_gru_15d * 100, 2),
        "blended_15d_pct": round(blended_15d_ret * 100, 2),
        "expected_D_day_pct": round(expected_D_day_pct, 2),
        "terminal_p10": round(float(p10[-1]), 2),
        "terminal_p50": round(float(p50[-1]), 2),
        "terminal_p90": round(float(p90[-1]), 2),
        "prob_up_pct": round(float(np.mean(terminal_prices > last_price) * 100), 1),
        "prob_gain_3pct": round(
            float(np.mean(terminal_prices >= last_price * 1.03) * 100), 1
        ),
        "prob_drop_3pct": round(
            float(np.mean(terminal_prices <= last_price * 0.97) * 100), 1
        ),
        "terminal_band_width": round(terminal_band_width, 2),
        "terminal_band_width_pct": round(
            terminal_band_width / last_price * 100, 2
        ),
        "vol_multiplier": vol_multiplier,
        "trajectory": trajectory_df,
        "sample_paths": paths[:80],
        "terminal_prices": terminal_prices,
    }


# ==============================================================================
# 6. EXAMPLE EXECUTION (Train + Save + Test Live Inference for D Days)
# ==============================================================================
if __name__ == "__main__":
    DATA_PATH = resolve_data_path()
    BUNDLE_PATH = resolve_bundle_path()

    # 1. Train & pickle/joblib bundle
    train_and_save_bundle(data_path=DATA_PATH, bundle_path=BUNDLE_PATH)

    # 2. Load saved bundle & run live inference for D days (e.g., D = 10 or D = 15)
    loaded_bundle = load_inference_bundle(BUNDLE_PATH, device="cpu")
    daily_data = load_and_clean_daily(DATA_PATH)

    D = 15  # Dashboard user slider can pass any D (e.g., 5, 10, 15, 30)
    result = forecast_next_days(D=D, daily_df=daily_data, bundle=loaded_bundle)

    print(f"\nOrigin ({result['origin_date']}): ₹{result['origin_price']}/kg | Horizon: t+{D}")
    print(f"t+{D} Median (P50): ₹{result['terminal_p50']}/kg | Band (P10–P90): ₹{result['terminal_p10']} – ₹{result['terminal_p90']}")
    print(f"Prob(Price > Today): {result['prob_up_pct']}%")
    print("\nTrajectory Preview:")
    print(result["trajectory"].to_string(index=False))