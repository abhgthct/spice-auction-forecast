import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_sources import (  # noqa: E402
    AUCTION_COLUMNS as EXPECTED_COLS,
    aggregate_daily_vwap,
    fetch_live_spices_board,
    normalize_auction_table as normalize_table,
)

def _project_path(path: str) -> Path:
    resolved_path = Path(path).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = PROJECT_ROOT / resolved_path
    return resolved_path.resolve()


SEED_XLS_PATH = DATA_DIR / "SmallCardamom_Dataset.xls"
RAW_CSV_PATH = DATA_DIR / "raw_auctions.csv"
if os.environ.get("CARDAMOM_DATA_PATH"):
    DAILY_CSV_PATH = _project_path(os.environ["CARDAMOM_DATA_PATH"])
else:
    DAILY_CSV_PATH = DATA_DIR / "daily_vwap.csv"


def main():
    RAW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    DAILY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load existing history or bootstrap from initial .xls file
    if RAW_CSV_PATH.exists():
        existing_df = pd.read_csv(RAW_CSV_PATH)
        print(f"Loaded {len(existing_df)} existing rows from {RAW_CSV_PATH}")
    elif SEED_XLS_PATH.exists():
        seed_tables = pd.read_html(SEED_XLS_PATH)
        existing_df = normalize_table(seed_tables[0])
        print(f"Bootstrapped {len(existing_df)} historical rows from {SEED_XLS_PATH}")
    else:
        existing_df = pd.DataFrame(columns=EXPECTED_COLS)
        print("No seed file found; starting fresh from live scrape.")

    # 2. Fetch live rows from Spices Board
    try:
        live_df = fetch_live_spices_board()
    except Exception as exc:
        print(f"Warning: {exc}. Keeping existing dataset untouched.")
        live_df = pd.DataFrame(columns=EXPECTED_COLS)

    # 3. Merge and deduplicate on (Date, Auctioneer)
    combined = pd.concat([existing_df, live_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Date", "Auctioneer"], keep="last")
    combined = combined.sort_values(["Date", "Auctioneer"]).reset_index(drop=True)
    combined.to_csv(RAW_CSV_PATH, index=False)

    # 4. Rebuild daily VWAP series
    daily_df = aggregate_daily_vwap(combined)
    daily_df.to_csv(DAILY_CSV_PATH, index=False)

    print(
        f"Success: {len(combined)} total auction rows -> {len(daily_df)} trading days "
        f"(Latest: {daily_df['Date'].iloc[-1]} | VWAP: ₹{daily_df['Price'].iloc[-1]:.2f}/kg)"
    )


if __name__ == "__main__":
    main()