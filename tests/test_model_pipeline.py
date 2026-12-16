import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import model_pipeline as mp


class _IdentityScaler:
    def transform(self, values):
        return np.asarray(values)


class _ConstantLightGBM:
    def predict(self, values):
        return np.full(len(values), 0.015, dtype=float)


class _ConstantGRU(nn.Module):
    def forward(self, values):
        return torch.full((values.shape[0],), 0.03, device=values.device)


def _inference_bundle():
    return {
        "cfg": {"horizon": 15, "seq_len": 15},
        "mc_cfg": {
            "horizon": 15,
            "n_sims": 20,
            "w_lgb": 0.5,
            "w_gru": 0.5,
            "vol_window": 20,
            "vol_clip": (0.6, 1.6),
            "seed": 42,
        },
        "features": mp.FEATURES,
        "scaler": _IdentityScaler(),
        "lgbm_model": _ConstantLightGBM(),
        "bigru_model": _ConstantGRU(),
        "device": "cpu",
        "centered_daily_shocks": np.array([0.0]),
        "baseline_daily_vol": 0.04,
    }


class ModelPipelineDataTests(unittest.TestCase):
    def test_load_aggregates_duplicate_auction_dates_by_sold_volume(self):
        rows = pd.DataFrame(
            {
                "Date of Auction": [
                    "2025-01-03",
                    "2025-01-02",
                    "2025-01-02",
                ],
                "Auctioneer": ["C", "A", "B"],
                "No.of Lots": [1, 2, 3],
                "Total Qty Arrived (Kgs)": [5, 10, 20],
                "Qty Sold (Kgs)": [5, 2, 6],
                "MaxPrice (Rs./Kg)": [300, 200, 300],
                "MinPrice (Rs./Kg)": [300, 100, 100],
                "Avg.Price (Rs./Kg)": [300, 100, 200],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "auctions.csv"
            rows.to_csv(path, index=False)
            daily = mp.load_and_clean_daily(path)

        self.assertEqual(
            daily["Date"].dt.strftime("%Y-%m-%d").tolist(),
            ["2025-01-02", "2025-01-03"],
        )
        self.assertAlmostEqual(daily.iloc[0]["Price"], 175.0)
        self.assertEqual(daily.iloc[0]["Qty_Sold"], 8)
        self.assertEqual(daily.iloc[0]["Total_Lots"], 5)

    def test_forecast_paths_anchor_and_analytics_match_simulation(self):
        dates = pd.date_range("2025-01-01", periods=75, freq="D")
        daily = pd.DataFrame(
            {
                "Date": dates,
                "Price": np.linspace(1000, 1100, len(dates)),
                "Qty_Arrived": 1000.0,
                "Qty_Sold": 900.0,
                "Total_Lots": 10.0,
                "Max_Price": np.linspace(1050, 1150, len(dates)),
                "Min_Price": np.linspace(950, 1050, len(dates)),
            }
        )
        duplicate = daily.iloc[[-1]].copy()
        duplicate["Price"] += 5
        unsorted = pd.concat([daily.iloc[::-1], duplicate], ignore_index=True)

        result = mp.forecast_next_days(
            D=8,
            daily_df=unsorted,
            bundle=_inference_bundle(),
            n_sims=20,
            seed=7,
        )

        paths = result["sample_paths"]
        origin = result["origin_price"]
        self.assertEqual(result["origin_date"], "2025-03-16")
        self.assertEqual(origin, round(float(duplicate.iloc[0]["Price"]), 2))
        np.testing.assert_allclose(paths[:, 0], origin)
        self.assertEqual(result["trajectory"].iloc[0]["Est_Auction_Date"], "2025-03-17")
        self.assertTrue(
            all(
                pd.Timestamp(date).weekday() != 6
                for date in result["trajectory"]["Est_Auction_Date"]
            )
        )

        terminal_prices = result["terminal_prices"]
        expected_return = np.mean((terminal_prices / origin - 1) * 100)
        self.assertAlmostEqual(result["expected_D_day_pct"], round(expected_return, 2))
        self.assertEqual(
            result["prob_up_pct"],
            round(float(np.mean(terminal_prices > origin) * 100), 1),
        )
        self.assertEqual(
            result["prob_gain_3pct"],
            round(float(np.mean(terminal_prices >= origin * 1.03) * 100), 1),
        )
        self.assertEqual(
            result["prob_drop_3pct"],
            round(float(np.mean(terminal_prices <= origin * 0.97) * 100), 1),
        )
        self.assertIn("P10_P90_Band_Width_Pct", result["trajectory"])


if __name__ == "__main__":
    unittest.main()
