import unittest

import pandas as pd

from dashboard_charts import (
    build_forecast_figure,
    build_price_figure,
    build_terminal_distribution_figure,
    build_theme_css,
    theme_palette,
)


def _daily_data():
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03"]
            ),
            "Price": [1000.0, 1010.0, 1005.0],
        }
    )


def _forecast():
    return {
        "origin_date": pd.Timestamp("2025-01-03"),
        "origin_price": 1005.0,
        "trajectory": pd.DataFrame(
            {
                "Est_Auction_Date": pd.to_datetime(
                    ["2025-01-06", "2025-01-07"]
                ),
                "P10_Bearish": [990.0, 980.0],
                "P25_Lower": [998.0, 992.0],
                "P50_Median": [1010.0, 1015.0],
                "P75_Upper": [1020.0, 1030.0],
                "P90_Bullish": [1030.0, 1050.0],
            }
        ),
        "sample_paths": [
            [1005.0, 1012.0, 1018.0],
            [1005.0, 995.0, 990.0],
        ],
        "terminal_p10": 990.0,
        "terminal_p50": 1004.0,
        "terminal_p90": 1030.0,
    }


class DashboardChartTests(unittest.TestCase):
    def test_theme_builders_support_light_and_dark_modes(self):
        dark = theme_palette("dark")
        light = theme_palette("light")

        self.assertEqual(dark["template"], "plotly_dark")
        self.assertEqual(light["template"], "plotly_white")
        self.assertIn(dark["background"], build_theme_css("dark"))
        self.assertIn(light["background"], build_theme_css("light"))

    def test_price_chart_exposes_hover_values_and_lookback(self):
        figure = build_price_figure(_daily_data(), 2, "light")
        dark_figure = build_price_figure(_daily_data(), 2, "dark")

        self.assertEqual(list(figure.data[0].y), [1010.0, 1005.0])
        self.assertIn("VWAP", figure.data[0].hovertemplate)
        self.assertEqual(figure.layout.paper_bgcolor, "#f2f5f8")
        self.assertEqual(dark_figure.layout.paper_bgcolor, "#0b1117")

    def test_forecast_chart_includes_quantiles_and_sample_paths(self):
        figure = build_forecast_figure(
            _daily_data(), _forecast(), 3, "dark", sample_path_limit=1
        )

        trace_names = [trace.name for trace in figure.data]
        self.assertIn("P10", trace_names)
        self.assertIn("P25", trace_names)
        self.assertIn("P50", trace_names)
        self.assertIn("P75", trace_names)
        self.assertIn("P90", trace_names)
        self.assertIn("Sample path 1", trace_names)
        self.assertNotIn("Sample path 2", trace_names)

    def test_terminal_distribution_shows_samples_and_percentiles(self):
        figure = build_terminal_distribution_figure(_forecast(), "light")

        self.assertEqual(figure.data[0].type, "histogram")
        self.assertEqual(len(figure.data), 4)
        self.assertIn("P50", figure.data[2].name)

    def test_forecast_animation_reveals_steps_with_plotly_frames(self):
        figure = build_forecast_figure(
            _daily_data(),
            _forecast(),
            3,
            "dark",
            animate=True,
        )

        self.assertEqual([frame.name for frame in figure.frames], ["t+1", "t+2"])
        self.assertEqual(len(figure.layout.updatemenus[0].buttons), 2)
        self.assertEqual(len(figure.layout.sliders[0].steps), 2)
        self.assertTrue(all(len(trace.x) == 2 for trace in figure.frames[0].data))

    def test_progressive_forecast_keeps_axes_fixed_while_revealing_steps(self):
        first_step = build_forecast_figure(
            _daily_data(),
            _forecast(),
            3,
            "light",
            visible_steps=1,
            revision_key="draw-1",
        )
        full_forecast = build_forecast_figure(
            _daily_data(),
            _forecast(),
            3,
            "light",
            visible_steps=2,
            revision_key="draw-1",
        )

        self.assertEqual(len(first_step.data[1].x), 2)
        self.assertEqual(len(full_forecast.data[1].x), 3)
        self.assertEqual(
            first_step.layout.xaxis.range,
            full_forecast.layout.xaxis.range,
        )
        self.assertEqual(
            first_step.layout.yaxis.range,
            full_forecast.layout.yaxis.range,
        )


if __name__ == "__main__":
    unittest.main()
