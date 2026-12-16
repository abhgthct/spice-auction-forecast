import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import pandas as pd
import requests

from live_sources import (
    aggregate_intraday_auction_price,
    classify_cardamom_news,
    clear_intraday_auction_price_cache,
    fetch_agro_news,
    fetch_live_spices_board,
    fetch_intraday_auction_price,
    is_cardamom_related,
    load_cached_intraday_auction_price,
    parse_youtube_streams,
)


def _lockup_video(video_id, badge_text, badge_style, published):
    return {
        "contentId": video_id,
        "metadata": {
            "lockupMetadataViewModel": {
                "title": {"content": "Spices Board Auction"},
                "metadata": {
                    "contentMetadataViewModel": {
                        "metadataRows": [
                            {
                                "metadataParts": [
                                    {"text": {"content": "23k"}},
                                    {"text": {"content": published}},
                                ]
                            }
                        ]
                    }
                },
            }
        },
        "contentImage": {
            "thumbnailViewModel": {
                "overlays": [
                    {
                        "thumbnailBottomOverlayViewModel": {
                            "badges": [
                                {
                                    "thumbnailBadgeViewModel": {
                                        "text": badge_text,
                                        "badgeStyle": badge_style,
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        },
    }


def _page(*videos):
    cards = [
        {"richItemRenderer": {"content": {"lockupViewModel": video}}}
        for video in videos
    ]
    return "var ytInitialData = " + json.dumps({"items": cards}) + ";"


class YouTubeStreamParsingTests(unittest.TestCase):
    def test_selects_live_stream_ahead_of_archives(self):
        archive = _lockup_video(
            "abcdefghijk", "3:30:06", "THUMBNAIL_OVERLAY_BADGE_STYLE_DEFAULT", ""
        )
        live = _lockup_video(
            "lmnopqrstuv", "LIVE", "THUMBNAIL_OVERLAY_BADGE_STYLE_LIVE", ""
        )

        result = parse_youtube_streams(_page(archive, live))

        self.assertEqual(result.video.video_id, "lmnopqrstuv")
        self.assertTrue(result.video.is_live)

    def test_skips_upcoming_and_falls_back_to_newest_archive(self):
        upcoming = _lockup_video(
            "12345678901",
            "UPCOMING",
            "THUMBNAIL_OVERLAY_BADGE_STYLE_LIVE_UPCOMING",
            "Scheduled",
        )
        newest = _lockup_video(
            "abcdefghijk",
            "3:30:06",
            "THUMBNAIL_OVERLAY_BADGE_STYLE_DEFAULT",
            "Streamed 1 hr ago",
        )
        older = _lockup_video(
            "lmnopqrstuv",
            "3:00:00",
            "THUMBNAIL_OVERLAY_BADGE_STYLE_DEFAULT",
            "Streamed yesterday",
        )

        result = parse_youtube_streams(_page(upcoming, newest, older))

        self.assertEqual(result.video.video_id, "abcdefghijk")
        self.assertFalse(result.video.is_live)
        self.assertEqual(result.video.published, "Streamed 1 hr ago")

    def test_supports_legacy_video_renderer_live_badge(self):
        video = {
            "videoRenderer": {
                "videoId": "abcdefghijk",
                "title": {"simpleText": "Live auction"},
                "badges": [
                    {
                        "metadataBadgeRenderer": {
                            "style": "BADGE_STYLE_TYPE_LIVE_NOW",
                            "label": "LIVE",
                        }
                    }
                ],
            }
        }
        page = "var ytInitialData = " + json.dumps({"items": [video]}) + ";"

        result = parse_youtube_streams(page)

        self.assertEqual(result.video.video_id, "abcdefghijk")
        self.assertTrue(result.video.is_live)

    def test_unrecognized_markup_returns_a_safe_message(self):
        result = parse_youtube_streams("<html>consent required</html>")

        self.assertIsNone(result.video)
        self.assertTrue(result.message)


class IntradayAuctionPriceTests(unittest.TestCase):
    def test_spices_board_retries_then_falls_back_to_small_cardamom_page(self):
        response = type(
            "Response",
            (),
            {
                "text": """
                    <table>
                      <thead><tr>
                        <th>Date</th><th>Auctioneer</th><th>No.of Lots</th>
                        <th>Total Qty Arrived (Kgs)</th><th>Qty Sold (Kgs)</th>
                        <th>MaxPrice (Rs./Kg)</th><th>MinPrice (Rs./Kg)</th>
                        <th>Avg.Price (Rs./Kg)</th>
                      </tr></thead>
                      <tbody><tr>
                        <td>15-Dec-2026</td><td>Alpha Traders</td><td>1</td>
                        <td>10</td><td>8</td><td>200</td><td>150</td><td>175</td>
                      </tr></tbody>
                    </table>
                """,
                "raise_for_status": lambda self: None,
            },
        )()
        with patch(
            "live_sources.requests.get",
            side_effect=[
                requests.Timeout("first request timed out"),
                requests.exceptions.SSLError("certificate handshake failed"),
                response,
            ],
        ) as get, patch("live_sources.sleep"):
            rows = fetch_live_spices_board()

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.iloc[0]["Date"], "2026-12-15")
        self.assertEqual(get.call_count, 3)
        full_page_url = (
            "https://www.indianspices.com/marketing/price/domestic/"
            "daily-price.html"
        )
        small_page_url = (
            "https://www.indianspices.com/marketing/price/domestic/"
            "daily-price-small.html"
        )
        self.assertEqual(get.call_args_list[0].args[0], full_page_url)
        self.assertEqual(get.call_args_list[1].args[0], full_page_url)
        self.assertEqual(get.call_args_list[2].args[0], small_page_url)
        for call in get.call_args_list:
            self.assertEqual(call.kwargs["timeout"], 15)
            self.assertIn("Mozilla/5.0", call.kwargs["headers"]["User-Agent"])
            self.assertIn("text/html", call.kwargs["headers"]["Accept"])

    def test_latest_date_price_is_weighted_by_sold_quantity(self):
        rows = pd.DataFrame(
            {
                "Date": ["2025-01-02", "2025-01-03", "2025-01-03"],
                "Auctioneer": ["A", "B", "C"],
                "No_of_Lots": [1, 2, 3],
                "Qty_Arrived_Kg": [10, 10, 30],
                "Qty_Sold_Kg": [10, 2, 6],
                "Max_Price": [100, 200, 300],
                "Min_Price": [100, 100, 100],
                "Avg_Price": [100, 100, 200],
            }
        )

        snapshot = aggregate_intraday_auction_price(rows)

        self.assertEqual(snapshot["date"], "2025-01-03")
        self.assertAlmostEqual(snapshot["price"], 175.0)
        self.assertEqual(snapshot["row"]["Qty_Sold"], 8)
        self.assertIn("running VWAP", snapshot["provenance"])

    def test_intraday_fetch_cache_is_keyed_by_data_mtime(self):
        rows = pd.DataFrame(
            {
                "Date": ["2025-01-03"],
                "Auctioneer": ["A"],
                "No_of_Lots": [1],
                "Qty_Arrived_Kg": [10],
                "Qty_Sold_Kg": [10],
                "Max_Price": [100],
                "Min_Price": [100],
                "Avg_Price": [100],
            }
        )
        cache_key = time.time_ns()
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "live_sources.INTRADAY_CACHE_PATH",
                Path(temp_dir) / "latest_intraday_cache.json",
            ):
                clear_intraday_auction_price_cache()
                with patch(
                    "live_sources.fetch_live_spices_board",
                    return_value=rows,
                ) as fetch:
                    first = fetch_intraday_auction_price(cache_key)
                    first["row"]["Price"] = -1
                    second = fetch_intraday_auction_price(cache_key)
                    updated = fetch_intraday_auction_price(cache_key + 1)

        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(second["price"], 100)
        self.assertEqual(updated["price"], 100)

    def test_successful_live_price_persists_and_survives_timeout(self):
        rows = pd.DataFrame(
            {
                "Date": ["2026-12-15"],
                "Auctioneer": ["A"],
                "No_of_Lots": [1],
                "Qty_Arrived_Kg": [10],
                "Qty_Sold_Kg": [10],
                "Max_Price": [100],
                "Min_Price": [100],
                "Avg_Price": [100],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "data" / "latest_intraday_cache.json"
            with patch("live_sources.INTRADAY_CACHE_PATH", cache_path):
                clear_intraday_auction_price_cache()
                with patch(
                    "live_sources.fetch_live_spices_board",
                    return_value=rows,
                ):
                    live = fetch_intraday_auction_price(101)

                self.assertTrue(cache_path.is_file())
                self.assertEqual(
                    load_cached_intraday_auction_price()["date"],
                    "2026-12-15",
                )

                clear_intraday_auction_price_cache()
                with patch(
                    "live_sources.fetch_live_spices_board",
                    side_effect=RuntimeError("temporary network outage"),
                ):
                    fallback = fetch_intraday_auction_price(102)

                self.assertEqual(fallback["date"], live["date"])
                self.assertEqual(fallback["price"], live["price"])
                self.assertTrue(fallback["stale_fallback"])

                clear_intraday_auction_price_cache()
                older_rows = rows.copy()
                older_rows["Date"] = "2026-12-14"
                with patch(
                    "live_sources.fetch_live_spices_board",
                    return_value=older_rows,
                ):
                    retained = fetch_intraday_auction_price(103)

                self.assertEqual(retained["date"], "2026-12-15")
                self.assertTrue(retained["stale_fallback"])


class CardamomNewsFilterTests(unittest.TestCase):
    def test_requires_an_explicit_cardamom_reference(self):
        self.assertTrue(
            is_cardamom_related(
                "Small cardamom prices rise in Kerala",
                "The latest auction saw higher prices.",
            )
        )
        self.assertTrue(is_cardamom_related("Elaichi exports increase"))
        self.assertTrue(is_cardamom_related("Elakkai harvest update"))
        self.assertFalse(is_cardamom_related("Pepper prices rise in Kerala"))
        self.assertFalse(
            is_cardamom_related(
                "Monsoon outlook improves",
                "Agriculture and commodity markets expected to benefit.",
            )
        )

    def test_feed_fetch_drops_non_cardamom_headlines(self):
        rss = b"""<?xml version="1.0"?>
        <rss><channel>
          <item>
            <title>Cardamom auction prices rise in Idukki</title>
            <link>https://example.test/cardamom</link>
            <description>Growers report stronger demand.</description>
            <pubDate>Tue, 10 Jun 2025 10:00:00 GMT</pubDate>
          </item>
          <item>
            <title>Pepper exports increase</title>
            <link>https://example.test/pepper</link>
            <description>Trade demand improved.</description>
            <pubDate>Tue, 10 Jun 2025 09:00:00 GMT</pubDate>
          </item>
        </channel></rss>"""

        class FakeResponse:
            content = rss

            def raise_for_status(self):
                return None

        with patch("live_sources.requests.get", return_value=FakeResponse()):
            items, errors = fetch_agro_news()

        self.assertEqual([item["title"] for item in items], [
            "Cardamom auction prices rise in Idukki"
        ])
        self.assertEqual(errors, [])

    def test_classifies_local_and_international_cardamom_stories(self):
        self.assertEqual(
            classify_cardamom_news(
                "Idukki cardamom auction prices",
                source="The Hindu",
            ),
            "Local (India / Auctions)",
        )
        self.assertEqual(
            classify_cardamom_news(
                "Guatemala cardamom exports increase",
            ),
            "International / Trade",
        )


if __name__ == "__main__":
    unittest.main()
