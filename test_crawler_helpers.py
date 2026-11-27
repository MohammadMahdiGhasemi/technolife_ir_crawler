from __future__ import annotations

import unittest
import json

from bs4 import BeautifulSoup

from product_crawler import (
    next_category_page_url,
    normalized_category_key,
    upsert_product,
)
from technolife_crawler import (
    clean_html_text,
    infer_model_from_title,
    is_product_description,
    extract_product,
    extract_breadcrumbs,
)


class ProductCrawlerHelperTests(unittest.TestCase):
    def test_review_report_separates_embedded_samples_from_full_api(self) -> None:
        from product_crawler import build_review_report

        products = {
            "1": {"rating": {"sample_reviews_extracted": 3}, "reviews": [{}, {}, {}]},
            "2": {"rating": {"sample_reviews_extracted": 0}, "reviews": []},
        }
        report = build_review_report(
            products, api_requested=False, api_attempted=0,
            api_succeeded=0, api_failed=0,
        )
        self.assertEqual(report["sample_reviews"]["products_with_samples"], 1)
        self.assertEqual(report["sample_reviews"]["sample_review_count"], 3)
        self.assertTrue(report["sample_reviews"]["extracted_independently_of_reviews_flag"])
        self.assertFalse(report["full_reviews_api"]["requested"])
        self.assertEqual(report["full_reviews_api"]["products_attempted_this_run"], 0)

    def test_review_report_records_api_attempts(self) -> None:
        from product_crawler import build_review_report

        report = build_review_report(
            {}, api_requested=True, api_attempted=4,
            api_succeeded=3, api_failed=1,
        )
        self.assertTrue(report["full_reviews_api"]["requested"])
        self.assertEqual(report["full_reviews_api"]["products_attempted_this_run"], 4)
        self.assertEqual(report["full_reviews_api"]["products_succeeded_this_run"], 3)
        self.assertEqual(report["full_reviews_api"]["products_failed_this_run"], 1)

    def test_category_key_ignores_trailing_slash_and_query(self) -> None:
        self.assertEqual(
            normalized_category_key("https://technolife.com/category/tools/?sort=price"),
            "https://www.technolife.com/category/tools",
        )
        self.assertIsNone(normalized_category_key("https://example.com/category/tools"))

    def test_only_immediate_next_category_page_is_returned(self) -> None:
        soup = BeautifulSoup(
            '<a href="?page=4">4</a><a href="?page=2">بعدی</a>', "html.parser"
        )
        self.assertEqual(
            next_category_page_url(
                soup,
                "https://www.technolife.com/category/tools?page=1",
                "https://www.technolife.com/category/tools",
            ),
            "https://www.technolife.com/category/tools?page=2",
        )

    def test_invalid_page_query_stops_pagination(self) -> None:
        soup = BeautifulSoup('<a href="?page=2">next</a>', "html.parser")
        self.assertIsNone(
            next_category_page_url(
                soup,
                "https://www.technolife.com/category/tools?page=bad",
                "https://www.technolife.com/category/tools",
            )
        )

    def test_missing_immediate_next_link_stops_pagination(self) -> None:
        soup = BeautifulSoup(
            '<a href="/category/mobile/related?page=2">Adjacent category</a>'
            '<a href="/category/mobile?page=9">Last visible page</a>',
            "html.parser",
        )
        self.assertIsNone(
            next_category_page_url(
                soup,
                "https://www.technolife.com/category/mobile",
                "https://www.technolife.com/category/mobile",
            )
        )

    def test_breadcrumb_extraction_finds_nested_graph(self) -> None:
        payload = {
            "@context": "https://schema.org",
            "@graph": [{
                "@type": "BreadcrumbList",
                "itemListElement": [
                    {"@type": "ListItem", "position": 1,
                     "item": {"@id": "https://www.technolife.com/category/tools",
                              "name": "ابزارآلات"}},
                    {"@type": "ListItem", "position": 2,
                     "item": {"@id": "https://www.technolife.com/category/tools/drills",
                              "name": "دریل"}},
                ],
            }],
        }
        soup = BeautifulSoup('<script type="application/ld+json"></script>', "html.parser")
        soup.select_one('script[type="application/ld+json"]').string = json.dumps(
            payload, ensure_ascii=False
        )
        self.assertEqual(
            extract_breadcrumbs(soup),
            [
                {"name": "ابزارآلات", "url": "https://www.technolife.com/category/tools"},
                {"name": "دریل", "url": "https://www.technolife.com/category/tools/drills"},
            ],
        )

    def test_upsert_refreshes_values_without_erasing_existing_details(self) -> None:
        products = {
            "123": {"product_id": "123", "title": "Old title", "description": "Useful text"}
        }
        product_id = upsert_product(
            products,
            {"product_id": "123", "title": "Updated title", "description": ""},
        )
        self.assertEqual(product_id, "123")
        self.assertEqual(products["123"]["title"], "Updated title")
        self.assertEqual(products["123"]["description"], "Useful text")

    def test_model_inference_handles_farsi_labels_and_avoids_dimensions(self) -> None:
        self.assertEqual(
            infer_model_from_title("\u0645\u06cc\u0646\u06cc \u0641\u0631\u0632 \u0645\u062f\u0644 3130"),
            "3130",
        )
        self.assertEqual(
            infer_model_from_title("\u062f\u0631\u06cc\u0644 12 \u0648\u0644\u062a \u0645\u062f\u0644 RH-2714"),
            "RH-2714",
        )
        self.assertIsNone(
            infer_model_from_title("\u062f\u0631\u06cc\u0644 12 \u0648\u0644\u062a 20 \u0648\u0627\u062a")
        )

    def test_html_text_keeps_paragraph_boundaries(self) -> None:
        value = clean_html_text("<p>First paragraph</p><p>Second paragraph</p>")
        self.assertEqual(value, "First paragraph\nSecond paragraph")

    def test_seo_call_to_action_is_not_a_product_description(self) -> None:
        boilerplate = (
            "خرید محصول برای مشاهده مشخصات و قیمت روز روی لینک بالا بزنید. "
            "این متن صرفا راهنمای رفتن به صفحه محصول است."
        )
        real_description = "شرح فنی محصول با جزئیات کافی درباره کاربرد و ویژگی‌های دستگاه. " * 3
        self.assertFalse(is_product_description(boilerplate))
        self.assertTrue(is_product_description(real_description))

    def test_jsonld_currency_is_preserved_as_source_not_assigned_to_raw_price(self) -> None:
        next_data = {
            "props": {
                "pageProps": {
                    "dehydratedState": {
                        "queries": [
                            {
                                "state": {
                                    "data": {
                                        "product_info": {
                                            "title": "Sample product",
                                            "color_items": [
                                                {"price": 3700000, "discounted_price": 3150000}
                                            ],
                                        }
                                    }
                                }
                            }
                        ]
                    }
                }
            }
        }
        json_ld = {
            "@type": "Product",
            "name": "Sample product",
            "offers": {"@type": "AggregateOffer", "priceCurrency": "IRR", "lowPrice": 3150000},
        }
        soup = BeautifulSoup(
            '<script id="__NEXT_DATA__"></script><script type="application/ld+json"></script>',
            "html.parser",
        )
        soup.select_one("#__NEXT_DATA__").string = json.dumps(next_data)
        soup.select_one('script[type="application/ld+json"]').string = json.dumps(json_ld)
        product = extract_product(soup, "https://www.technolife.com/product-123/")
        self.assertEqual(product["price"]["regular"], 3700000)
        self.assertIsNone(product["price"]["currency"])
        self.assertEqual(product["price"]["source_currency_code"], "IRR")
        self.assertEqual(product["price"]["unit_status"], "unverified_source_metadata")


if __name__ == "__main__":
    unittest.main()
