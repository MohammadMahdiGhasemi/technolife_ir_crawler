from __future__ import annotations

import unittest
import json

from bs4 import BeautifulSoup

from product_crawler import (
    next_category_page_url,
    normalized_category_key,
    upsert_product,
    select_product_ids_for_page,
    category_product_ids_reserved,
    normalize_category,
)
from extract_categories import validate_category_discovery, is_filter_path
from classify_categories import validate_category_records, classify

from technolife_crawler import (
    clean_html_text,
    infer_model_from_title,
    is_product_description,
    extract_product,
    extract_breadcrumbs,
    build_review_headers,
    parse_review_api_result,
    unwrap_graphql_review_result,
    rating_source_conflicts,
    detect_visible_price_unit,
)


class ProductCrawlerHelperTests(unittest.TestCase):
    def test_graphql_response_unwrap_rejects_invalid_or_error_payloads_cleanly(self) -> None:
        with self.assertRaises(RuntimeError):
            unwrap_graphql_review_result([])
        with self.assertRaisesRegex(RuntimeError, "GraphQL error"):
            unwrap_graphql_review_result({"errors": [{"message": "blocked"}]})
        with self.assertRaisesRegex(RuntimeError, "فاقد بخش"):
            unwrap_graphql_review_result({"data": []})

    def test_review_api_parser_accepts_single_objects_and_normalizes_count(self) -> None:
        parsed = parse_review_api_result(
            {
                "results": {
                    "name": "کاربر",
                    "text": "متن نظر",
                    "score": 5,
                    "answers": {"reviewer": "فروشگاه", "body": "پاسخ"},
                },
                "scores": {"score": 5, "percentage": 100},
                "count": "1",
                "average_score": 5,
            },
            requested_limit=500,
        )
        self.assertEqual(parsed["reported_count"], 1)
        self.assertEqual(len(parsed["reviews"]), 1)
        self.assertEqual(parsed["reviews"][0]["replies"][0]["text"], "پاسخ")
        self.assertEqual(parsed["star_distribution"], {"5": 100})

    def test_review_api_referer_uses_the_product_being_crawled(self) -> None:
        headers = build_review_headers(
            "https://www.technolife.com/product-593645/مینی-فرز-رونیکس"
        )
        self.assertIn("product-593645", headers["Referer"])
        self.assertIn("%D9%85%DB%8C%D9%86%DB%8C", headers["Referer"])
        self.assertNotIn("product-512869", headers["Referer"])

    def test_rating_metadata_conflicts_are_reported_without_overriding_primary_values(self) -> None:
        conflicts = rating_source_conflicts(
            {"score_count": 0, "score_avg": 0},
            {"reviewCount": 1, "ratingValue": 5},
        )
        self.assertEqual(len(conflicts), 2)
        self.assertTrue(any("تعداد امتیازها" in item for item in conflicts))
        self.assertTrue(any("میانگین امتیاز" in item for item in conflicts))
        self.assertTrue(all("Next.js" in item and "JSON-LD" in item for item in conflicts))

    def test_rating_metadata_conflict_checker_ignores_matching_or_missing_values(self) -> None:
        self.assertEqual(
            rating_source_conflicts(
                {"score_count": "1", "score_avg": 5},
                {"reviewCount": 1, "ratingValue": "5.0"},
            ),
            [],
        )
        self.assertEqual(
            rating_source_conflicts({"score_count": None}, {"reviewCount": 1}),
            [],
        )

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

    def test_category_quota_counts_pending_product_requests_before_pagination(self) -> None:
        category_url = "https://www.technolife.com/category/tools"
        confirmed = {category_url: {"1", "2"}}
        pending = {
            "3": {category_url},
            "4": {category_url},
            "5": {category_url},
        }
        reserved = category_product_ids_reserved(category_url, confirmed, pending)
        self.assertEqual(reserved, {"1", "2", "3", "4", "5"})
        self.assertEqual(len(reserved), 5)

    def test_debug_product_is_included_even_when_beyond_normal_page_limit(self) -> None:
        links = {str(i): f"https://www.technolife.com/product-{i}/" for i in range(1, 8)}
        selected = select_product_ids_for_page(links, remaining=5, page_limit=5, debug_product_id="7")
        self.assertEqual(selected, ["1", "2", "3", "4", "5", "7"])

    def test_debug_without_id_still_selects_one_product_when_limit_is_reached(self) -> None:
        links = {"10": "https://www.technolife.com/product-10/"}
        selected = select_product_ids_for_page(links, remaining=0, page_limit=0, debug_product_id=None)
        self.assertEqual(selected, ["10"])

    def test_category_key_ignores_trailing_slash_and_query(self) -> None:
        self.assertEqual(
            normalized_category_key("https://technolife.com/category/tools/?sort=price"),
            "https://www.technolife.com/category/tools",
        )
        self.assertIsNone(normalized_category_key("https://example.com/category/tools"))

    def test_category_crawl_refuses_to_overwrite_outputs_after_empty_or_homepage_only_run(self) -> None:
        with self.assertRaises(RuntimeError):
            validate_category_discovery([], pages_processed=0)
        with self.assertRaises(RuntimeError):
            validate_category_discovery(
                [{"url": f"https://www.technolife.com/category/{i}"} for i in range(20)],
                pages_processed=1,
            )
        with self.assertRaises(RuntimeError):
            validate_category_discovery(
                [{"url": "https://www.technolife.com/category/tools"}],
                pages_processed=3000,
            )

    def test_category_crawler_excludes_all_known_facets_but_retains_type_and_gender_for_review(self) -> None:
        for segment in ("weight-10", "material-steel", "voltage-220", "power-500", "feature-anc", "condition-new", "warranty-18", "seller-techno", "availability-in-stock"):
            with self.subTest(segment=segment):
                self.assertTrue(is_filter_path(f"https://www.technolife.com/category/tools/{segment}"))
        self.assertFalse(is_filter_path("https://www.technolife.com/category/tools/type-built-in"))
        self.assertFalse(is_filter_path("https://www.technolife.com/category/tools/gender-men"))

    def test_category_crawl_accepts_nonempty_recursive_discovery(self) -> None:
        categories = [
            {"url": "https://www.technolife.com/category/tools"},
            {"url": "https://www.technolife.com/category/tools/drills"},
        ]
        validate_category_discovery(categories, pages_processed=2)

    def test_classifier_rejects_external_hosts_even_with_manual_override(self) -> None:
        result = classify(
            {"name": "fake", "url": "https://evil.example/category/tools", "depth": 1},
            {"https://evil.example/category/tools": "category"},
        )
        self.assertEqual(result[0], "unknown")
        self.assertEqual(result[1], "invalid_or_non_category_url")

    def test_classifier_refuses_to_overwrite_outputs_with_empty_source(self) -> None:
        with self.assertRaises(ValueError):
            validate_category_records([])
        with self.assertRaises(ValueError):
            validate_category_records([None])
        validate_category_records([{"url": "https://www.technolife.com/category/tools"}])

    def test_category_normalization_rejects_nested_non_category_paths(self) -> None:
        self.assertIsNone(
            normalize_category({"name": "invalid", "url": "https://www.technolife.com/foo/category/tools"})
        )

    def test_category_normalization_accepts_case_insensitive_host(self) -> None:
        category = normalize_category({"name": "tools", "url": "https://WWW.TECHNOLIFE.COM/category/tools/"})
        self.assertIsNotNone(category)
        self.assertEqual(category["url"], "https://www.technolife.com/category/tools")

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

    def test_upsert_preserves_complete_reviews_when_refresh_has_only_samples(self) -> None:
        complete_reviews = [{"text": f"نظر {index}"} for index in range(40)]
        products = {
            "123": {
                "product_id": "123",
                "reviews": complete_reviews,
                "review_extraction": {"status": "success", "is_complete": True},
                "rating": {"extracted_review_count": 40, "review_count": 40},
            }
        }
        upsert_product(
            products,
            {
                "product_id": "123",
                "reviews": [{"text": "نمونه HTML"} for _ in range(10)],
                "rating": {"sample_reviews_extracted": 10, "extracted_review_count": 10},
            },
        )
        self.assertEqual(products["123"]["reviews"], complete_reviews)
        self.assertTrue(products["123"]["review_extraction"]["is_complete"])
        self.assertEqual(products["123"]["rating"]["extracted_review_count"], 40)

    def test_upsert_preserves_complete_reviews_when_api_refresh_is_partial(self) -> None:
        complete_reviews = [{"text": f"نظر {index}"} for index in range(40)]
        products = {
            "123": {
                "product_id": "123",
                "reviews": complete_reviews,
                "review_extraction": {"status": "success", "is_complete": True},
                "rating": {"extracted_review_count": 40},
            }
        }
        upsert_product(
            products,
            {
                "product_id": "123",
                "reviews": [{"text": "نظر ناقص"}],
                "review_extraction": {"status": "partial", "is_complete": False},
                "rating": {"extracted_review_count": 1},
            },
        )
        self.assertEqual(products["123"]["reviews"], complete_reviews)
        self.assertTrue(products["123"]["review_extraction"]["is_complete"])
        self.assertEqual(products["123"]["rating"]["extracted_review_count"], 40)

    def test_upsert_clears_stale_currency_when_new_source_unit_is_unverified(self) -> None:
        products = {
            "123": {
                "product_id": "123",
                "price": {"regular": 1000, "currency": "IRR"},
            }
        }
        upsert_product(
            products,
            {
                "product_id": "123",
                "price": {
                    "regular": 1000,
                    "discounted": 800,
                    "currency": None,
                    "currency_code": None,
                    "source_currency_code": "IRR",
                    "unit_status": "unverified_source_metadata",
                },
            },
        )
        self.assertIsNone(products["123"]["price"]["currency"])
        self.assertIsNone(products["123"]["price"]["currency_code"])
        self.assertEqual(products["123"]["price"]["source_currency_code"], "IRR")

    def test_upsert_refreshes_existing_nonempty_description(self) -> None:
        products = {
            "593645": {
                "product_id": "593645",
                "title": "مینی فرز صنعتی رونیکس مدل 3130",
                "description": None,
            }
        }
        upsert_product(
            products,
            {
                "product_id": "593645",
                "title": "مینی فرز صنعتی رونیکس مدل 3130",
                "description": "توضیحات واقعی محصول که از بخش سایر توضیحات استخراج شده است.",
            },
        )
        self.assertEqual(
            products["593645"]["description"],
            "توضیحات واقعی محصول که از بخش سایر توضیحات استخراج شده است.",
        )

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

    def test_product_description_is_extracted_from_other_details_in_product_info(self) -> None:
        description = (
            "ترکیب موتور قدرتمند ۷۲۰ وات و بدنه سبک این دستگاه باعث شده است "
            "کاربر بتواند برای مدت طولانی از ابزار استفاده کند. "
            "طراحی ارگونومیک و تجهیزات همراه نیز کاربری آن را آسان‌تر می‌کند."
        )
        html = f"""
        <html><head><title>خرید محصول با قیمت روز</title></head><body>
          <div id="product-info">
            <ul>
              <li>
                <p>ابعاد:</p><p>30x7x10 سانتی متر</p>
              </li>
              <li>
                <p>سایر توضیحات :</p><p>{description}</p>
              </li>
            </ul>
          </div>
          <script type="application/ld+json">{{
            "@type":"Product",
            "name":"مینی فرز صنعتی رونیکس مدل 3130",
            "description":"قیمت و خرید مینی فرز صنعتی رونیکس مدل 3130 با ارسال سریع و ضمانت"
          }}</script>
        </body></html>
        """
        product = extract_product(
            BeautifulSoup(html, "html.parser"),
            "https://www.technolife.com/product-593645/sample",
        )
        self.assertEqual(product["description"], description)
        self.assertNotIn("ابعاد", product["description"])
        self.assertNotIn("قیمت و خرید", product["description"])

    def test_product_description_does_not_fall_back_to_generic_seo_copy(self) -> None:
        html = """
        <html><head><title>خرید محصول</title></head><body>
          <div id="product-info"><ul><li><p>ابعاد:</p><p>30 سانتی متر</p></li></ul></div>
          <script type="application/ld+json">{
            "@type":"Product",
            "name":"محصول نمونه",
            "description":"برای خرید محصول با قیمت روز و ارسال سریع، مشخصات را در سایت مشاهده کنید. این متن صرفاً معرفی فروشگاهی است."
          }</script>
        </body></html>
        """
        product = extract_product(
            BeautifulSoup(html, "html.parser"),
            "https://www.technolife.com/product-123/sample",
        )
        self.assertIsNone(product["description"])

    def test_product_id_is_not_guessed_from_arbitrary_sku_or_query_text(self) -> None:
        html = """
        <html><body><script type="application/ld+json">{
          "@type":"Product", "name":"محصول نمونه", "sku":"AB123"
        }</script></body></html>
        """
        product = extract_product(
            BeautifulSoup(html, "html.parser"),
            "https://www.technolife.com/item/sample?ref=product-999",
        )
        self.assertIsNone(product["product_id"])

    def test_product_title_prefers_h1_over_seo_page_title(self) -> None:
        html = """
        <html><head><title>خرید محصول نمونه با قیمت روز</title></head><body>
          <h1>محصول نمونه مدل X100</h1>
        </body></html>
        """
        product = extract_product(
            BeautifulSoup(html, "html.parser"),
            "https://www.technolife.com/product-777/sample",
        )
        self.assertEqual(product["title"], "محصول نمونه مدل X100")

    def test_product_id_is_not_falsely_defaulted_for_unidentified_url(self) -> None:
        html = """
        <html><body>
          <script type="application/ld+json">{
            "@type":"Product", "name":"محصول نمونه", "sku":"TLP-98765"
          }</script>
        </body></html>
        """
        product = extract_product(
            BeautifulSoup(html, "html.parser"),
            "https://www.technolife.com/item/sample",
        )
        self.assertEqual(product["product_id"], "98765")

    def test_jsonld_single_image_and_single_review_objects_are_normalized(self) -> None:
        html = """
        <html><head><title>محصول آزمایشی</title></head><body>
          <script type="application/ld+json">{
            "@type":"Product",
            "name":"محصول آزمایشی",
            "brand":"برند نمونه",
            "image":"/images/product.jpg",
            "review":{
              "@type":"Review",
              "author":"کاربر نمونه",
              "reviewBody":"این محصول برای آزمون استخراج داده ثبت شده است.",
              "reviewRating":{"ratingValue":5}
            }
          }</script>
        </body></html>
        """
        product = extract_product(
            BeautifulSoup(html, "html.parser"),
            "https://www.technolife.com/product-987/sample",
        )
        self.assertEqual(
            product["images"], ["https://www.technolife.com/images/product.jpg"]
        )
        self.assertEqual(product["brand"]["name"], "برند نمونه")
        self.assertEqual(len(product["reviews"]), 1)
        self.assertEqual(product["reviews"][0]["author"], "کاربر نمونه")
        self.assertEqual(product["reviews"][0]["rating"], 5)

    def test_malformed_next_data_does_not_break_jsonld_extraction(self) -> None:
        html = """
        <html><head><title>محصول آزمایشی</title></head><body>
          <script id="__NEXT_DATA__" type="application/json">[]</script>
          <script type="application/ld+json">{
            "@type":"Product", "name":"محصول آزمایشی"
          }</script>
        </body></html>
        """
        product = extract_product(
            BeautifulSoup(html, "html.parser"),
            "https://www.technolife.com/product-321/sample",
        )
        self.assertEqual(product["title"], "محصول آزمایشی")
        self.assertEqual(product["product_id"], "321")

    def test_malformed_optional_next_data_collections_are_ignored_safely(self) -> None:
        next_data = {
            "props": {"pageProps": {"dehydratedState": {"queries": [{
                "state": {"data": {
                    "product_info": {
                        "title": "محصول آزمایشی",
                        "brand": "برند نمونه",
                        "category": "ابزار",
                        "color_items": [None],
                    },
                    "seller_items_component": [None, "invalid"],
                    "configurations_component": [None, "invalid"],
                    "sample_comments": [None, "invalid"],
                }}
            }]}}}
        }
        soup = BeautifulSoup('<script id="__NEXT_DATA__"></script>', "html.parser")
        soup.select_one("#__NEXT_DATA__").string = json.dumps(next_data, ensure_ascii=False)
        product = extract_product(soup, "https://www.technolife.com/product-654/sample")
        self.assertEqual(product["title"], "محصول آزمایشی")
        self.assertEqual(product["brand"]["name"], "برند نمونه")
        self.assertEqual(product["category"], "ابزار")
        self.assertEqual(product["offers"], [])
        self.assertEqual(product["specifications"], [])
        self.assertEqual(product["reviews"], [])

    def test_missing_next_data_price_fields_fall_back_to_jsonld_prices(self) -> None:
        next_data = {
            "props": {"pageProps": {"dehydratedState": {"queries": [{
                "state": {"data": {"product_info": {
                    "title": "محصول آزمایشی",
                    "color_items": [{"price": None, "discounted_price": None, "color": "مشکی"}],
                }}}
            }]}}}
        }
        html = (
            '<html><body><script id="__NEXT_DATA__"></script>'
            '<script type="application/ld+json">'
            '{"@type":"Product","name":"محصول آزمایشی",'
            '"offers":{"@type":"AggregateOffer","priceCurrency":"IRR",'
            '"highPrice":1000,"lowPrice":800}}'
            '</script><meta name="keywords"></body></html>'
        )
        soup = BeautifulSoup(html, "html.parser")
        soup.select_one("#__NEXT_DATA__").string = json.dumps(next_data, ensure_ascii=False)
        product = extract_product(soup, "https://www.technolife.com/product-444/sample")
        self.assertEqual(product["price"]["regular"], 1000)
        self.assertEqual(product["price"]["discounted"], 800)
        self.assertEqual(product["color"], "مشکی")
        self.assertEqual(product["seo"]["meta_keywords"], [])

    def test_visible_primary_price_label_verifies_toman_without_trusting_jsonld_currency(self) -> None:
        next_data = {
            "props": {"pageProps": {"dehydratedState": {"queries": [{
                "state": {"data": {"product_info": {
                    "title": "محصول آزمایشی",
                    "color_items": [{"price": 1000000, "discounted_price": 800000}],
                }}}
            }]}}}
        }
        json_ld = {
            "@type": "Product",
            "name": "محصول آزمایشی",
            "offers": {"@type": "AggregateOffer", "priceCurrency": "IRR", "lowPrice": 800000},
        }
        soup = BeautifulSoup(
            '<html><body><script id="__NEXT_DATA__"></script>'
            '<script type="application/ld+json"></script>'
            '<div>1,000,000 800,000 تومان</div></body></html>',
            "html.parser",
        )
        soup.select_one("#__NEXT_DATA__").string = json.dumps(next_data, ensure_ascii=False)
        soup.select_one('script[type="application/ld+json"]').string = json.dumps(json_ld)
        product = extract_product(soup, "https://www.technolife.com/product-123/")
        self.assertEqual(product["price"]["currency"], "تومان")
        self.assertIsNone(product["price"]["currency_code"])
        self.assertEqual(product["price"]["source_currency_code"], "IRR")
        self.assertEqual(product["price"]["unit_status"], "verified_source_display_unit")
        self.assertTrue(any("JSON-LD" in note and "تومان" in note for note in product["data_quality_notes"]))

    def test_visible_price_unit_accepts_persian_digits_and_prefix_labels(self) -> None:
        soup = BeautifulSoup(
            '<html><body><p>تومان ۸۰۰٬۰۰۰</p></body></html>',
            "html.parser",
        )
        self.assertEqual(detect_visible_price_unit(soup, 1000000, 800000), "تومان")

    def test_visible_price_unit_is_not_inferred_from_unrelated_currency_mentions(self) -> None:
        soup = BeautifulSoup(
            '<html><body><p>اعتبار خرید 300 میلیون تومان</p>'
            '<p>قیمت محصول 800,000</p></body></html>',
            "html.parser",
        )
        self.assertIsNone(detect_visible_price_unit(soup, 1000000, 800000))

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
