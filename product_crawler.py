"""
کراول چندمحصولی تکنولایف بر پایه استخراج‌گر تمرین اول.

پیش‌نیاز:
    فایل technolife_crawler.py و پوشه categories/classified/ در کنار این فایل باشند.

اجرای آزمایشی (۵ محصول از اولین دسته):
    python product_crawler.py

اجرای آزمایشی برای یک دسته مشخص:
    python product_crawler.py --category-url "https://www.technolife.com/category/..."

اجرای همه دسته‌ها با سقف ۱۰۰ محصول برای هر دسته:
    python product_crawler.py --all-categories --limit 100

دریافت نظرات کامل API (برای مرحله نهایی؛ پرهزینه‌تر):
    python product_crawler.py --all-categories --limit 100 --reviews

خروجی‌ها در products/ ذخیره می‌شوند.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from crawlee.crawlers import BeautifulSoupCrawler, BeautifulSoupCrawlingContext

# Reuse the tested extraction logic from the first exercise.
from technolife_crawler import extract_product, enrich_product_with_all_reviews


PROJECT_DIR = Path(__file__).resolve().parent
CATEGORY_FILE = PROJECT_DIR / "categories" / "classified" / "real_categories.json"
OUTPUT_DIR = PROJECT_DIR / "products"
PRODUCTS_FILE = OUTPUT_DIR / "products.json"
RELATIONS_FILE = OUTPUT_DIR / "product_categories.json"
REPORT_FILE = OUTPUT_DIR / "crawl_report.json"
FAILED_FILE = OUTPUT_DIR / "failed_categories.json"

BASE_HOST = "www.technolife.com"
PRODUCT_URL_PATTERN = re.compile(r"/product-(\d+)(?:/|$)", re.IGNORECASE)

DEFAULT_LIMIT = 5
MAX_CONCURRENCY = 3
REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 2


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def normalized_category_key(url: str) -> str | None:
    absolute = urljoin("https://www.technolife.com/", url)
    parsed = urlparse(absolute)
    if parsed.netloc.lower() not in {BASE_HOST, "technolife.com"}:
        return None
    if not parsed.path.rstrip("/").lower().startswith("/category/"):
        return None
    return f"https://www.technolife.com{parsed.path.rstrip('/').lower()}"


def merge_product_data(existing: dict[str, Any], extracted: dict[str, Any]) -> dict[str, Any]:
    """Refresh a record without replacing useful stored values with blanks."""
    merged = dict(existing)
    for key, value in extracted.items():
        previous = merged.get(key)
        if isinstance(previous, dict) and isinstance(value, dict):
            merged_value = merge_product_data(previous, value)
            if key == "price" and value.get("unit_status") not in (None, "verified_source_display_unit"):
                # Do not retain a stale currency assertion from an older schema
                # when the current extractor explicitly marks the unit unknown.
                merged_value["currency"] = None
                merged_value["currency_code"] = None
            merged[key] = merged_value
        elif value not in (None, "", [], {}):
            merged[key] = value
        elif key not in merged:
            merged[key] = value
    return merged


def upsert_product(products: dict[str, dict[str, Any]], extracted: dict[str, Any]) -> str:
    product_id = str(extracted.get("product_id") or "")
    if not product_id:
        raise ValueError("Product record has no product_id")
    previous = products.get(product_id)
    if not previous:
        products[product_id] = extracted
        return product_id

    merged = merge_product_data(previous, extracted)
    previous_review_state = previous.get("review_extraction") or {}
    refreshed_review_state = extracted.get("review_extraction") or {}
    if (
        previous_review_state.get("is_complete") is True
        and refreshed_review_state.get("is_complete") is not True
    ):
        # Embedded HTML samples or a failed/partial API refresh must never
        # downgrade a previously verified complete review collection.
        if isinstance(previous.get("reviews"), list):
            merged["reviews"] = previous["reviews"]
        merged["review_extraction"] = previous_review_state
        previous_rating = previous.get("rating") or {}
        merged_rating = merged.setdefault("rating", {})
        for field in ("extracted_review_count", "star_distribution"):
            if field in previous_rating:
                merged_rating[field] = previous_rating[field]

    products[product_id] = merged
    return product_id


def collect_pagination_debug(soup: Any, current_url: str, category_url: str) -> dict[str, Any]:
    """Collect pagination-related anchors without changing crawl behavior."""
    candidates: list[dict[str, Any]] = []

    for anchor in soup.select("a[href]"):
        href = anchor.get("href", "")
        classes = anchor.get("class", [])
        rel = anchor.get("rel", [])
        link_text = anchor.get_text(" ", strip=True)
        aria_label = anchor.get("aria-label")
        absolute_url = urljoin(current_url, href)

        marker_text = " ".join(
            [
                str(link_text or ""),
                str(aria_label or ""),
                " ".join(str(item) for item in classes),
                " ".join(str(item) for item in rel),
                href,
            ]
        ).lower()
        has_page_query = "page" in parse_qs(urlparse(absolute_url).query)
        looks_like_pagination = any(
            token in marker_text
            for token in (
                "pagination", "paginate", "page-item", "page-link",
                "next", "بعدی", "صفحه", "»", "›", "→",
            )
        )
        if has_page_query or looks_like_pagination:
            candidates.append(
                {
                    "href": href,
                    "absolute_url": absolute_url,
                    "text": link_text,
                    "rel": list(rel) if isinstance(rel, (list, tuple)) else rel,
                    "aria_label": aria_label,
                    "class": list(classes) if isinstance(classes, (list, tuple)) else classes,
                }
            )

    detected_next_url = next_category_page_url(soup, current_url, category_url)
    title_tag = getattr(soup, "title", None)
    return {
        "current_url": current_url,
        "category_url": category_url,
        "page_title": title_tag.get_text(" ", strip=True) if title_tag else None,
        "anchor_count": len(soup.select("a[href]")),
        "pagination_candidate_count": len(candidates),
        "pagination_candidates": candidates,
        "next_url_detected_by_current_helper": detected_next_url,
    }


def build_product_html_debug_record(
    soup: Any,
    product_url: str,
    product_id: str,
    response_status: int | None = None,
    response_url: str | None = None,
) -> dict[str, Any]:
    """Build metadata for the raw HTML captured from a product detail page."""
    title_tag = getattr(soup, "title", None)
    return {
        "product_id": str(product_id),
        "product_url": product_url,
        "response_url": response_url or product_url,
        "response_status": response_status,
        "page_title": title_tag.get_text(" ", strip=True) if title_tag else None,
        "html_character_count": len(str(soup)),
        "html_file": f"product_{product_id}_crawlee.html",
    }


def next_category_page_url(soup: Any, current_url: str, category_url: str) -> str | None:
    """Find the explicit immediate next page for this exact category.

    If the URL has no page query, use the active numeric pagination button
    rendered in the HTML. Never infer a next URL when the page state is
    ambiguous or when the explicit next-page anchor is absent.
    """
    current = urlparse(current_url)
    category = urlparse(category_url)
    allowed_hosts = {BASE_HOST, "technolife.com"}
    if current.netloc.lower() not in allowed_hosts or category.netloc.lower() not in allowed_hosts:
        return None
    if current.path.rstrip("/").lower() != category.path.rstrip("/").lower():
        return None

    current_query = parse_qs(current.query)
    page_values = current_query.get("page")

    if page_values:
        try:
            current_page = int(page_values[0])
        except (TypeError, ValueError):
            return None
    else:
        # Technolife may return a category URL without ?page=N while its
        # rendered pagination marks a later page as active. Read that state
        # from the disabled, highlighted numeric pagination button.
        active_pages: set[int] = set()
        for button in soup.select("button[disabled]"):
            button_classes = button.get("class", [])
            is_active = any(
                "bg-primary-shade" in class_name
                or "border-primary-shade" in class_name
                for class_name in button_classes
            )
            if not is_active:
                continue
            label = button.get_text(" ", strip=True)
            if label.isdigit():
                active_pages.add(int(label))

        if len(active_pages) != 1:
            return None
        current_page = active_pages.pop()

    expected_page = current_page + 1

    for anchor in soup.select("a[href]"):
        absolute = urljoin(current_url, anchor.get("href", ""))
        candidate = urlparse(absolute)
        if candidate.netloc.lower() not in allowed_hosts:
            continue
        if candidate.path.rstrip("/").lower() != category.path.rstrip("/").lower():
            continue

        candidate_pages = parse_qs(candidate.query).get("page", [])
        if len(candidate_pages) != 1:
            continue
        try:
            candidate_page = int(candidate_pages[0])
        except (TypeError, ValueError):
            continue

        if candidate_page == expected_page:
            return absolute

    return None


def unwrap_records(payload: Any) -> list[dict[str, Any]]:
    """Support both list-based and object-based category exports."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("categories", "data", "items", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    raise ValueError("ساختار real_categories.json قابل شناسایی نیست.")


def normalize_category(record: dict[str, Any]) -> dict[str, Any] | None:
    url = record.get("url") or record.get("canonical_url")
    if not isinstance(url, str) or not url.strip():
        return None

    absolute = urljoin("https://www.technolife.com/", url.strip())
    parsed = urlparse(absolute)
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.netloc.lower() not in {BASE_HOST, "technolife.com"}:
        return None
    clean_path = parsed.path.rstrip("/")
    if not clean_path.lower().startswith("/category/"):
        return None

    canonical_url = f"https://www.technolife.com{clean_path}"
    return {
        "name": record.get("name") or record.get("title") or "",
        "url": canonical_url,
        "parent_url": record.get("parent_url"),
        "depth": record.get("depth"),
    }


def load_categories(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"فایل دسته‌بندی پیدا نشد: {path}\n"
            "ابتدا classify_categories.py را اجرا کنید."
        )

    records = unwrap_records(read_json(path))
    categories: list[dict[str, Any]] = []
    seen: set[str] = set()

    for record in records:
        category = normalize_category(record)
        if category and category["url"] not in seen:
            seen.add(category["url"])
            categories.append(category)

    if not categories:
        raise ValueError("هیچ دسته معتبر دارای URL در فایل ورودی پیدا نشد.")
    return categories


def select_product_ids_for_page(
    product_links: dict[str, str],
    remaining: int,
    page_limit: int,
    debug_product_id: str | None = None,
) -> list[str]:
    """Select normal page quota and include a requested debug target if present."""
    selected = list(product_links)[: max(0, min(remaining, page_limit))]
    if debug_product_id and debug_product_id in product_links and debug_product_id not in selected:
        selected.append(debug_product_id)
    elif debug_product_id is None and product_links and not selected:
        # Debug mode without an explicit ID must still be able to inspect a page
        # when the output database already satisfies the category quota.
        selected.append(next(iter(product_links)))
    return selected


def category_product_ids_reserved(
    category_url: str,
    confirmed_product_ids: dict[str, set[str]],
    pending_product_categories: dict[str, set[str]],
) -> set[str]:
    """Return confirmed plus discovered/scheduled product IDs for one category.

    Category pages can be processed before queued product-detail requests finish.
    Counting only confirmed relations therefore allows pagination to overshoot
    -- include the IDs already reserved from category pages as well.
    """
    reserved = set(confirmed_product_ids.get(category_url, set()))
    reserved.update(
        product_id
        for product_id, category_urls in pending_product_categories.items()
        if category_url in category_urls
    )
    return reserved


def product_id_from_url(url: str) -> str | None:
    match = PRODUCT_URL_PATTERN.search(urlparse(url).path)
    return match.group(1) if match else None


def load_existing_products(path: Path = PRODUCTS_FILE) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = read_json(path)
    if isinstance(payload, dict):
        items = payload.get("products", [])
    else:
        items = payload
    if not isinstance(items, list):
        return {}
    return {
        str(item.get("product_id")): item
        for item in items
        if isinstance(item, dict) and item.get("product_id") is not None
    }


def load_existing_relations(path: Path = RELATIONS_FILE) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    if not path.exists():
        return result

    payload = read_json(path)
    rows = payload.get("relations", []) if isinstance(payload, dict) else payload
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            pid = row.get("product_id")
            category_url = row.get("category_url")
            if pid is not None and category_url:
                result[str(pid)].add(str(category_url))
    return result



def build_review_report(
    products: dict[str, dict[str, Any]],
    api_requested: bool,
    api_attempted: int,
    api_succeeded: int,
    api_failed: int,
) -> dict[str, Any]:
    """Separate embedded sample reviews from full GraphQL API extraction."""
    sample_product_count = 0
    sample_review_count = 0
    for product in products.values():
        rating = product.get("rating") or {}
        count = rating.get("sample_reviews_extracted") or 0
        if isinstance(count, int) and count > 0:
            sample_product_count += 1
            sample_review_count += count

    return {
        "sample_reviews": {
            "source": "Next.js sample_comments or Schema.org JSON-LD",
            "products_with_samples": sample_product_count,
            "sample_review_count": sample_review_count,
            "extracted_independently_of_reviews_flag": True,
        },
        "full_reviews_api": {
            "requested": api_requested,
            "endpoint_method": "Technolife GraphQL get_product_comments",
            "products_attempted_this_run": api_attempted,
            "products_succeeded_this_run": api_succeeded,
            "products_failed_this_run": api_failed,
        },
    }


async def enrich_reviews_if_requested(
    product: dict[str, Any],
    log: Any,
    args_reviews: bool,
    review_api_stats: dict[str, int],
) -> None:
    """Fetch full reviews only when requested; keep sample reviews otherwise."""
    if not args_reviews:
        return

    existing_state = product.get("review_extraction") or {}
    if existing_state.get("is_complete") is True:
        return

    review_api_stats["attempted"] += 1
    await enrich_product_with_all_reviews(product, log)
    if (product.get("review_extraction") or {}).get("status") == "success":
        review_api_stats["succeeded"] += 1
    else:
        review_api_stats["failed"] += 1


def save_state(
    products: dict[str, dict[str, Any]],
    relations: dict[str, set[str]],
    output_dir: Path = OUTPUT_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "products.json",
        {
            "source": "Technolife",
            "product_count": len(products),
            "products": list(products.values()),
        },
    )

    relation_rows = [
        {"product_id": pid, "category_url": category_url}
        for pid, urls in sorted(relations.items())
        for category_url in sorted(urls)
    ]
    write_json(
        output_dir / "product_categories.json",
        {
            "relation_count": len(relation_rows),
            "relations": relation_rows,
        },
    )


def add_breadcrumb_relations(
    product_id: str,
    product: dict[str, Any],
    category_by_url: dict[str, dict[str, Any]],
    relations: dict[str, set[str]],
    category_product_ids: dict[str, set[str]],
) -> None:
    """Register all known category ancestors/descendants listed in product breadcrumbs."""
    for breadcrumb in product.get("breadcrumbs", []) or []:
        breadcrumb_url = breadcrumb.get("url") if isinstance(breadcrumb, dict) else None
        if not breadcrumb_url:
            continue
        key = normalized_category_key(breadcrumb_url)
        category = category_by_url.get(key) if key else None
        if category:
            matched_url = category["url"]
            relations[product_id].add(matched_url)
            if matched_url in category_product_ids:
                category_product_ids[matched_url].add(product_id)


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="استخراج محصولات تکنولایف از دسته‌بندی‌های تأییدشده"
    )
    parser.add_argument(
        "--category-url",
        help="استخراج از یک دسته مشخص؛ برای اجرای آزمایشی مناسب است.",
    )
    parser.add_argument(
        "--all-categories",
        action="store_true",
        help="استخراج از تمام دسته‌های فایل real_categories.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="حداکثر محصول یکتا در هر دسته (پیش‌فرض: ۵).",
    )
    parser.add_argument(
        "--reviews",
        action="store_true",
        help="دریافت نظرات کامل از API؛ درخواست جداگانه برای هر محصول.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="پوشهٔ خروجی؛ برای اجرای آزمایشی می‌توان از مسیر موقت استفاده کرد.",
    )
    parser.add_argument(
        "--max-products-per-page",
        type=int,
        help="سقف محصول از هر صفحهٔ دسته؛ برای آزمون صفحه‌بندی کنترل‌شده.",
    )
    parser.add_argument(
        "--debug-pagination",
        action="store_true",
        help="ذخیره HTML واقعی Crawlee و جزئیات لینک‌های صفحه‌بندی.",
    )
    parser.add_argument(
        "--debug-product-html",
        action="store_true",
        help="ذخیره HTML واقعی اولین صفحه محصول پردازش‌شده یا محصول مشخص‌شده.",
    )
    parser.add_argument(
        "--debug-product-id",
        help="شناسه محصول هدف برای ذخیره HTML؛ فقط همراه --debug-product-html.",
    )
    args = parser.parse_args()

    if args.debug_product_id and not args.debug_product_html:
        raise ValueError("--debug-product-id فقط همراه --debug-product-html قابل استفاده است.")

    if args.limit < 1:
        raise ValueError("--limit باید حداقل ۱ باشد.")
    if args.max_products_per_page is not None and args.max_products_per_page < 1:
        raise ValueError("--max-products-per-page باید حداقل ۱ باشد.")

    categories = load_categories(CATEGORY_FILE)

    if args.category_url:
        selected = [
            item for item in categories
            if item["url"].rstrip("/") == args.category_url.rstrip("/")
        ]
        if not selected:
            # Permit an explicitly supplied URL even if it is absent from the file,
            # but still validate its host and category path.
            candidate = normalize_category(
                {"name": "دسته آزمایشی", "url": args.category_url}
            )
            if not candidate:
                raise ValueError("URL دسته‌بندی معتبر نیست.")
            selected = [candidate]
    elif args.all_categories:
        selected = categories
    else:
        selected = categories[:1]
        print("حالت آزمایشی فعال است: فقط اولین دسته فایل ورودی انتخاب شد.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    products_file = output_dir / "products.json"
    relations_file = output_dir / "product_categories.json"
    report_file = output_dir / "crawl_report.json"
    failed_file = output_dir / "failed_categories.json"
    debug_html_file = output_dir / "tools_category_crawlee.html"
    debug_json_file = output_dir / "pagination_debug.json"
    debug_html_saved = False
    product_html_debug_file: Path | None = None
    product_html_debug_json_file = output_dir / "product_html_debug.json"
    debug_product_html_saved = False
    debug_product_html_scheduled = False
    debug_product_target_seen = not bool(args.debug_product_id)
    products = load_existing_products(products_file)
    relations = load_existing_relations(relations_file)

    category_by_url = {item["url"]: item for item in categories}
    category_by_key = {
        key: category
        for category in categories
        if (key := normalized_category_key(category["url"]))
    }
    selected_category_urls = {item["url"] for item in selected}
    category_product_ids: dict[str, set[str]] = {
        item["url"]: set() for item in selected
    }
    failed_categories: list[dict[str, str]] = []
    category_pages_seen: set[str] = set()
    scheduled_category_pages: dict[str, str] = {
        item["url"]: item["url"] for item in selected
    }
    pagination_url_to_category: dict[str, str] = {}
    product_urls_seen: set[str] = set()
    product_category_map: dict[str, set[str]] = defaultdict(set)
    category_page_counts: dict[str, int] = defaultdict(int)
    category_processed_counts: dict[str, int] = defaultdict(int)
    product_errors: list[dict[str, str]] = []
    review_api_stats = {"attempted": 0, "succeeded": 0, "failed": 0}

    # Associate existing product/category relationships with the current run.
    for pid, urls in relations.items():
        for url in urls:
            if url in category_product_ids:
                category_product_ids[url].add(pid)

    crawler = BeautifulSoupCrawler(
        max_requests_per_crawl=max(100, len(selected) * 20 + args.limit * len(selected)),
        max_request_retries=MAX_RETRIES,
        request_handler_timeout=__import__("datetime").timedelta(
            seconds=REQUEST_TIMEOUT_SECONDS
        ),
        concurrency_settings=__import__(
            "crawlee"
        ).ConcurrencySettings(
            min_concurrency=1,
            max_concurrency=MAX_CONCURRENCY,
            desired_concurrency=1,
        ),
    )

    @crawler.router.default_handler
    async def handle_page(context: BeautifulSoupCrawlingContext) -> None:
        nonlocal debug_product_html_saved, debug_product_html_scheduled, product_html_debug_file
        nonlocal debug_product_target_seen, debug_html_saved
        current_url = context.request.url
        current_product_id = product_id_from_url(current_url)

        if current_product_id:
            if (
                args.debug_product_html
                and not debug_product_html_saved
                and (
                    not args.debug_product_id
                    or str(args.debug_product_id) == str(current_product_id)
                )
            ):
                product_html_debug_file = (
                    output_dir / f"product_{current_product_id}_crawlee.html"
                )
                product_html_debug_file.write_text(str(context.soup), encoding="utf-8")
                response = getattr(context, "response", None)
                response_status = (
                    getattr(response, "status_code", None)
                    or getattr(response, "status", None)
                )
                response_url = (
                    getattr(response, "url", None)
                    or getattr(context.request, "url", None)
                )
                debug_record = build_product_html_debug_record(
                    context.soup,
                    current_url,
                    current_product_id,
                    response_status=response_status,
                    response_url=str(response_url) if response_url is not None else None,
                )
                debug_record["html_file"] = str(product_html_debug_file)
                write_json(product_html_debug_json_file, debug_record)
                debug_product_html_saved = True
                context.log.info(
                    f"HTML صفحه محصول ذخیره شد: {product_html_debug_file.name}"
                )

            if current_product_id in products:
                # Existing records must still be refreshed from the current page.
                # Otherwise newly fixed extractors (e.g. product descriptions) never
                # update records already present in products.json.
                try:
                    refreshed_product = extract_product(context.soup, current_url)
                    if not refreshed_product.get("title"):
                        raise ValueError("عنوان محصول از صفحه استخراج نشد.")
                    upsert_product(products, refreshed_product)
                    existing_product = products[current_product_id]
                    await enrich_reviews_if_requested(
                        existing_product, context.log, args.reviews, review_api_stats
                    )
                except Exception as exc:
                    product_errors.append(
                        {"url": current_url, "product_id": current_product_id, "error": str(exc)}
                    )
                    context.log.warning(
                        f"به‌روزرسانی محصول موجود ناموفق بود؛ داده قبلی حفظ شد: {exc}"
                    )

                for category_url in product_category_map.get(current_product_id, set()):
                    relations[current_product_id].add(category_url)
                    if category_url in category_product_ids:
                        category_product_ids[category_url].add(current_product_id)
                add_breadcrumb_relations(
                    current_product_id,
                    products[current_product_id],
                    category_by_key,
                    relations,
                    category_product_ids,
                )
                save_state(products, relations, output_dir)
                return

            try:
                product = extract_product(context.soup, current_url)
                product_id = str(product.get("product_id") or current_product_id)

                if not product.get("title"):
                    raise ValueError("عنوان محصول از صفحه استخراج نشد.")

                await enrich_reviews_if_requested(
                    product, context.log, args.reviews, review_api_stats
                )

                product_id = upsert_product(products, product)

                # Preserve discovery category and all known breadcrumb categories.
                for category_url in product_category_map.get(product_id, set()):
                    relations[product_id].add(category_url)
                    if category_url in category_product_ids:
                        category_product_ids[category_url].add(product_id)
                add_breadcrumb_relations(
                    product_id,
                    product,
                    category_by_key,
                    relations,
                    category_product_ids,
                )

                save_state(products, relations, output_dir)
                context.log.info(
                    f"محصول ذخیره شد: {product_id} | {product.get('title')}"
                )
            except Exception as exc:
                product_errors.append(
                    {"url": current_url, "product_id": current_product_id, "error": str(exc)}
                )
                context.log.warning(f"خطا در استخراج محصول {current_url}: {exc}")
            return

        category = category_by_url.get(current_url)
        category_url = pagination_url_to_category.get(current_url)

        if category is None and category_url:
            category = category_by_url.get(category_url)

        if category is None:
            # Match normalized URL in case the crawler normalizes a trailing slash.
            matched_url = next(
                (
                    url for url in category_by_url
                    if url.rstrip("/") == current_url.rstrip("/")
                ),
                None,
            )
            if matched_url:
                category = category_by_url[matched_url]
                category_url = matched_url

        if category is None:
            return

        category_url = category_url or category["url"]

        if args.debug_pagination and not debug_html_saved:
            debug_html_file.write_text(str(context.soup), encoding="utf-8")
            response = getattr(context, "response", None)
            response_status = (
                getattr(response, "status_code", None)
                or getattr(response, "status", None)
            )
            response_url = (
                getattr(response, "url", None)
                or getattr(context.request, "url", None)
            )
            debug_record = collect_pagination_debug(
                context.soup, current_url, category_url
            )
            debug_record.update(
                {
                    "response_status": response_status,
                    "response_url": str(response_url) if response_url is not None else None,
                    "html_file": str(debug_html_file),
                }
            )
            write_json(debug_json_file, debug_record)
            debug_html_saved = True
            context.log.info(
                f"فایل‌های Debug ذخیره شدند: {debug_html_file.name} و {debug_json_file.name}"
            )

        if current_url in category_pages_seen:
            return
        category_pages_seen.add(current_url)
        category_page_counts[category_url] += 1

        product_links: dict[str, str] = {}
        for anchor in context.soup.select("a[href]"):
            href = anchor.get("href", "")
            absolute = urljoin(current_url, href)
            pid = product_id_from_url(absolute)
            if not pid:
                continue
            parsed = urlparse(absolute)
            if parsed.netloc not in {BASE_HOST, "technolife.com"}:
                continue
            clean_url = absolute.split("#", 1)[0]
            product_links.setdefault(pid, clean_url)

        if args.debug_product_id and str(args.debug_product_id) in product_links:
            debug_product_target_seen = True

        reserved_product_ids = category_product_ids_reserved(
            category_url, category_product_ids, product_category_map
        )
        remaining = args.limit - len(reserved_product_ids)
        page_limit = args.max_products_per_page or max(0, remaining)
        selected_product_ids = select_product_ids_for_page(
            product_links,
            remaining,
            page_limit,
            str(args.debug_product_id) if args.debug_product_id else None,
        ) if args.debug_product_html else list(product_links)[: max(0, min(remaining, page_limit))]

        requests_to_enqueue: list[str] = []
        for pid in selected_product_ids:
            product_url = product_links[pid]
            product_category_map[pid].add(category_url)
            force_debug_fetch = (
                args.debug_product_html
                and not debug_product_html_saved
                and not debug_product_html_scheduled
                and (not args.debug_product_id or str(args.debug_product_id) == str(pid))
            )
            if pid in products and not force_debug_fetch:
                relations[pid].add(category_url)
                category_product_ids[category_url].add(pid)
                add_breadcrumb_relations(
                    pid,
                    products[pid],
                    category_by_key,
                    relations,
                    category_product_ids,
                )
                continue
            if product_url not in product_urls_seen:
                product_urls_seen.add(product_url)
                requests_to_enqueue.append(product_url)
                if force_debug_fetch:
                    debug_product_html_scheduled = True

        if requests_to_enqueue:
            await context.enqueue_links(requests=requests_to_enqueue)

        # Follow only the immediate next page for this category. The live site
        # uses ?page=N; enqueueing every visible page number skips or fans out.
        reserved_product_ids = category_product_ids_reserved(
            category_url, category_product_ids, product_category_map
        )
        should_continue = len(reserved_product_ids) < args.limit
        if args.debug_product_id and not debug_product_target_seen:
            should_continue = True
        if should_continue:
            next_url = next_category_page_url(context.soup, current_url, category_url)
            if (
                next_url
                and next_url not in category_pages_seen
                and next_url not in scheduled_category_pages
            ):
                pagination_url_to_category[next_url] = category_url
                scheduled_category_pages[next_url] = category_url
                await context.enqueue_links(requests=[next_url])

        context.log.info(
            f"دسته: {category.get('name')} | "
            f"محصول جدید در این صفحه: {len(requests_to_enqueue)} | "
            f"سقف هر دسته: {args.limit}"
        )

    await crawler.run([item["url"] for item in selected])

    if args.debug_product_html and not debug_product_html_saved:
        write_json(
            product_html_debug_json_file,
            {
                "debug_status": "target_product_not_processed",
                "requested_product_id": args.debug_product_id,
                "note": "No matching product detail page reached the Crawlee handler.",
            },
        )

    if args.debug_pagination and not debug_json_file.exists():
        write_json(
            debug_json_file,
            {
                "debug_status": "category_handler_not_reached",
                "scheduled_category_pages": list(scheduled_category_pages),
                "note": "Crawlee did not reach the category handler; no category HTML was available.",
            },
        )

    # Report category pages that were scheduled but never reached the handler.
    for page_url, category_url in scheduled_category_pages.items():
        if page_url not in category_pages_seen:
            category = category_by_url.get(category_url, {})
            failed_categories.append(
                {
                    "category_name": category.get("name", ""),
                    "category_url": category_url,
                    "failed_page_url": page_url,
                    "reason": (
                        "scheduled_category_page_not_processed; "
                        "request may have failed, timed out, or been skipped"
                    ),
                }
            )

    # Persist final relationships and execution report.
    save_state(products, relations, output_dir)

    category_summary = []
    for category in selected:
        url = category["url"]
        count = len(category_product_ids[url])
        category_summary.append(
            {
                "category_name": category["name"],
                "category_url": url,
                "unique_products_associated": count,
                "target_limit": args.limit,
                "target_reached": count >= args.limit,
                "debug_product_included": bool(
                    args.debug_product_id
                    and str(args.debug_product_id) in category_product_ids[url]
                ),
                "debug_product_extra_to_limit": bool(
                    args.debug_product_id
                    and str(args.debug_product_id) in category_product_ids[url]
                    and count > args.limit
                    and count - 1 <= args.limit
                ),
                "category_pages_processed": category_page_counts[url],
            }
        )

    report = {
        "selected_category_count": len(selected),
        "target_products_per_category": args.limit,
        "debug_product_id": str(args.debug_product_id) if args.debug_product_id else None,
        "debug_target_overrides_category_limit": bool(
            args.debug_product_html and args.debug_product_id
        ),
        "unique_products_total": len(products),
        "product_category_relation_count": sum(len(v) for v in relations.values()),
        # Backward-compatible alias: this flag controls full GraphQL review
        # retrieval, not the embedded sample reviews parsed from page HTML.
        "reviews_enabled": args.reviews,
        "review_extraction": build_review_report(
            products,
            api_requested=args.reviews,
            api_attempted=review_api_stats["attempted"],
            api_succeeded=review_api_stats["succeeded"],
            api_failed=review_api_stats["failed"],
        ),
        "category_results": category_summary,
        "data_quality": {
            "products_with_missing_description": sum(
                1 for item in products.values() if not item.get("description")
            ),
            "products_with_missing_model": sum(
                1 for item in products.values() if not item.get("model")
            ),
            "products_with_missing_brand": sum(
                1 for item in products.values()
                if not (item.get("brand") or {}).get("name")
            ),
            "products_with_unverified_currency": sum(
                1 for item in products.values()
                if any(value is not None for value in (
                    (item.get("price") or {}).get("regular"),
                    (item.get("price") or {}).get("discounted"),
                ))
                and (item.get("price") or {}).get("unit_status") != "verified_source_display_unit"
            ),
            "price_unit_requires_verification": any(
                any(value is not None for value in (
                    (item.get("price") or {}).get("regular"),
                    (item.get("price") or {}).get("discounted"),
                ))
                and (item.get("price") or {}).get("unit_status") != "verified_source_display_unit"
                for item in products.values()
            ),
        },
        "product_errors": product_errors,
        "failed_categories": failed_categories,
        "notes": [
            "Product links are discovered from category-page HTML anchors.",
            "Known category ancestors and descendants from product breadcrumbs are stored as many-to-many relations.",
            "Pagination is followed only when a likely next-page link is identifiable; validate on a category with more than one page.",
            "A category count may be below target if the page exposes fewer product links or the site's pagination markup differs.",
            "Run the default command first; validate product links and output before using --all-categories --limit 100.",
        ],
    }

    write_json(report_file, report)
    write_json(failed_file, failed_categories)

    print("Product crawl completed.")
    print(f"Categories selected: {len(selected)}")
    print(f"Unique products stored: {len(products)}")
    print(f"Product-category relations: {sum(len(v) for v in relations.values())}")
    print(f"Product extraction errors: {len(product_errors)}")
    print(f"Products file: {products_file}")
    print(f"Relations file: {relations_file}")
    print(f"Report file: {report_file}")
    if args.debug_pagination:
        print(f"Pagination debug file: {debug_json_file}")
        if debug_html_file.exists():
            print(f"Crawlee HTML file: {debug_html_file}")
    if args.debug_product_html:
        print(f"Product HTML debug metadata: {product_html_debug_json_file}")
        if product_html_debug_file and product_html_debug_file.exists():
            print(f"Product HTML file: {product_html_debug_file}")


if __name__ == "__main__":
    asyncio.run(main())
