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
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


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
    if parsed.netloc not in {BASE_HOST, "technolife.com"}:
        return None
    if "/category/" not in parsed.path:
        return None

    return {
        "name": record.get("name") or record.get("title") or "",
        "url": absolute,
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


def product_id_from_url(url: str) -> str | None:
    match = PRODUCT_URL_PATTERN.search(urlparse(url).path)
    return match.group(1) if match else None


def load_existing_products() -> dict[str, dict[str, Any]]:
    if not PRODUCTS_FILE.exists():
        return {}
    payload = read_json(PRODUCTS_FILE)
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


def load_existing_relations() -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    if not RELATIONS_FILE.exists():
        return result

    payload = read_json(RELATIONS_FILE)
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


def save_state(
    products: dict[str, dict[str, Any]],
    relations: dict[str, set[str]],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(
        PRODUCTS_FILE,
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
        RELATIONS_FILE,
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
        normalized = urljoin("https://www.technolife.com/", breadcrumb_url)
        normalized_path = urlparse(normalized)._replace(query="", fragment="").geturl().rstrip("/")
        matched_url = next(
            (
                known_url
                for known_url in category_by_url
                if urlparse(known_url)._replace(query="", fragment="").geturl().rstrip("/")
                == normalized_path
            ),
            None,
        )
        if matched_url:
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
    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit باید حداقل ۱ باشد.")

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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    products = load_existing_products()
    relations = load_existing_relations()

    category_by_url = {item["url"]: item for item in categories}
    selected_category_urls = {item["url"] for item in selected}
    category_product_ids: dict[str, set[str]] = {
        item["url"]: set() for item in selected
    }
    failed_categories: list[dict[str, str]] = []
    category_pages_seen: set[str] = set()
    pagination_url_to_category: dict[str, str] = {}
    product_urls_seen: set[str] = set()
    product_category_map: dict[str, set[str]] = defaultdict(set)
    category_page_counts: dict[str, int] = defaultdict(int)
    category_processed_counts: dict[str, int] = defaultdict(int)
    product_errors: list[dict[str, str]] = []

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
        current_url = context.request.url
        current_product_id = product_id_from_url(current_url)

        if current_product_id:
            if current_product_id in products:
                for category_url in product_category_map.get(current_product_id, set()):
                    relations[current_product_id].add(category_url)
                    if category_url in category_product_ids:
                        category_product_ids[category_url].add(current_product_id)
                add_breadcrumb_relations(
                    current_product_id,
                    products[current_product_id],
                    category_by_url,
                    relations,
                    category_product_ids,
                )
                save_state(products, relations)
                return

            try:
                product = extract_product(context.soup, current_url)
                product_id = str(product.get("product_id") or current_product_id)

                if not product.get("title"):
                    raise ValueError("عنوان محصول از صفحه استخراج نشد.")

                if args.reviews:
                    await enrich_product_with_all_reviews(product, context.log)

                products[product_id] = product

                # Preserve discovery category and all known breadcrumb categories.
                for category_url in product_category_map.get(product_id, set()):
                    relations[product_id].add(category_url)
                    if category_url in category_product_ids:
                        category_product_ids[category_url].add(product_id)
                add_breadcrumb_relations(
                    product_id,
                    product,
                    category_by_url,
                    relations,
                    category_product_ids,
                )

                save_state(products, relations)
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

        remaining = args.limit - len(category_product_ids[category_url])
        selected_product_ids = list(product_links)[: max(0, remaining)]

        requests_to_enqueue: list[str] = []
        for pid in selected_product_ids:
            product_url = product_links[pid]
            product_category_map[pid].add(category_url)
            if pid in products:
                relations[pid].add(category_url)
                category_product_ids[category_url].add(pid)
                add_breadcrumb_relations(
                    pid,
                    products[pid],
                    category_by_url,
                    relations,
                    category_product_ids,
                )
                continue
            if product_url not in product_urls_seen:
                product_urls_seen.add(product_url)
                requests_to_enqueue.append(product_url)

        if requests_to_enqueue:
            await context.enqueue_links(requests=requests_to_enqueue)

        # Follow pagination links only while this category still needs products.
        if remaining > len(selected_product_ids):
            pagination_urls: list[str] = []
            for anchor in context.soup.select("a[href]"):
                href = anchor.get("href", "")
                absolute = urljoin(current_url, href)
                parsed = urlparse(absolute)
                if parsed.netloc not in {BASE_HOST, "technolife.com"}:
                    continue
                if "/category/" not in parsed.path:
                    continue
                if absolute.rstrip("/") == category_url.rstrip("/"):
                    continue
                # Keep only likely pagination links; avoid following sibling categories.
                text = (anchor.get_text(" ", strip=True) or "").strip().lower()
                rel = " ".join(anchor.get("rel", [])).lower()
                aria = (anchor.get("aria-label") or "").lower()
                if (
                    "page=" in parsed.query
                    or "pagination" in " ".join(anchor.get("class", [] )).lower()
                    or "next" in rel
                    or "بعدی" in text
                    or "بعد" in aria
                    or "بعدی" in aria
                ):
                    pagination_urls.append(absolute)

            if pagination_urls:
                unique_pagination_urls = list(dict.fromkeys(pagination_urls))
                for pagination_url in unique_pagination_urls:
                    pagination_url_to_category[pagination_url] = category_url
                await context.enqueue_links(requests=unique_pagination_urls)

        context.log.info(
            f"دسته: {category.get('name')} | "
            f"محصول جدید در این صفحه: {len(requests_to_enqueue)} | "
            f"سقف هر دسته: {args.limit}"
        )

    await crawler.run([item["url"] for item in selected])

    # Persist final relationships and execution report.
    save_state(products, relations)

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
                "category_pages_processed": category_page_counts[url],
            }
        )

    report = {
        "selected_category_count": len(selected),
        "target_products_per_category": args.limit,
        "unique_products_total": len(products),
        "product_category_relation_count": sum(len(v) for v in relations.values()),
        "reviews_enabled": args.reviews,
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
            "price_unit_requires_verification": True,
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

    write_json(REPORT_FILE, report)
    write_json(FAILED_FILE, failed_categories)

    print("Product crawl completed.")
    print(f"Categories selected: {len(selected)}")
    print(f"Unique products stored: {len(products)}")
    print(f"Product-category relations: {sum(len(v) for v in relations.values())}")
    print(f"Product extraction errors: {len(product_errors)}")
    print(f"Products file: {PRODUCTS_FILE}")
    print(f"Relations file: {RELATIONS_FILE}")
    print(f"Report file: {REPORT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
