"""استخراج محافظه‌کارانه درخت دسته‌بندی‌های تکنولایف با Crawlee.

اجرا:
    python extract_categories.py

خروجی:
    categories/categories.json
    categories/category_crawl_report.json

ویژگی‌های نسخه ۴:
- کشف دسته‌های منوی اصلی از صفحه خانه، همراه با فهرست URLهای سطح اولی که
  در اجرای قبلی مشاهده شده‌اند؛ این URLها مجدداً crawl می‌شوند و داده محصول نیستند.
- استخراج عنوان از متن لینک، aria-label، title و alt تصویر.
- اصلاح نام‌های عمومی مانند image و «نمایش همه» با عنوان صفحه دسته.
- فقط لینک‌های فرزند مستقیم وارد درخت می‌شوند.
- الگوهای شناخته‌شده فیلتر حذف می‌شوند؛ type- و gender- عمداً حذف سراسری ندارند.
- گزارش جداگانه برای نام‌های مشکوک، مسیرهای نیازمند بازبینی و محدودیت crawl.
"""
from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

from crawlee import ConcurrencySettings
from crawlee.crawlers import BeautifulSoupCrawler, BeautifulSoupCrawlingContext

BASE_URL = "https://www.technolife.com/"
BASE_HOST = urlparse(BASE_URL).netloc
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "categories"
OUTPUT_FILE = OUTPUT_DIR / "categories.json"
REPORT_FILE = OUTPUT_DIR / "category_crawl_report.json"

# اجرای قبلی این URLهای سطح اول را به‌عنوان دسته واقعی مشاهده کرده بود.
# در نسخه جدید فقط به‌عنوان seed استفاده می‌شوند و هر URL مجدداً بررسی می‌شود.
ROOT_CATEGORY_SEEDS = {
    "https://www.technolife.com/category/tools": "ابزارآلات و تجهیزات",
    "https://www.technolife.com/category/tablet-equipment": "تبلت و تجهیزات",
    "https://www.technolife.com/category/gaming": "تجهیزات گیمینگ",
    "https://www.technolife.com/category/health-beauty": "تخفیف ارایشی بهداشتی",
    "https://www.technolife.com/category/gold-silver-jewel": "خرید طلا",
    "https://www.technolife.com/category/car-motor": "خودرو و موتورسیکلت",
    "https://www.technolife.com/category/simcard": "سیم کارت",
    "https://www.technolife.com/category/networking": "شبکه و ارتباطات",
    "https://www.technolife.com/category/multimedia": "صوتی تصویری",
    "https://www.technolife.com/category/art-culture": "فرهنگ و هنر",
    "https://www.technolife.com/category/home-app": "لوازم خانگی",
    "https://www.technolife.com/category/laptop-equipment": "لپ تاپ و تجهیزات",
    "https://www.technolife.com/category/audio-devices": "هدفون و هندزفری",
    "https://www.technolife.com/category/sports-travel": "ورزش و سفر",
    "https://www.technolife.com/category/gift-card": "کارت هدیه",
    "https://www.technolife.com/category/stock-products": "کالاهای استوک جدید",
    "https://www.technolife.com/category/electrical-goods": "کالای برق",
    "https://www.technolife.com/category/pc-equipment": "کامپیوتر و ماشین اداری",
    "https://www.technolife.com/category/wearable-gadget": "گجت پوشیدنی",
    "https://www.technolife.com/category/mobile": "گوشی موبایل و تجهیزات",
}

MAX_REQUESTS = 3000
MAX_CONCURRENCY = 3
REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 2

FILTER_SEGMENT_PATTERNS = (
    re.compile(r"^brand-", re.IGNORECASE),
    re.compile(r"^price-", re.IGNORECASE),
    re.compile(r"^color-", re.IGNORECASE),
    re.compile(r"^size-", re.IGNORECASE),
    re.compile(r"^capacity-", re.IGNORECASE),
    re.compile(r"^storage-", re.IGNORECASE),
    re.compile(r"^ram-", re.IGNORECASE),
    re.compile(r"^resolution-", re.IGNORECASE),
    re.compile(r"^refresh-rate-", re.IGNORECASE),
    re.compile(r"^screen-size-", re.IGNORECASE),
    re.compile(r"^sim-card-", re.IGNORECASE),
    re.compile(r"^operating-system-", re.IGNORECASE),
    re.compile(r"^connectivity-", re.IGNORECASE),
    re.compile(r"^weight-", re.IGNORECASE),
    re.compile(r"^material-", re.IGNORECASE),
    re.compile(r"^voltage-", re.IGNORECASE),
    re.compile(r"^power-", re.IGNORECASE),
    re.compile(r"^feature-", re.IGNORECASE),
    re.compile(r"^condition-", re.IGNORECASE),
    re.compile(r"^warranty-", re.IGNORECASE),
    re.compile(r"^seller-", re.IGNORECASE),
    re.compile(r"^availability-", re.IGNORECASE),
)
FILTER_EXACT_SEGMENTS = {
    "sort", "sort-by", "popular", "newest", "cheapest", "most-expensive",
    "discount", "in-stock",
}
PLACEHOLDER_NAMES = {"image", "نمایش همه", "مشاهده همه", "بیشتر", "ادامه"}


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def category_path_segments(url: str) -> list[str]:
    parts = [part for part in urlparse(url).path.split("/") if part]
    return parts[1:] if parts and parts[0] == "category" else []


def normalize_category_url(raw_url: str, base_url: str) -> str | None:
    absolute_url = urljoin(base_url, (raw_url or "").strip())
    parsed = urlparse(absolute_url)
    if parsed.scheme not in {"http", "https"} or parsed.netloc != BASE_HOST:
        return None
    clean_path = re.sub(r"/+", "/", parsed.path).rstrip("/")
    if not clean_path.startswith("/category/"):
        return None
    if len([part for part in clean_path.split("/") if part]) < 2:
        return None
    return urlunparse(("https", BASE_HOST, clean_path, "", "", ""))


def is_filter_path(url: str) -> bool:
    for segment in category_path_segments(url):
        lowered = segment.lower()
        if lowered in FILTER_EXACT_SEGMENTS:
            return True
        if any(pattern.match(lowered) for pattern in FILTER_SEGMENT_PATTERNS):
            return True
    return False


def is_direct_child(parent_url: str | None, child_url: str) -> bool:
    child = category_path_segments(child_url)
    if parent_url is None:
        return len(child) == 1
    parent = category_path_segments(parent_url)
    return len(child) == len(parent) + 1 and child[:len(parent)] == parent


def anchor_label(anchor) -> str:
    candidates = [
        anchor.get_text(" ", strip=True),
        anchor.get("aria-label", ""),
        anchor.get("title", ""),
    ]
    image = anchor.find("img")
    if image:
        candidates.extend([image.get("alt", ""), image.get("title", "")])
    for candidate in candidates:
        label = normalize_space(candidate)
        if 2 <= len(label) <= 120 and label.lower() not in {x.lower() for x in PLACEHOLDER_NAMES}:
            return label
    return ""


def page_heading(soup) -> str:
    for selector in ("h1", "[itemprop='name']", "title"):
        node = soup.select_one(selector)
        if node:
            value = normalize_space(node.get_text(" ", strip=True))
            if value and value.lower() not in {x.lower() for x in PLACEHOLDER_NAMES}:
                return value
    return ""


def validate_category_discovery(categories: list[dict[str, object]], pages_processed: int) -> None:
    """Prevent an empty or homepage-only crawl from replacing a valid taxonomy."""
    if pages_processed < 2 or pages_processed >= MAX_REQUESTS or not categories:
        raise RuntimeError(
            "Category discovery was incomplete (fewer than two pages processed, request cap reached, or no categories found); "
            "existing category output files were left untouched."
        )


async def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    discovered: dict[str, dict[str, object]] = {}
    excluded_filter_links = 0
    excluded_non_child_links = 0
    pages_processed = 0

    concurrency = ConcurrencySettings(
        min_concurrency=1,
        max_concurrency=MAX_CONCURRENCY,
        desired_concurrency=1,
    )
    crawler = BeautifulSoupCrawler(
        max_requests_per_crawl=MAX_REQUESTS,
        max_request_retries=MAX_RETRIES,
        request_handler_timeout=timedelta(seconds=REQUEST_TIMEOUT_SECONDS),
        concurrency_settings=concurrency,
    )

    @crawler.router.default_handler
    async def handle_page(context: BeautifulSoupCrawlingContext) -> None:
        nonlocal excluded_filter_links, excluded_non_child_links, pages_processed
        requested_url = context.request.url
        is_homepage = urlparse(requested_url).path in {"", "/"}
        current_url = None if is_homepage else normalize_category_url(requested_url, BASE_URL)
        if not is_homepage and (not current_url or is_filter_path(current_url)):
            return

        pages_processed += 1
        soup = context.soup
        if current_url and current_url in discovered:
            current = discovered[current_url]
            heading = page_heading(soup)
            if (not current.get("name") or current.get("name") in PLACEHOLDER_NAMES) and heading:
                current["name"] = heading
                current["name_source"] = "page_heading"

        candidates: dict[str, str] = {}
        for anchor in soup.select("a[href]"):
            child_url = normalize_category_url(anchor.get("href", ""), requested_url)
            if not child_url or child_url == current_url:
                continue
            if is_filter_path(child_url):
                excluded_filter_links += 1
                continue
            if not is_direct_child(current_url, child_url):
                excluded_non_child_links += 1
                continue
            label = anchor_label(anchor)
            candidates.setdefault(child_url, label)

        # صفحه خانه ممکن است بعضی دسته‌های منو را با متن عمومی/تصویر نمایش دهد.
        # Seedها فقط دسته‌های سطح اولِ قبلاً مشاهده‌شده‌اند و در همین crawl اعتبارسنجی می‌شوند.
        if is_homepage:
            for url, label in ROOT_CATEGORY_SEEDS.items():
                candidates.setdefault(url, label)

        to_enqueue: list[str] = []
        for child_url, label in candidates.items():
            if child_url not in discovered:
                discovered[child_url] = {
                    "name": label or "",
                    "url": child_url,
                    "parent_url": current_url,
                    "depth": len(category_path_segments(child_url)),
                    "name_source": "homepage_seed" if is_homepage and child_url in ROOT_CATEGORY_SEEDS else "anchor",
                }
                to_enqueue.append(child_url)
            elif label and (not discovered[child_url].get("name") or discovered[child_url].get("name") in PLACEHOLDER_NAMES):
                discovered[child_url]["name"] = label
                discovered[child_url]["name_source"] = "anchor"

        if to_enqueue:
            await context.enqueue_links(requests=to_enqueue)
            context.log.info(f"فرزند مستقیم جدید: {len(to_enqueue)}")

    await crawler.run([BASE_URL])

    # نام seedهای سطح اول در صورت وجود عنوان عمومی از صفحه قبلی حفظ می‌شود؛
    # نام‌های نامعتبر از heading صفحه جایگزین شده‌اند.
    categories = sorted(
        discovered.values(),
        key=lambda item: (int(item["depth"]), str(item["name"]), str(item["url"])),
    )
    validate_category_discovery(categories, pages_processed)
    suspicious_names = [
        {"name": item["name"], "url": item["url"], "depth": item["depth"]}
        for item in categories
        if not item.get("name") or str(item["name"]).strip().lower() in {x.lower() for x in PLACEHOLDER_NAMES}
    ]
    review_paths = [
        {"name": item["name"], "url": item["url"], "segments": [s for s in category_path_segments(str(item["url"])) if s.lower().startswith(("type-", "gender-"))]}
        for item in categories
        if any(s.lower().startswith(("type-", "gender-")) for s in category_path_segments(str(item["url"])))
    ]
    root_categories = [item for item in categories if int(item["depth"]) == 1]

    payload = {
        "source": BASE_URL,
        "extraction_method": "Crawlee recursive direct-child crawl with validated previously observed root seeds",
        "max_requests": MAX_REQUESTS,
        "max_concurrency": MAX_CONCURRENCY,
        "category_count": len(categories),
        "review_required": True,
        "categories": categories,
    }
    report = {
        "pages_processed": pages_processed,
        "categories_discovered": len(categories),
        "root_categories_discovered": len(root_categories),
        "root_category_urls": [item["url"] for item in root_categories],
        "filter_links_excluded": excluded_filter_links,
        "non_direct_child_links_excluded": excluded_non_child_links,
        "depth_distribution": dict(sorted(Counter(int(x["depth"]) for x in categories).items())),
        "suspicious_names": suspicious_names,
        "type_or_gender_paths_for_manual_review": review_paths,
        "notes": [
            "Previously observed root URLs are used as crawl seeds and are re-requested.",
            "type- and gender- segments are retained and listed for manual review, not deleted automatically.",
            "A conservative crawl is not proof of a complete site taxonomy.",
            "If MAX_REQUESTS is reached, inspect the report before increasing it.",
        ],
    }
    OUTPUT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"دسته‌بندی‌های کشف‌شده: {len(categories)}")
    print(f"دسته‌های سطح اول: {len(root_categories)}")
    print(f"صفحات پردازش‌شده: {pages_processed}")
    print(f"لینک‌های فیلتر حذف‌شده: {excluded_filter_links}")
    print(f"نام‌های نیازمند بازبینی: {len(suspicious_names)}")
    print(f"مسیرهای type/gender برای بازبینی: {len(review_paths)}")
    print(f"فایل دسته‌بندی‌ها: {OUTPUT_FILE}")
    print(f"گزارش اجرا: {REPORT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
