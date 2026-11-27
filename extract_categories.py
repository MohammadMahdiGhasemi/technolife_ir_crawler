"""استخراج محافظانه درخت دسته‌بندی‌های تکنولایف با Crawlee.

اجرا:
    python extract_categories.py

خروجی:
    categories/categories.json
    categories/category_crawl_report.json

منطق:
- فقط لینک‌های داخلی /category/ بررسی می‌شوند.
- فقط فرزند مستقیم صفحه فعلی وارد صف می‌شود.
- مسیرهای شناخته‌شده فیلتر (برند، قیمت، رنگ، اندازه و ویژگی‌ها) حذف می‌شوند.
- رابطه والد/فرزند از صفحه‌ای که لینک را معرفی کرده ثبت می‌شود.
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

MAX_REQUESTS = 1200
MAX_CONCURRENCY = 3
REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 2

# این پیشوندها معمولاً نشان‌دهنده فیلترهای ویژگی محصول هستند، نه شاخه مستقل دسته‌بندی.
# عمداً type- به‌صورت عمومی حذف نشده؛ بعضی مسیرهای type ممکن است دسته واقعی باشند.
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
)

FILTER_EXACT_SEGMENTS = {
    "sort",
    "sort-by",
    "popular",
    "newest",
    "cheapest",
    "most-expensive",
}


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def category_path_segments(url: str) -> list[str]:
    return [part for part in urlparse(url).path.split("/") if part][1:]


def normalize_category_url(raw_url: str, base_url: str) -> str | None:
    absolute_url = urljoin(base_url, raw_url.strip())
    parsed = urlparse(absolute_url)

    if parsed.scheme not in {"http", "https"} or parsed.netloc != BASE_HOST:
        return None

    clean_path = re.sub(r"/+", "/", parsed.path).rstrip("/")
    if not clean_path.startswith("/category/"):
        return None

    segments = [part for part in clean_path.split("/") if part]
    if len(segments) < 2:
        return None

    return urlunparse(("https", BASE_HOST, clean_path, "", "", ""))


def is_filter_path(url: str) -> bool:
    segments = category_path_segments(url)
    for segment in segments:
        lowered = segment.lower()
        if lowered in FILTER_EXACT_SEGMENTS:
            return True
        if any(pattern.match(lowered) for pattern in FILTER_SEGMENT_PATTERNS):
            return True
    return False


def is_direct_child(parent_url: str | None, child_url: str) -> bool:
    child_segments = category_path_segments(child_url)
    if parent_url is None:
        # صفحه اصلی فقط باید دسته‌های سطح اول را معرفی کند.
        return len(child_segments) == 1

    parent_segments = category_path_segments(parent_url)
    return (
        len(child_segments) == len(parent_segments) + 1
        and child_segments[: len(parent_segments)] == parent_segments
    )


def page_label(soup, anchor) -> str:
    label = normalize_space(anchor.get_text(" ", strip=True))
    if label:
        return label

    image = anchor.find("img", alt=True)
    if image:
        label = normalize_space(image.get("alt", ""))
        if label:
            return label

    return ""


async def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # URL به رکورد دسته‌بندی؛ ثبت parent هنگام کشف، نه حدس بعد از پایان crawl.
    discovered: dict[str, dict[str, object]] = {}
    excluded_filter_links = 0
    excluded_non_child_links = 0
    pages_processed = 0

    concurrency_settings = ConcurrencySettings(
        min_concurrency=1,
        max_concurrency=MAX_CONCURRENCY,
        desired_concurrency=1,
    )

    crawler = BeautifulSoupCrawler(
        max_requests_per_crawl=MAX_REQUESTS,
        max_request_retries=MAX_RETRIES,
        request_handler_timeout=timedelta(seconds=REQUEST_TIMEOUT_SECONDS),
        concurrency_settings=concurrency_settings,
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
        context.log.info(f"بررسی صفحه: {requested_url}")

        soup = context.soup

        if current_url and current_url in discovered:
            # نام ثبت‌شده از لینک والد معمولاً دقیق‌تر از عنوان کلی صفحه است.
            if not discovered[current_url].get("name"):
                heading = soup.find("h1")
                if heading:
                    discovered[current_url]["name"] = normalize_space(
                        heading.get_text(" ", strip=True)
                    )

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

            label = page_label(soup, anchor)
            if len(label) < 2 or len(label) > 120:
                continue

            candidates.setdefault(child_url, label)

        requests_to_enqueue = []
        for child_url, label in candidates.items():
            if child_url not in discovered:
                discovered[child_url] = {
                    "name": label,
                    "url": child_url,
                    "parent_url": current_url,
                    "depth": len(category_path_segments(child_url)),
                }
                requests_to_enqueue.append(child_url)
            elif not discovered[child_url].get("name") and label:
                discovered[child_url]["name"] = label

        if requests_to_enqueue:
            await context.enqueue_links(requests=requests_to_enqueue)
            context.log.info(
                f"فرزند مستقیم جدید: {len(requests_to_enqueue)}"
            )

    await crawler.run([BASE_URL])

    categories = sorted(
        discovered.values(),
        key=lambda item: (int(item["depth"]), str(item["name"]), str(item["url"])),
    )

    payload = {
        "source": BASE_URL,
        "extraction_method": (
            "Crawlee recursive crawl; direct-child category links only; "
            "known facet URL patterns excluded"
        ),
        "max_requests": MAX_REQUESTS,
        "max_concurrency": MAX_CONCURRENCY,
        "category_count": len(categories),
        "review_required": True,
        "categories": categories,
    }

    report = {
        "pages_processed": pages_processed,
        "categories_discovered": len(categories),
        "filter_links_excluded": excluded_filter_links,
        "non_direct_child_links_excluded": excluded_non_child_links,
        "depth_distribution": dict(
            sorted(Counter(int(item["depth"]) for item in categories).items())
        ),
        "notes": [
            "This is a conservative discovery pass, not proof of a complete site taxonomy.",
            "Review categories with unusual names or missing parent links.",
            "The type- URL segment is not excluded globally because it may represent a real category.",
            "If the crawl reaches max_requests, increase MAX_REQUESTS only after reviewing this report.",
        ],
    }

    OUTPUT_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"دسته‌بندی‌های کشف‌شده: {len(categories)}")
    print(f"صفحات پردازش‌شده: {pages_processed}")
    print(f"لینک‌های فیلتر حذف‌شده: {excluded_filter_links}")
    print(f"لینک‌های غیرمستقیم حذف‌شده: {excluded_non_child_links}")
    print(f"فایل دسته‌بندی‌ها: {OUTPUT_FILE}")
    print(f"گزارش اجرا: {REPORT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
