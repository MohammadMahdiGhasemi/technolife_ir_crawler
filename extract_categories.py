"""استخراج درخت دسته‌بندی‌های تکنولایف با Crawlee.

اجرا:
    python extract_categories.py

خروجی:
    categories/categories.json

این نسخه فقط URLهایی را بررسی می‌کند که مسیر آن‌ها با /category/ شروع شود؛
صفحات ثابت، لندینگ‌ها، مقایسه و سایر لینک‌های غیر دسته‌بندی وارد خروجی نمی‌شوند.
"""
from __future__ import annotations

import asyncio
import json
import re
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

# برای جلوگیری از فشار به سایت، همزمانی و تعداد صفحات محدود شده‌اند.
MAX_REQUESTS = 500
MAX_CONCURRENCY = 3
REQUEST_TIMEOUT_SECONDS = 60


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_url(raw_url: str, base_url: str) -> str | None:
    """URL داخلی و معتبر دسته‌بندی را به شکل یکتا برمی‌گرداند."""
    absolute_url = urljoin(base_url, raw_url.strip())
    parsed = urlparse(absolute_url)

    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.netloc != BASE_HOST:
        return None

    # فقط مسیرهای دسته‌بندی؛ مسیرهای محصول و صفحات عمومی حذف می‌شوند.
    if not parsed.path.startswith("/category/"):
        return None

    clean_path = re.sub(r"/+", "/", parsed.path).rstrip("/")
    if clean_path == "/category":
        return None

    return urlunparse(("https", BASE_HOST, clean_path, "", "", ""))


def infer_parent_url(category_url: str, known_urls: set[str]) -> str | None:
    """نزدیک‌ترین مسیر دسته‌بندیِ والد را از URLهای کشف‌شده پیدا می‌کند."""
    parsed = urlparse(category_url)
    segments = [part for part in parsed.path.split("/") if part]

    for length in range(len(segments) - 1, 1, -1):
        candidate_path = "/" + "/".join(segments[:length])
        candidate = f"https://{BASE_HOST}{candidate_path}"
        if candidate in known_urls:
            return candidate
    return None


async def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # URL -> metadata. نگهداری در حافظه برای حذف تکرار و ساخت درخت.
    discovered: dict[str, dict[str, str | None]] = {}

    concurrency_settings = ConcurrencySettings(
    min_concurrency=1,
    max_concurrency=MAX_CONCURRENCY,
    desired_concurrency=1,
)

    crawler = BeautifulSoupCrawler(
        max_requests_per_crawl=MAX_REQUESTS,
        max_request_retries=2,
        request_handler_timeout=timedelta(
            seconds=REQUEST_TIMEOUT_SECONDS
        ),
        concurrency_settings=concurrency_settings,
    )

    @crawler.router.default_handler
    async def handle_category_page(context: BeautifulSoupCrawlingContext) -> None:
        requested_url = context.request.url
        current_url = normalize_url(requested_url, BASE_URL)
        is_homepage = urlparse(requested_url).path in {"", "/"}
        if not current_url and not is_homepage:
            return

        context.log.info(f"بررسی صفحه: {requested_url}")
        soup = context.soup
        child_requests: list[str] = []

        # صفحه اصلی فقط نقطه شروع کشف دسته‌هاست و خودش دسته محسوب نمی‌شود.
        if current_url:
            page_title = soup.find("h1") or soup.find("title")
            page_name = normalize_space(page_title.get_text(" ", strip=True)) if page_title else ""
            if not page_name:
                page_name = normalize_space(soup.title.get_text(" ", strip=True)) if soup.title else ""

            discovered.setdefault(
                current_url,
                {"name": page_name or current_url.rsplit("/", 1)[-1], "url": current_url},
            )

        for anchor in soup.select("a[href]"):
            child_url = normalize_url(anchor.get("href", ""), current_url)
            if not child_url or child_url == current_url:
                continue

            label = normalize_space(anchor.get_text(" ", strip=True))
            if len(label) < 2 or len(label) > 100:
                continue

            # اگر URL قبلاً کشف شده، نام ثبت‌شده را بی‌دلیل بازنویسی نمی‌کنیم.
            discovered.setdefault(child_url, {"name": label, "url": child_url})
            if child_url not in child_requests:
                child_requests.append(child_url)

        if child_requests:
            await context.enqueue_links(requests=child_requests)
            context.log.info(f"زیر‌دسته‌های کاندید این صفحه: {len(child_requests)}")

    await crawler.run([BASE_URL])

    # والد هر دسته با نزدیک‌ترین URL والدِ موجود در مجموعه تعیین می‌شود.
    all_urls = set(discovered)
    categories = []
    for url, item in discovered.items():
        parent_url = infer_parent_url(url, all_urls)
        categories.append(
            {
                "name": item["name"],
                "url": url,
                "parent_url": parent_url,
                "depth": len([part for part in urlparse(url).path.split("/") if part]) - 1,
            }
        )

    categories.sort(key=lambda item: (item["depth"], item["name"], item["url"]))
    payload = {
        "source": BASE_URL,
        "extraction_method": "Crawlee recursive crawl of internal /category/ links",
        "max_requests": MAX_REQUESTS,
        "max_concurrency": MAX_CONCURRENCY,
        "category_count": len(categories),
        "review_required": True,
        "categories": categories,
    }

    OUTPUT_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"تعداد دسته‌بندی‌های کشف‌شده: {len(categories)}")
    print(f"فایل خروجی: {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
