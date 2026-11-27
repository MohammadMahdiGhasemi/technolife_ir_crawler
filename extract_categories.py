"""استخراج لینک‌های دسته‌بندی تکنولایف با Crawlee.

اجرا:
    python extract_categories.py

خروجی:
    categories/categories.json

این مرحله فقط لینک‌های قابل مشاهده در HTML صفحه اصلی را جمع‌آوری می‌کند.
چون ساختار منوی سایت ممکن است تغییر کند، خروجی باید قبل از کراول محصولات بررسی شود.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse
from datetime import timedelta

from crawlee.crawlers import BeautifulSoupCrawler, BeautifulSoupCrawlingContext

BASE_URL = "https://www.technolife.com/"
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "categories"
OUTPUT_FILE = OUTPUT_DIR / "categories.json"

# لینک‌هایی که دسته‌بندی محصول محسوب نمی‌شوند.
EXCLUDED_PATH_PARTS = (
    "/product-", "/product/", "/cart", "/checkout", "/login",
    "/register", "/account", "/profile", "/search", "/blog",
)
EXCLUDED_LABELS = {
    "ورود", "ثبت نام", "سبد خرید", "خرید سازمانی", "فروشنده شو",
    "درباره ما", "تماس با ما", "قوانین و مقررات", "پیگیری سفارش",
}


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def is_candidate(label: str, href: str) -> bool:
    if not label or len(label) < 2 or len(label) > 90:
        return False
    if label in EXCLUDED_LABELS:
        return False
    if href.startswith(("#", "javascript:", "mailto:", "tel:")):
        return False
    path = urlparse(href).path.lower()
    if any(part in path for part in EXCLUDED_PATH_PARTS):
        return False
    return True


async def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    crawler = BeautifulSoupCrawler(
    max_requests_per_crawl=1,
    request_handler_timeout=timedelta(seconds=60),
)

    @crawler.router.default_handler
    async def handle_home(context: BeautifulSoupCrawlingContext) -> None:
        context.log.info(f"در حال بررسی منوی سایت: {context.request.url}")
        soup = context.soup

        # ابتدا فقط محدوده‌های معمول منو بررسی می‌شوند.
        anchors = soup.select("header a[href], nav a[href]")
        source_scope = "header/nav"

        # اگر سایت از تگ‌های header/nav استفاده نکرده باشد، همه لینک‌ها بررسی می‌شوند.
        if len(anchors) < 5:
            anchors = soup.select("a[href]")
            source_scope = "all-page-fallback"

        found: dict[str, dict[str, str]] = {}
        base_host = urlparse(BASE_URL).netloc

        for anchor in anchors:
            label = normalize_space(anchor.get_text(" ", strip=True))
            raw_href = (anchor.get("href") or "").strip()
            absolute_url = urljoin(BASE_URL, raw_href)
            parsed = urlparse(absolute_url)

            if parsed.scheme not in ("http", "https"):
                continue
            if parsed.netloc != base_host:
                continue
            if not is_candidate(label, absolute_url):
                continue

            # حذف پارامترهای رهگیری برای جلوگیری از URL تکراری.
            clean_url = parsed._replace(query="", fragment="").geturl()
            key = (label.casefold(), clean_url)
            found[key] = {
                "name": label,
                "url": clean_url,
                "source": source_scope,
            }

        results = sorted(found.values(), key=lambda item: item["name"])
        payload = {
            "source": BASE_URL,
            "extraction_method": "Crawlee BeautifulSoupCrawler; homepage header/nav anchors",
            "candidate_count": len(results),
            "review_required": True,
            "categories": results,
        }
        OUTPUT_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        context.log.info(f"تعداد لینک‌های کاندید ذخیره‌شده: {len(results)}")
        context.log.info(f"فایل خروجی: {OUTPUT_FILE}")

    await crawler.run([BASE_URL])


if __name__ == "__main__":
    asyncio.run(main())
