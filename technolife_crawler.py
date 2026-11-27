"""
کراول یک صفحه محصول تکنولایف با Crawlee و ذخیره اطلاعات در فایل JSON

پیش‌نیاز:
    Python 3.10 یا بالاتر

نصب:
    python -m pip install -r requirements.txt

اجرا:
    python technolife_crawler.py

خروجی:
    512869.json
"""

from __future__ import annotations

import asyncio
import json
import re

import httpx

from bs4 import BeautifulSoup

try:
    from httpx_curl_cffi import AsyncCurlTransport
except ImportError:
    AsyncCurlTransport = None
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse

from crawlee.crawlers import BeautifulSoupCrawler, BeautifulSoupCrawlingContext


PRODUCT_URL = (
    "https://www.technolife.com/product-512869/"
    "هدفون-بلوتوثی-سونی-مدل-wh-1000xm5-نویز-کنسلینگ"
)
PRODUCT_ID = "512869"
OUTPUT_FILE = Path(__file__).resolve().parent / f"{PRODUCT_ID}.json"


TECHNOLIFE_BASE = "https://www.technolife.com"

# Public GraphQL query used by the product page to retrieve customer reviews.
COMMENTS_QUERY = """
query get_product_comments ($code: String, $filter: CommentFilter!) {
    get_product_comments (code: $code, filter: $filter) {
        results {
            text
            name
            date
            likes
            dislikes
            score
            pros
            cons
            answers {
                reviewer
                date
                body
            }
        }
        scores {
            score
            percentage
        }
        count
        average_score
    }
}
"""


def clean_html_text(value: Any) -> str | None:
    """Remove markup while retaining paragraph boundaries."""
    if not value:
        return None
    text = BeautifulSoup(str(value), "html.parser").get_text("\n", strip=True)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line for line in lines if line)).strip() or None


def dict_records(value: Any) -> list[dict[str, Any]]:
    """Normalize an optional object/list field to valid dictionary records."""
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def is_product_description(value: str | None) -> bool:
    """Reject short copy, SEO purchase prompts, and navigation instructions."""
    if not value or len(value.strip()) < 80:
        return False

    text = re.sub(r"\s+", " ", value).strip()
    normalized = text.replace("ي", "ی").replace("ك", "ک")
    normalized = normalized.replace("\u200c", " ")

    if "لینک بالا بزنید" in normalized:
        return False
    if "برای مشاهده" in normalized and "روی لینک" in normalized:
        return False
    if (
        normalized.startswith("برای خرید")
        and ("در سایت" in normalized or "مشاهده کنید" in normalized)
        and ("قیمت روز" in normalized or "ارسال سریع" in normalized)
    ):
        return False
    if (
        normalized.startswith("قیمت و خرید")
        and len(normalized) < 180
        and ("ارسال سریع" in normalized or "ضمانت" in normalized)
    ):
        return False
    return True


def extract_labelled_product_description(soup: Any) -> str | None:
    """Extract the value belonging specifically to the 'سایر توضیحات' row."""
    for row in soup.select("#product-info li"):
        paragraphs = row.find_all("p")
        if len(paragraphs) < 2:
            continue

        label = re.sub(r"[\s:：\u200c]+", "", paragraphs[0].get_text(" ", strip=True))
        label = label.replace("ي", "ی").replace("ك", "ک")
        if label != "سایرتوضیحات":
            continue

        candidate = clean_html_text(paragraphs[1].decode_contents())
        if is_product_description(candidate):
            return candidate
    return None


def build_review_headers(product_url: str | None = None) -> dict[str, str]:
    """Build ASCII-safe headers using the actual product page as Referer."""
    referer = quote(product_url or PRODUCT_URL, safe=":/?&=#%")
    return {
        "Accept": "application/json",
        "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
        "Referer": referer,
        "Origin": TECHNOLIFE_BASE,
    }


def unwrap_graphql_review_result(body: Any) -> dict[str, Any]:
    """Validate the GraphQL envelope and return its product-comments object."""
    if not isinstance(body, dict):
        raise RuntimeError("پاسخ GraphQL ساختار JSON object ندارد.")

    errors = body.get("errors")
    if errors:
        first_error = errors[0] if isinstance(errors, list) and errors else errors
        if isinstance(first_error, dict):
            message = first_error.get("message") or str(first_error)
        else:
            message = str(first_error)
        raise RuntimeError(f"GraphQL error: {message}")

    data = body.get("data")
    if not isinstance(data, dict):
        raise RuntimeError("پاسخ API فاقد بخش get_product_comments است.")
    result = data.get("get_product_comments")
    if not isinstance(result, dict):
        raise RuntimeError("پاسخ API فاقد بخش get_product_comments است.")
    return result


def parse_review_api_result(
    result: dict[str, Any], requested_limit: int
) -> dict[str, Any]:
    """Normalize GraphQL review payloads while tolerating singleton objects."""
    reviews: list[dict[str, Any]] = []
    for item in dict_records(result.get("results")):
        replies = [
            {
                "reviewer": answer.get("reviewer"),
                "date": answer.get("date"),
                "text": clean_html_text(answer.get("body")),
            }
            for answer in dict_records(item.get("answers"))
        ]
        reviews.append(
            {
                "author": item.get("name"),
                "text": clean_html_text(item.get("text")),
                "date": item.get("date"),
                "rating": item.get("score"),
                "pros": item.get("pros") or [],
                "cons": item.get("cons") or [],
                "likes": item.get("likes"),
                "dislikes": item.get("dislikes"),
                "replies": replies,
            }
        )

    reported_count = result.get("count")
    if reported_count is not None:
        try:
            reported_count = int(reported_count)
        except (TypeError, ValueError):
            reported_count = None

    star_distribution = {
        str(item["score"]): item.get("percentage")
        for item in dict_records(result.get("scores"))
        if item.get("score") is not None
    }
    return {
        "reviews": reviews,
        "reported_count": reported_count,
        "average_score": result.get("average_score"),
        "star_distribution": star_distribution,
        "requested_limit": requested_limit,
        "endpoint": f"{TECHNOLIFE_BASE}/comment",
    }


async def fetch_all_product_reviews(
    product_code: str, product_url: str | None = None
) -> dict[str, Any]:
    """
    Retrieve all available product reviews from Technolife's GraphQL endpoint.

    A high limit is used because this product has 40 reviews. The API response
    also reports the actual total count, allowing us to check completeness.
    """
    code = str(product_code or PRODUCT_ID)
    if not code.startswith("TLP-"):
        code = f"TLP-{code}"

    variables = {
        "code": code,
        "filter": {
            "limit": 500,
            "skip": 0,
            "sort": {"field": "date", "order": "desc"},
        },
    }

    headers = build_review_headers(product_url)

    last_error: Exception | None = None

    # curl-cffi helps match a real Chrome network fingerprint on sites
    # that apply anti-bot checks. If it is unavailable, use standard httpx.
    transport = (
        AsyncCurlTransport(impersonate="chrome", default_headers=True)
        if AsyncCurlTransport is not None
        else None
    )
    if transport is None:
        headers["User-Agent"] = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        )

    async with httpx.AsyncClient(
        transport=transport,
        headers=headers,
        timeout=35,
        follow_redirects=True,
    ) as client:
        for attempt in range(3):
            try:
                response = await client.post(
                    f"{TECHNOLIFE_BASE}/comment",
                    json={"query": COMMENTS_QUERY, "variables": variables},
                )
                response.raise_for_status()
                body = response.json()
                result = unwrap_graphql_review_result(body)

                return parse_review_api_result(
                    result, requested_limit=variables["filter"]["limit"]
                )

            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                last_error = exc
                status_code = (
                    exc.response.status_code
                    if isinstance(exc, httpx.HTTPStatusError)
                    else None
                )
                retryable = (
                    status_code in (429, 500, 502, 503, 504)
                    or isinstance(exc, (httpx.TimeoutException, httpx.TransportError))
                )
                if not retryable or attempt == 2:
                    break
                await asyncio.sleep(1.5 * (attempt + 1))

    raise RuntimeError(
        f"دریافت نظرات از API تکنولایف ناموفق بود: {last_error}"
    ) from last_error


async def enrich_product_with_all_reviews(
    product: dict[str, Any],
    log: Any,
) -> None:
    """Replace the 10 embedded sample reviews with the complete API result."""
    try:
        result = await fetch_all_product_reviews(
            product.get("product_code") or product.get("product_id") or PRODUCT_ID,
            product.get("url"),
        )

        reviews = result["reviews"]
        reported_count = result["reported_count"]

        product["reviews"] = reviews
        product.setdefault("rating", {})
        if result["average_score"] is not None:
            product["rating"]["average"] = result["average_score"]
        if reported_count is not None:
            product["rating"]["review_count"] = reported_count

        product["rating"]["extracted_review_count"] = len(reviews)
        product["rating"]["star_distribution"] = result["star_distribution"]

        is_complete = (
            len(reviews) >= reported_count
            if isinstance(reported_count, int)
            else None
        )
        product["review_extraction"] = {
            "status": "success" if is_complete is True else "partial",
            "method": "Technolife GraphQL get_product_comments",
            "endpoint": result["endpoint"],
            "requested_limit": result["requested_limit"],
            "extracted_count": len(reviews),
            "reported_total_count": reported_count,
            "is_complete": is_complete,
        }

        log.info(
            f"نظرات دریافت‌شده: {len(reviews)} از "
            f"{reported_count if reported_count is not None else 'نامشخص'}"
        )

    except Exception as exc:
        # Keep the sample reviews from the HTML, but make the incomplete state explicit.
        product["review_extraction"] = {
            "status": "failed",
            "method": "Technolife GraphQL get_product_comments",
            "extracted_count": len(product.get("reviews", [])),
            "reported_total_count": product.get("rating", {}).get("review_count"),
            "is_complete": False,
            "error": str(exc),
        }
        log.warning(
            "استخراج کامل نظرات انجام نشد؛ نظرات نمونه HTML حفظ شدند. "
            f"جزئیات: {exc}"
        )



def load_json_ld_product(soup: Any) -> dict[str, Any]:
    """پیدا کردن شیء Product در اسکریپت‌های JSON-LD."""
    found: list[dict[str, Any]] = []

    def walk(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            item_type = value.get("@type")
            if item_type == "Product" or (
                isinstance(item_type, list) and "Product" in item_type
            ):
                found.append(value)
            if "@graph" in value:
                walk(value["@graph"])

    for script_tag in soup.select('script[type="application/ld+json"]'):
        raw = script_tag.string or script_tag.get_text()
        try:
            walk(json.loads(raw))
        except (json.JSONDecodeError, TypeError):
            continue

    return found[0] if found else {}


def load_next_data(soup: Any) -> dict[str, Any]:
    """خواندن داده‌های محصول از متغیر داخلی Next.js."""
    script_tag = soup.find("script", id="__NEXT_DATA__")
    if script_tag is None:
        return {}

    raw = script_tag.string or script_tag.get_text()
    try:
        root = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}

    if not isinstance(root, dict):
        return {}

    props = root.get("props")
    page_props = props.get("pageProps") if isinstance(props, dict) else None
    dehydrated_state = (
        page_props.get("dehydratedState") if isinstance(page_props, dict) else None
    )
    queries = (
        dehydrated_state.get("queries")
        if isinstance(dehydrated_state, dict)
        else []
    )
    if not isinstance(queries, list):
        return {}

    for query in queries:
        if not isinstance(query, dict):
            continue
        state = query.get("state")
        data = state.get("data") if isinstance(state, dict) else None
        if isinstance(data, dict) and isinstance(data.get("product_info"), dict):
            return data

    return {}


def timestamp_from_milliseconds(value: Any) -> str | None:
    """تبدیل تاریخ میلی‌ثانیه‌ای به تاریخ قابل خواندن."""
    if value in (None, ""):
        return None
    try:
        return datetime.fromtimestamp(
            float(value) / 1000, tz=timezone.utc
        ).isoformat()
    except (TypeError, ValueError, OSError):
        return str(value)


def extract_breadcrumbs(soup: Any) -> list[dict[str, Any]]:
    """Find BreadcrumbList objects in JSON-LD, including nested @graph nodes."""
    breadcrumbs: list[dict[str, Any]] = []
    seen: set[tuple[str | None, str | None]] = set()

    def walk(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item)
            return
        if not isinstance(value, dict):
            return

        item_type = value.get("@type")
        types = item_type if isinstance(item_type, list) else [item_type]
        if "BreadcrumbList" in types:
            for entry in value.get("itemListElement", []) or []:
                if not isinstance(entry, dict):
                    continue
                item = entry.get("item") or {}
                if isinstance(item, str):
                    item = {"@id": item}
                if not isinstance(item, dict):
                    continue
                name = item.get("name") or entry.get("name")
                url = item.get("@id") or item.get("url") or entry.get("url")
                pair = (name, url)
                if pair not in seen:
                    seen.add(pair)
                    breadcrumbs.append({"name": name, "url": url})

        for nested in value.values():
            if isinstance(nested, (dict, list)):
                walk(nested)

    for script_tag in soup.select('script[type="application/ld+json"]'):
        raw = script_tag.string or script_tag.get_text()
        try:
            walk(json.loads(raw))
        except (json.JSONDecodeError, TypeError):
            continue
    return breadcrumbs


def infer_model_from_title(title: str | None) -> str | None:
    """Fallback model extraction when the site's structured model field is empty."""
    if not title:
        return None
    code = r"([A-Za-z0-9]+(?:[-./][A-Za-z0-9]+)*)"
    marker = re.search(
        rf"(?:مدل|کد|model|Ù…Ø¯Ù„|Ú©Ø¯)\s*[:：-]?\s*{code}",
        title,
        re.IGNORECASE,
    )
    if marker and re.search(r"\d", marker.group(1)):
        return marker.group(1)

    # Without an explicit marker, accept only letter+digit SKUs and avoid
    # numbers immediately labelled as voltage, power, dimensions or size.
    for match in re.finditer(r"(?<![A-Za-z0-9])(?=[A-Za-z0-9./-]*[A-Za-z])(?=[A-Za-z0-9./-]*\d)[A-Za-z0-9]+(?:[-./][A-Za-z0-9]+)*(?![A-Za-z0-9])", title):
        prefix = title[max(0, match.start() - 24):match.start()].lower()
        token = match.group(0)
        if re.search(r"(?:ولت|ولتی|وات|اینچ|سانتی\s*متر|میلی\s*متر)\s*$", prefix):
            continue
        if re.fullmatch(r"\d+(?:v|w|mm|cm|inch)", token, re.IGNORECASE):
            continue
        return token
    return None


def clean_meta_text(value: str | None) -> str | None:
    """Normalize whitespace and trim separator artifacts without inventing text."""
    if not value:
        return None
    value = re.sub(r"\s*;\s*", "؛ ", value)
    value = re.sub(r"\s*\|\s*", " ", value)
    value = re.sub(r"(?:؛\s*){2,}", "؛ ", value)
    value = re.sub(r"\s+([،؛.!؟])", r"\1", value)
    value = re.sub(r"([،؛.!؟])(?=\S)", r"\1 ", value)
    value = re.sub(r"\s+", " ", value).strip(" ؛،|-/")
    return value or None



def detect_visible_price_unit(
    soup: Any,
    regular_price: Any = None,
    discounted_price: Any = None,
) -> str | None:
    """Detect a currency label adjacent to one of this product's primary prices."""
    body = soup.body if getattr(soup, "body", None) is not None else soup
    visible_text = body.get_text(" ", strip=True)
    digit_map = str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
        "01234567890123456789",
    )
    visible_text = visible_text.translate(digit_map).replace("\u00a0", " ")
    visible_text = visible_text.replace("٬", ",").replace("،", ",")
    visible_text = re.sub(r"\s+", " ", visible_text)

    price_variants: list[str] = []
    for value in (discounted_price, regular_price):
        if value is None:
            continue
        try:
            numeric_value = int(float(value))
        except (TypeError, ValueError, OverflowError):
            continue
        if numeric_value < 0:
            continue
        for variant in (f"{numeric_value:,}", str(numeric_value)):
            if variant not in price_variants:
                price_variants.append(variant)

    if not price_variants:
        return None

    for label in ("تومان", "ریال"):
        for match in re.finditer(re.escape(label), visible_text):
            prefix = visible_text[max(0, match.start() - 48):match.start()].rstrip()
            suffix = visible_text[match.end():match.end() + 48].lstrip()
            if any(
                re.search(rf"(?<!\d){re.escape(variant)}\s*$", prefix)
                or re.match(rf"{re.escape(variant)}(?!\d)", suffix)
                for variant in price_variants
            ):
                return label
    return None

def rating_source_conflicts(
    product_info: dict[str, Any], aggregate_rating: dict[str, Any]
) -> list[str]:
    """Report disagreements between the primary Next.js rating and JSON-LD."""
    conflicts: list[str] = []
    for field, jsonld_field, label in (
        ("score_count", "reviewCount", "تعداد امتیازها"),
        ("score_avg", "ratingValue", "میانگین امتیاز"),
    ):
        primary_value = product_info.get(field)
        jsonld_value = aggregate_rating.get(jsonld_field)
        if primary_value is None or jsonld_value is None:
            continue
        try:
            equal = float(primary_value) == float(jsonld_value)
        except (TypeError, ValueError):
            equal = str(primary_value).strip() == str(jsonld_value).strip()
        if not equal:
            conflicts.append(
                f"{label} بین Next.js و JSON-LD ناسازگار است "
                f"(Next.js={primary_value!r}، JSON-LD={jsonld_value!r})؛ "
                "مقدار Next.js به‌عنوان منبع اصلی حفظ شد."
            )
    return conflicts


def extract_product(soup: Any, page_url: str) -> dict[str, Any]:
    """استخراج مشخصات، قیمت، فروشندگان، توضیحات، تصاویر و نظرات."""
    product_ld = load_json_ld_product(soup)
    page_data = load_next_data(soup)
    product_info = page_data.get("product_info", {})

    canonical_tag = soup.select_one('link[rel="canonical"]')
    canonical_url = canonical_tag.get("href") if canonical_tag else None

    title_tag = soup.title
    heading_tag = soup.select_one("h1#pdp_name, h1")
    title = (
        product_info.get("title")
        or product_ld.get("name")
        or (heading_tag.get_text(" ", strip=True) if heading_tag else None)
        or (title_tag.get_text(strip=True) if title_tag else None)
    )

    brand_value = product_info.get("brand") or product_ld.get("brand") or {}
    brand = brand_value if isinstance(brand_value, dict) else {"name": brand_value}
    category_value = product_info.get("category") or {}
    category = category_value if isinstance(category_value, dict) else {"name": category_value}
    color_items_value = product_info.get("color_items") or []
    color_items = color_items_value if isinstance(color_items_value, list) else [color_items_value]
    primary_color = color_items[0] if color_items and isinstance(color_items[0], dict) else {}

    ld_offers = product_ld.get("offers") or {}
    if not isinstance(ld_offers, dict):
        ld_offers = {}

    regular_price = primary_color.get("price")
    if regular_price is None:
        regular_price = ld_offers.get("highPrice")
    discounted_price = primary_color.get("discounted_price")
    if discounted_price is None:
        discounted_price = ld_offers.get("lowPrice")

    # گردآوری پیشنهادهای فروشندگان، شامل حالت‌های پرداخت اقساطی.
    offers: list[dict[str, Any]] = []
    for color_group in dict_records(page_data.get("seller_items_component")):
        color_value = color_group.get("color") or {}
        color_name = color_value.get("value") if isinstance(color_value, dict) else color_value

        for seller in dict_records(color_group.get("seller_items")):
            offers.append(
                {
                    "seller": seller.get("seller"),
                    "seller_code": seller.get("seller_code"),
                    "color": color_name,
                    "price": seller.get("price"),
                    "discount_percent": seller.get("discount"),
                    "discounted_price": seller.get("discounted_price"),
                    "guarantee": seller.get("guarantee"),
                    "stock": seller.get("stock_text"),
                    "delivery": seller.get("delivery_text"),
                    "payment_type": "standard",
                }
            )

        for cluster in dict_records(color_group.get("cluster_seller_items")):
            cluster_type = cluster.get("cluster_type") or {}
            payment_type = cluster_type.get("name") if isinstance(cluster_type, dict) else cluster_type
            for seller in dict_records(cluster.get("seller_items")):
                offers.append(
                    {
                        "seller": seller.get("seller"),
                        "seller_code": seller.get("seller_code"),
                        "color": color_name,
                        "price": seller.get("price"),
                        "discount_percent": seller.get("discount"),
                        "discounted_price": seller.get("discounted_price"),
                        "guarantee": seller.get("guarantee"),
                        "stock": seller.get("stock_text"),
                        "delivery": seller.get("delivery_text"),
                        "payment_type": payment_type,
                    }
                )

    # تبدیل مشخصات فنی گروه‌بندی‌شده به فهرست.
    specifications: list[dict[str, Any]] = []
    for group in dict_records(page_data.get("configurations_component")):
        for item in dict_records(group.get("info")):
            specifications.append(
                {
                    "group": group.get("title"),
                    "name": item.get("item"),
                    "value": item.get("value"),
                }
            )

    # نظرات نمونه‌ای که در HTML اولیه قرار گرفته‌اند.
    reviews: list[dict[str, Any]] = []
    sample_comments = page_data.get("sample_comments") or []
    if not isinstance(sample_comments, list):
        sample_comments = [sample_comments]
    for review in sample_comments:
        if not isinstance(review, dict):
            continue
        author = review.get("author") or {}
        rating = review.get("reviewRating") or {}
        reviews.append(
            {
                "author": author.get("name") if isinstance(author, dict) else author,
                "text": review.get("reviewBody"),
                "date": timestamp_from_milliseconds(review.get("datePublished")),
                "rating": rating.get("ratingValue") if isinstance(rating, dict) else rating,
            }
        )

    # اگر داده‌های Next.js موجود نبود، از نظرات JSON-LD استفاده می‌شود.
    if not reviews:
        jsonld_reviews = product_ld.get("review") or []
        if not isinstance(jsonld_reviews, list):
            jsonld_reviews = [jsonld_reviews]
        for review in jsonld_reviews:
            if not isinstance(review, dict):
                continue
            author = review.get("author") or {}
            rating = review.get("reviewRating") or {}
            reviews.append(
                {
                    "author": author.get("name") if isinstance(author, dict) else author,
                    "text": review.get("reviewBody"),
                    "date": review.get("datePublished"),
                    "rating": rating.get("ratingValue") if isinstance(rating, dict) else rating,
                }
            )

    # متن معرفی محصول ممکن است در داده ساختاریافته یا کانتینرهای مختلف HTML باشد.
    description_candidates = [
        product_info.get("description"),
        product_info.get("product_description"),
    ]
    description = None
    for candidate in description_candidates:
        if isinstance(candidate, str):
            candidate = clean_html_text(candidate)
            if is_product_description(candidate):
                description = candidate
                break

    if not description:
        description = extract_labelled_product_description(soup)

    if not description:
        candidate = clean_html_text(product_ld.get("description"))
        if is_product_description(candidate):
            description = candidate

    if not description:
        description_selectors = (
            "[itemprop='description']",
            "[class*='product-description']",
            "[class*='productDescription']",
            "[id*='description']",
            "div[class*='description']",
            "section[class*='description']",
        )
        for selector in description_selectors:
            for description_tag in soup.select(selector):
                candidate = clean_html_text(description_tag.decode_contents()) or ""
                if is_product_description(candidate):
                    description = candidate
                    break
            if description:
                break

    # ساخت آدرس کامل تصاویر.
    images: list[str] = []
    sub_images = product_info.get("sub_images") or []
    if not isinstance(sub_images, list):
        sub_images = [sub_images]
    for image_item in sub_images:
        if not isinstance(image_item, dict):
            continue
        image_path = image_item.get("image")
        if image_path:
            images.append(urljoin(page_url, str(image_path)))

    jsonld_images = product_ld.get("image") or []
    if isinstance(jsonld_images, str):
        jsonld_images = [jsonld_images]
    if not isinstance(jsonld_images, list):
        jsonld_images = []
    if not images:
        for image_path in jsonld_images:
            if isinstance(image_path, str) and image_path:
                images.append(urljoin(page_url, image_path))

    primary_image = primary_color.get("image") or {}
    main_image_path = primary_image.get("image") if isinstance(primary_image, dict) else None
    if main_image_path:
        main_image = urljoin(page_url, main_image_path)
    elif jsonld_images and isinstance(jsonld_images[0], str):
        main_image = urljoin(page_url, jsonld_images[0])
    else:
        main_image = None

    if main_image and main_image not in images:
        images.insert(0, main_image)

    # متادیتای صفحه.
    meta_description_tag = soup.select_one('meta[name="description"]')
    meta_keywords_tag = soup.select_one('meta[name="keywords"]')

    meta_description = clean_meta_text(
        meta_description_tag.get("content") if meta_description_tag else None
    )
    meta_keywords = (
        [
            item.strip()
            for item in (meta_keywords_tag.get("content") or "").split(",")
            if item.strip()
        ]
        if meta_keywords_tag
        else []
    )

    aggregate_rating = product_ld.get("aggregateRating") or {}
    if not isinstance(aggregate_rating, dict):
        aggregate_rating = {}
    rating_average = product_info.get("score_avg")
    if rating_average is None:
        rating_average = aggregate_rating.get("ratingValue")

    review_count = product_info.get("score_count")
    if review_count is None:
        review_count = aggregate_rating.get("reviewCount")

    # واحد را فقط وقتی تأیید می‌کنیم که برچسب تومان/ریال کنار یکی از
    # قیمت‌های اصلی همین محصول در متن قابل مشاهده صفحه آمده باشد.
    visible_price_unit = detect_visible_price_unit(
        soup, regular_price=regular_price, discounted_price=discounted_price
    )

    # ثبت تناقض‌های احتمالی صفحه، بدون تغییر دادن داده اصلی.
    data_quality_notes: list[str] = []
    if not visible_price_unit and (regular_price is not None or discounted_price is not None):
        data_quality_notes.append(
            "واحد نمایش قیمت در HTML قابل تأیید نبود؛ مقدار خام بدون تبدیل نگهداری شده است."
        )
    if visible_price_unit == "تومان" and str(ld_offers.get("priceCurrency") or "").upper() == "IRR":
        data_quality_notes.append(
            "برچسب قیمت قابل مشاهده صفحه «تومان» است، اما JSON-LD مقدار priceCurrency=IRR را اعلام می‌کند؛ "
            "واحد نمایش از HTML ثبت شد و ادعای JSON-LD جداگانه حفظ شد."
        )
    data_quality_notes.extend(
        rating_source_conflicts(product_info, aggregate_rating)
    )

    if title and "XM5" in title.upper() and meta_description:
        if "XM6" in meta_description.upper():
            data_quality_notes.append(
                "عنوان محصول به XM5 اشاره دارد، اما توضیحات متای صفحه به XM6 نیز اشاره می‌کند."
            )

    anc_specs = [
        spec
        for spec in specifications
        if spec.get("name") and "ANC" in spec["name"].upper()
    ]
    if (
        anc_specs
        and "ندارد" in str(anc_specs[0].get("value"))
        and description
        and "حذف نویز" in description
    ):
        data_quality_notes.append(
            "بین مقدار ویژگی ANC در مشخصات و متن معرفی محصول درباره حذف نویز، احتمال ناسازگاری وجود دارد."
        )

    product_path = urlparse(page_url).path
    product_id_match = re.search(r"(?:^|/)product-(\d+)(?:/|$)", product_path)
    if product_id_match:
        product_id = product_id_match.group(1)
    else:
        product_id = None
        for candidate_id in (
            product_info.get("code"),
            product_ld.get("sku"),
            product_ld.get("mpn"),
        ):
            if candidate_id is None:
                continue
            candidate_value = str(candidate_id).strip()
            candidate_match = re.fullmatch(r"(?:TLP[-_])?(\d+)", candidate_value, re.IGNORECASE)
            if candidate_match:
                product_id = candidate_match.group(1)
                break
        if product_id is None and canonical_url:
            canonical_path = urlparse(urljoin(page_url, canonical_url)).path
            canonical_match = re.search(r"(?:^|/)product-(\d+)(?:/|$)", canonical_path)
            if canonical_match:
                product_id = canonical_match.group(1)

    return {
        "product_id": product_id,
        "product_code": product_info.get("code") or product_ld.get("sku"),
        "title": title,
        "model": product_info.get("model") or infer_model_from_title(title),
        "brand": {
            "name": brand.get("name"),
            "english_name": brand.get("enName"),
        },
        "category": category.get("name"),
        "url": urljoin(
            page_url,
            product_info.get("canonical") or canonical_url or page_url,
        ),
        "color": (
            primary_color.get("color").get("value")
            if isinstance(primary_color.get("color"), dict)
            else primary_color.get("color")
        ),
        "price": {
            "regular": regular_price,
            "discounted": discounted_price,
            "currency": visible_price_unit,
            "currency_code": None,
            "source_currency_code": ld_offers.get("priceCurrency"),
            "unit_status": (
                "verified_source_display_unit"
                if visible_price_unit
                else "unverified_source_metadata" if regular_price is not None or discounted_price is not None
                else "unverified"
            ),
            "discount_percent": primary_color.get("discount"),
        },
        "rating": {
            "average": rating_average,
            "review_count": review_count,
            "sample_reviews_extracted": len(reviews),
        },
        "availability": product_info.get("is_available"),
        "offers": offers,
        "specifications": specifications,
        "description": description,
        "reviews": reviews,
        "images": images,
        "breadcrumbs": extract_breadcrumbs(soup),
        "seo": {
            "page_title": title_tag.get_text(strip=True) if title_tag else None,
            "meta_description": meta_description,
            "meta_keywords": meta_keywords,
        },
        "data_quality_notes": data_quality_notes,
        "extraction_sources": [
            "Next.js __NEXT_DATA__",
            "Schema.org JSON-LD",
            "HTML DOM",
        ],
        "crawl_time_utc": datetime.now(timezone.utc).isoformat(),
    }


async def main() -> None:
    # چون داده‌های صفحه در HTML اولیه وجود دارند، فعلاً HTTP crawler کافی است.
    crawler = BeautifulSoupCrawler(max_requests_per_crawl=1)

    @crawler.router.default_handler
    async def request_handler(context: BeautifulSoupCrawlingContext) -> None:
        context.log.info(f"در حال کراول صفحه: {context.request.url}")

        product = extract_product(context.soup, context.request.url)

        if not product.get("title"):
            raise ValueError(
                "عنوان محصول پیدا نشد؛ ممکن است ساختار صفحه تغییر کرده باشد."
            )

        # نظرات نمونه HTML با فهرست کامل دریافتی از API جایگزین می‌شوند.
        await enrich_product_with_all_reviews(product, context.log)

        with OUTPUT_FILE.open("w", encoding="utf-8") as output:
            json.dump(product, output, ensure_ascii=False, indent=2)

        # ذخیره همان رکورد در Dataset خود Crawlee.
        await context.push_data(product)

        context.log.info(
            f"استخراج انجام شد: {product['title']} | "
            f"نظرات نمونه: {len(product['reviews'])} | "
            f"مشخصات: {len(product['specifications'])}"
        )
        context.log.info(f"فایل خروجی ذخیره شد: {OUTPUT_FILE}")

    await crawler.run([PRODUCT_URL])


if __name__ == "__main__":
    asyncio.run(main())
