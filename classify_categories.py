"""Classify Technolife category URLs into category, facet, brand, or unknown.

Input:
    categories/categories.json

Outputs:
    categories/classified/categories_classification.json
    categories/classified/real_categories.json
    categories/classified/facets.json
    categories/classified/brands.json
    categories/classified/unknown.csv
    categories/classified/classification_summary.json

Optional manual overrides:
    categories/category_overrides.json

Override example:
{
  "https://www.technolife.com/category/home-app/type-built-in": "category"
}

Allowed override values: category, facet, brand, unknown.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "categories" / "categories.json"
OVERRIDES_FILE = BASE_DIR / "categories" / "category_overrides.json"
OUTPUT_DIR = BASE_DIR / "categories" / "classified"

ALLOWED_CLASSES = {"category", "facet", "brand", "unknown"}

# URL segments that strongly indicate a product-brand landing page.
BRAND_PREFIXES = ("brand-",)

# URL segments that strongly indicate filter/facet pages.
FACET_PREFIXES = (
    "price-", "color-", "size-", "capacity-", "storage-", "ram-",
    "resolution-", "refresh-rate-", "screen-size-", "sim-card-",
    "operating-system-", "connectivity-", "gender-", "type-",
    "weight-", "material-", "voltage-", "power-", "feature-",
    "condition-", "warranty-", "seller-", "availability-",
)
FACET_EXACT = {
    "sort", "sort-by", "popular", "newest", "cheapest",
    "most-expensive", "discount", "in-stock",
}
GENERIC_NAMES = {
    "", "image", "نمایش همه", "مشاهده همه", "همه", "بیشتر",
    "ادامه مطلب", "مشاهده محصولات",
}


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def url_segments(url: str) -> list[str]:
    return [part for part in urlparse(url).path.split("/") if part]


def validate_category_records(records: list[dict]) -> None:
    """Reject empty source data so a failed discovery cannot erase classifications."""
    if not isinstance(records, list):
        raise ValueError("The 'categories' field must be a list.")
    if not records:
        raise ValueError("The category source is empty; existing classifications were left untouched.")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Every category source record must be a JSON object.")


def classify(record: dict, overrides: dict[str, str]) -> tuple[str, str, bool]:
    url = str(record.get("url", "")).strip()
    name = str(record.get("name", "")).strip()
    parsed = urlparse(url)
    segments = url_segments(url)
    category_segments = segments[1:] if segments and segments[0] == "category" else []

    if (
        parsed.scheme not in {"http", "https"}
        or parsed.netloc.lower() not in {"www.technolife.com", "technolife.com"}
        or not category_segments
    ):
        return "unknown", "invalid_or_non_category_url", True

    override = overrides.get(url)
    if override in ALLOWED_CLASSES:
        return override, "manual_override", False

    if name.casefold() in {x.casefold() for x in GENERIC_NAMES}:
        return "unknown", "generic_or_missing_name", True

    lowered = [segment.lower() for segment in category_segments]

    if any(segment.startswith(BRAND_PREFIXES) for segment in lowered):
        return "brand", "brand_url_segment", False

    if any(segment in FACET_EXACT for segment in lowered):
        return "facet", "known_filter_segment", False

    if any(segment.startswith(FACET_PREFIXES) for segment in lowered):
        # These URL patterns indicate facet pages. Keep them separate from
        # taxonomy categories; manual overrides can promote genuine categories.
        return "facet", "facet_url_segment_requires_semantic_review", True

    # Structural validation: depth must agree with the number of URL segments.
    expected_depth = len(category_segments)
    try:
        recorded_depth = int(record.get("depth"))
    except (TypeError, ValueError):
        recorded_depth = -1

    if recorded_depth != expected_depth:
        return "unknown", "depth_url_mismatch", True

    return "category", "ordinary_category_path", False


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input not found: {INPUT_FILE}\n"
            "Place the latest categories.json inside the project's categories folder."
        )

    source = load_json(INPUT_FILE)
    if not isinstance(source, dict):
        raise ValueError("The category source root must be a JSON object.")
    records = source.get("categories", [])
    validate_category_records(records)

    overrides = load_json(OVERRIDES_FILE) if OVERRIDES_FILE.exists() else {}
    if not isinstance(overrides, dict):
        raise ValueError("category_overrides.json must contain a JSON object.")

    known_urls = {str(r.get("url", "")).strip() for r in records}
    parent_missing = {
        url for url in known_urls
        if url and any(
            str(r.get("url", "")).strip() == url
            and r.get("parent_url")
            and str(r.get("parent_url")).strip() not in known_urls
            for r in records
        )
    }

    classified = []
    for record in records:
        item = dict(record)
        label, reason, review = classify(item, overrides)

        if str(item.get("url", "")).strip() in parent_missing:
            label, reason, review = "unknown", "parent_url_not_found_in_source", True

        item["record_type"] = label
        item["classification_reason"] = reason
        item["manual_review_required"] = review
        classified.append(item)

    # Keep all source records in the master output; split views are convenience files.
    groups = {
        label: [r for r in classified if r["record_type"] == label]
        for label in sorted(ALLOWED_CLASSES)
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(OUTPUT_DIR / "categories_classification.json", {
        "source_file": str(INPUT_FILE.relative_to(BASE_DIR)),
        "source_category_count": len(records),
        "classification_method": "conservative_url_rules_with_manual_overrides",
        "review_required": any(r["manual_review_required"] for r in classified),
        "records": classified,
    })
    save_json(OUTPUT_DIR / "real_categories.json", {
        "count": len(groups["category"]),
        "categories": groups["category"],
    })
    save_json(OUTPUT_DIR / "facets.json", {
        "count": len(groups["facet"]),
        "facets": groups["facet"],
    })
    save_json(OUTPUT_DIR / "brands.json", {
        "count": len(groups["brand"]),
        "brands": groups["brand"],
    })
    save_json(OUTPUT_DIR / "unknown.json", {
        "count": len(groups["unknown"]),
        "unknown": groups["unknown"],
    })

    review_rows = [
        r for r in classified if r["manual_review_required"]
    ]
    with (OUTPUT_DIR / "manual_review.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name", "url", "parent_url", "depth",
                "record_type", "classification_reason",
            ],
        )
        writer.writeheader()
        for r in review_rows:
            writer.writerow({key: r.get(key, "") for key in writer.fieldnames})

    summary = {
        "source_count": len(records),
        "counts_by_type": dict(Counter(r["record_type"] for r in classified)),
        "manual_review_count": len(review_rows),
        "manual_override_count": sum(
            r["classification_reason"] == "manual_override" for r in classified
        ),
        "outputs": [
            "categories_classification.json",
            "real_categories.json",
            "facets.json",
            "brands.json",
            "unknown.json",
            "manual_review.csv",
        ],
        "important_note": (
            "type-/gender- paths are initially classified as facets and flagged "
            "for review. Promote genuine taxonomy categories through "
            "categories/category_overrides.json."
        ),
    }
    save_json(OUTPUT_DIR / "classification_summary.json", summary)

    print("Category classification completed.")
    print(f"Source records: {len(records)}")
    for label in ("category", "facet", "brand", "unknown"):
        print(f"{label}: {len(groups[label])}")
    print(f"Manual review required: {len(review_rows)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
