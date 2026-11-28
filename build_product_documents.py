
import json
from pathlib import Path


INPUT_FILE = Path(
    r"J:\Technolife_Production_Pilot_100\products.json"
)

OUTPUT_FILE = Path(
    r"J:\Technolife_Production_Pilot_100\product_documents.jsonl"
)


def clean_text(value):
    """Convert a value to clean, single-line text."""
    if value is None:
        return ""

    return " ".join(str(value).split())


def build_document(product):
    sections = []

    title = clean_text(product.get("title"))
    brand = product.get("brand") or {}

    brand_name = clean_text(brand.get("name"))
    model = clean_text(product.get("model"))
    category = clean_text(product.get("category"))

    if title:
        sections.append(f"نام محصول: {title}")

    if brand_name:
        sections.append(f"برند: {brand_name}")

    if model:
        sections.append(f"مدل: {model}")

    if category:
        sections.append(f"دسته بندی: {category}")

    # Category path
    breadcrumbs = product.get("breadcrumbs") or []

    breadcrumb_names = [
        clean_text(item.get("name"))
        for item in breadcrumbs
        if clean_text(item.get("name"))
        and clean_text(item.get("name")) != title
        and clean_text(item.get("name")) != "تکنولایف"
    ]

    if breadcrumb_names:
        sections.append(
            "مسیر دسته بندی: " + "، ".join(breadcrumb_names)
        )

    # Product description
    description = clean_text(product.get("description"))

    if description:
        sections.append(f"توضیحات: {description}")

    # Technical specifications
    specifications = product.get("specifications") or []

    specification_lines = []
    seen_specs = set()

    for spec in specifications:
        name = clean_text(spec.get("name"))
        value = clean_text(spec.get("value"))

        if not name or not value:
            continue

        key = (name, value)

        if key in seen_specs:
            continue

        seen_specs.add(key)

        # Avoid repeating the exact description
        if name == "سایر توضیحات" and value == description:
            continue

        specification_lines.append(f"{name}: {value}")

    if specification_lines:
        sections.append(
            "مشخصات فنی: " + "؛ ".join(specification_lines)
        )

    return "\n".join(sections)


def main():
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    products = data.get("products", [])

    documents = []
    seen_ids = set()

    for product in products:
        product_id = str(product.get("product_id", "")).strip()

        if not product_id or product_id in seen_ids:
            continue

        seen_ids.add(product_id)

        document = {
            "product_id": product_id,
            "title": product.get("title"),
            "brand": (product.get("brand") or {}).get("name"),
            "category": product.get("category"),
            "url": product.get("url"),
            "text": build_document(product)
        }

        documents.append(document)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(
                json.dumps(document, ensure_ascii=False) + "\n"
            )

    print("Document generation completed.")
    print(f"Input products: {len(products)}")
    print(f"Unique documents: {len(documents)}")
    print(f"Output: {OUTPUT_FILE}")

    empty_documents = [
        d["product_id"]
        for d in documents
        if not d["text"].strip()
    ]

    print(f"Empty documents: {len(empty_documents)}")

    if empty_documents:
        print("Empty product IDs:", empty_documents)


if __name__ == "__main__":
    main()
