import json
import re
import unicodedata
from pathlib import Path


DATA_DIR = Path(r"J:\Technolife_Production_Pilot_100")

INPUT_FILE = DATA_DIR / "product_documents.jsonl"

OUTPUT_FILE = DATA_DIR / "product_documents_normalized.jsonl"


TRANSLATION_TABLE = str.maketrans(
    "يكى٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "یکی01234567890123456789"
)


def normalize_text(text):
    if not text:
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Persian letters and digits
    text = text.translate(TRANSLATION_TABLE)

    # Lowercase English words and model codes
    text = text.lower()

    # Convert ZWNJ to space
    text = text.replace("\u200c", " ")

    # Remove invisible characters
    text = re.sub(
        r"[\u200b\u200d\u200e\u200f\ufeff]",
        "",
        text
    )

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u064b-\u065f\u0670\u0640]",
        "",
        text
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def main():
    documents = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                documents.append(json.loads(line))

    changed_count = 0

    for document in documents:
        original = document["text"]

        normalized = normalize_text(original)

        document["normalized_text"] = normalized

        if original != normalized:
            changed_count += 1

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(
                json.dumps(
                    document,
                    ensure_ascii=False
                ) + "\n"
            )

    empty_count = sum(
        not doc["normalized_text"]
        for doc in documents
    )

    print("Normalization completed.")
    print(f"Input documents: {len(documents)}")
    print(f"Normalized documents: {len(documents)}")
    print(f"Changed documents: {changed_count}")
    print(f"Empty documents: {empty_count}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()