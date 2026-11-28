
import json
import re
import math
from pathlib import Path
from collections import defaultdict
from collections import defaultdict, Counter

# Project paths
BASE_DIR = Path(
    r"J:\Technolife_Production_Pilot_100"
)

INPUT_FILE = BASE_DIR / "product_documents_normalized.jsonl"

INDEX_DIR = BASE_DIR / "index"

WORDS_FILE = INDEX_DIR / "words.txt"


def load_documents():
    """
    Load all normalized product documents.
    """

    documents = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                document = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

            documents.append(document)

    return documents


def tokenize(text):
    """
    Extract words from normalized Persian and English text.
    """

    pattern = r"[^\W_]+(?:-[^\W_]+)*"

    return re.findall(pattern, text, flags=re.UNICODE)


def build_vocabulary(documents):
    """
    Build Vocabulary and calculate Document Frequency.
    """

    document_frequency = defaultdict(int)

    for document in documents:

        text = document.get("normalized_text", "")

        if not isinstance(text, str):
            raise ValueError(
                f"Invalid normalized_text in product "
                f"{document.get('product_id')}"
            )

        # Extract words from the document
        words = tokenize(text)

        # Each word must be counted only once per document
        unique_words = set(words)

        for word in unique_words:
            document_frequency[word] += 1

    # Sort vocabulary to maintain a consistent order
    vocabulary = sorted(document_frequency.keys())

    return vocabulary, document_frequency


def save_vocabulary(vocabulary, document_frequency):
    """
    Save vocabulary and DF values into words.txt.
    """

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    with WORDS_FILE.open("w", encoding="utf-8") as file:

        for word in vocabulary:

            df = document_frequency[word]

            file.write(f"{word}\t{df}\n")

def calculate_idf(vocabulary, document_frequency, total_documents):
    """
    Calculate Inverse Document Frequency for each vocabulary word.
    """

    idf_values = {}

    for word in vocabulary:

        df = document_frequency[word]

        if df <= 0 or df > total_documents:
            raise ValueError(
                f"Invalid DF for word '{word}': {df}"
            )

        idf = math.log(total_documents / df)

        idf_values[word] = idf

    return idf_values


def save_idf(idf_values):
    """
    Save IDF values into idf.json.
    """

    idf_file = INDEX_DIR / "idf.json"

    with idf_file.open("w", encoding="utf-8") as file:

        json.dump(
            idf_values,
            file,
            ensure_ascii=False,
            indent=2
        )

    return idf_file


def calculate_tf(documents):
    """
    Calculate normalized Term Frequency for each document.
    """

    tf_values = {}

    for document in documents:

        product_id = str(document["product_id"])

        text = document.get("normalized_text", "")

        words = tokenize(text)

        total_words = len(words)

        if total_words == 0:
            raise ValueError(
                f"Empty document: {product_id}"
            )

        word_counts = Counter(words)

        document_tf = {}

        for word, count in word_counts.items():

            tf = count / total_words

            document_tf[word] = tf

        tf_values[product_id] = document_tf

    return tf_values


def save_tf(tf_values):
    """
    Save normalized TF values into tf.json.
    """

    tf_file = INDEX_DIR / "tf.json"

    with tf_file.open("w", encoding="utf-8") as file:

        json.dump(
            tf_values,
            file,
            ensure_ascii=False,
            indent=2
        )

    return tf_file

def main():

    print("Loading documents...")

    documents = load_documents()

    if not documents:
        raise ValueError("No documents found.")

    # Validate product IDs
    product_ids = [
        str(document.get("product_id", "")).strip()
        for document in documents
    ]

    if any(not product_id for product_id in product_ids):
        raise ValueError("A document has an empty product ID.")

    if len(product_ids) != len(set(product_ids)):
        raise ValueError("Duplicate product IDs detected.")

    print(f"Documents loaded: {len(documents)}")

    print("Building Vocabulary...")

    vocabulary, document_frequency = build_vocabulary(
        documents
    )

    print("Saving words.txt...")

    save_vocabulary(
        vocabulary,
        document_frequency
    )
    print("Calculating IDF...")

    idf_values = calculate_idf(
        vocabulary,
        document_frequency,
        len(documents)
    )

    idf_file = save_idf(idf_values)

    print(f"IDF file: {idf_file}")

    print("\nSample IDF values:")

    for word in vocabulary[:15]:

        print(
            f"{word:<25} "
            f"IDF = {idf_values[word]:.6f}"
        )
    
    print("\nCalculating TF...")

    tf_values = calculate_tf(documents)

    tf_file = save_tf(tf_values)

    print(f"TF file: {tf_file}")

    print("\nSample TF values:")

    first_product_id = next(iter(tf_values))

    for word, value in list(
        tf_values[first_product_id].items()
    )[:15]:

        print(f"{word:<25} TF = {value:.6f}")
    # Final statistics
    total_documents = len(documents)
    total_words = len(vocabulary)

    print("\nIndexing completed successfully.")
    print("----------------------------------")
    print(f"Total documents: {total_documents}")
    print(f"Vocabulary size: {total_words}")
    print(f"Output file: {WORDS_FILE}")

    # Display some sample words
    print("\nSample Vocabulary:")

    for word in vocabulary[:15]:

        print(
            f"{word:<25} DF = "
            f"{document_frequency[word]}"
        )


if __name__ == "__main__":
    main()
