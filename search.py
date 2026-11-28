
import json
import sys

from collections import Counter
from pathlib import Path

from normalize_product_documents import normalize_text
from indexer import tokenize
from similarity import cosine_similarity


# Project paths
BASE_DIR = Path(r"J:\Technolife_Production_Pilot_100")

INDEX_DIR = BASE_DIR / "index"

VECTORS_FILE = INDEX_DIR / "vectors.json"
IDF_FILE = INDEX_DIR / "idf.json"
PRODUCTS_FILE = BASE_DIR / "products.json"

RESULTS_FILE = BASE_DIR / "results.txt"


def load_json(file_path):
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_search_data():
    """Load vocabulary, IDF, product vectors and product metadata."""

    vector_data = load_json(VECTORS_FILE)
    idf_values = load_json(IDF_FILE)
    product_data = load_json(PRODUCTS_FILE)

    vocabulary = vector_data["vocabulary"]
    product_vectors = vector_data["vectors"]

    products = product_data.get("products", [])

    product_info = {
        str(product["product_id"]): product
        for product in products
        if product.get("product_id") is not None
    }

    # Validate indexing data
    if set(vocabulary) != set(idf_values):
        raise ValueError("Vocabulary and IDF mismatch.")

    if set(product_vectors) != set(product_info):
        raise ValueError(
            "Product IDs in vectors.json and products.json do not match."
        )

    for product_id, vector in product_vectors.items():
        if len(vector) != len(vocabulary):
            raise ValueError(
                f"Invalid vector dimension for product {product_id}"
            )

    return vocabulary, idf_values, product_vectors, product_info


def build_query_vector(query, vocabulary, idf_values):
    """Convert a user query into a TF-IDF vector."""

    normalized_query = normalize_text(query)

    tokens = tokenize(normalized_query)

    if not tokens:
        raise ValueError("Query contains no valid tokens.")

    word_counts = Counter(tokens)

    total_words = len(tokens)

    vocabulary_index = {
        word: index
        for index, word in enumerate(vocabulary)
    }

    query_vector = [0.0] * len(vocabulary)

    matched_words = []

    for word, count in word_counts.items():

        if word not in vocabulary_index:
            continue

        index = vocabulary_index[word]

        tf = count / total_words
        idf = idf_values[word]

        query_vector[index] = tf * idf

        matched_words.append(word)

    if not matched_words:
        raise ValueError(
            "None of the query words exist in the vocabulary."
        )

    return query_vector, matched_words


def search_products(
    query,
    vocabulary,
    idf_values,
    product_vectors,
    product_info,
    top_k=5
):
    """Find the most relevant products for a query."""

    query_vector, matched_words = build_query_vector(
        query,
        vocabulary,
        idf_values
    )

    results = []

    for product_id, product_vector in product_vectors.items():

        score = cosine_similarity(
            query_vector,
            product_vector
        )

        # Ignore products with no positive similarity
        if score <= 0:
            continue

        product = product_info[product_id]

        brand = product.get("brand") or {}

        results.append({
            "product_id": product_id,
            "title": product.get("title", ""),
            "brand": brand.get("name", ""),
            "category": product.get("category", ""),
            "url": product.get("url", ""),
            "similarity": score
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k], matched_words


def save_results(query_results):
    """Save all query results into results.txt."""

    with RESULTS_FILE.open("w", encoding="utf-8") as file:

        for query, results, matched_words in query_results:

            file.write("=" * 80 + "\n")
            file.write(f"Query: {query}\n")
            file.write(
                f"Matched words: {', '.join(matched_words)}\n"
            )
            file.write("=" * 80 + "\n\n")

            for rank, item in enumerate(results, start=1):

                file.write(f"Rank: {rank}\n")
                file.write(f"Product ID: {item['product_id']}\n")
                file.write(f"Title: {item['title']}\n")
                file.write(f"Brand: {item['brand']}\n")
                file.write(f"Category: {item['category']}\n")
                file.write(
                    f"Similarity: {item['similarity']:.6f}\n"
                )
                file.write(f"URL: {item['url']}\n")
                file.write("-" * 80 + "\n\n")


def main():

    queries = sys.argv[1:]

    if not queries:
        print("Enter a search query:")
        queries = [input("> ").strip()]

    if any(not query for query in queries):
        raise ValueError("Empty search query detected.")

    print("Loading search data...")

    vocabulary, idf_values, product_vectors, product_info = (
        load_search_data()
    )

    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Products loaded: {len(product_vectors)}")

    query_results = []

    for query in queries:

        print("\n" + "=" * 70)
        print(f"Query: {query}")

        results, matched_words = search_products(
            query,
            vocabulary,
            idf_values,
            product_vectors,
            product_info,
            top_k=5
        )

        print(f"Matched words: {matched_words}")

        if not results:
            print("No relevant products found.")
            query_results.append(
                (query, results, matched_words)
            )
            continue

        for rank, item in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print(f"Product ID: {item['product_id']}")
            print(f"Title: {item['title']}")
            print(f"Brand: {item['brand']}")
            print(f"Category: {item['category']}")
            print(f"Similarity: {item['similarity']:.6f}")

        query_results.append(
            (query, results, matched_words)
        )

    save_results(query_results)

    print("\nSearch completed.")
    print(f"Queries processed: {len(query_results)}")
    print(f"Results file: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
