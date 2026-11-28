
import json
import math
from pathlib import Path


def cosine_similarity(vector_a, vector_b):
    if len(vector_a) != len(vector_b):
        raise ValueError("Vector dimensions must match")

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def load_vectors(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["vectors"]


def find_similar_products(
    product_id,
    vectors,
    top_k=10
):
    product_id = str(product_id)

    if product_id not in vectors:
        raise ValueError(
            f"Product {product_id} not found"
        )

    target_vector = vectors[product_id]

    similarities = []

    for other_id, other_vector in vectors.items():

        if other_id == product_id:
            continue

        score = cosine_similarity(
            target_vector,
            other_vector
        )

        similarities.append({
            "product_id": other_id,
            "similarity": score
        })

    similarities.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return similarities[:top_k]


if __name__ == "__main__":

    vectors = load_vectors(
        Path("J:/Technolife_Production_Pilot_100/index/vectors.json")
    )

    results = find_similar_products(
        product_id="593645",
        vectors=vectors,
        top_k=10
    )

    for item in results:
        print(
            item["product_id"],
            round(item["similarity"], 4)
        )
