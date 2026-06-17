import json
from pathlib import Path

from app import fetvas, hybrid_scores, normalize_for_search


TEST_CASES_FILE = Path("search_test_cases.json")


def title_matches(actual_title: str, expected_title_contains: str) -> bool:
    actual = normalize_for_search(actual_title)
    expected = normalize_for_search(expected_title_contains)

    return expected in actual


def search(query: str, category: str, top_k: int = 3) -> list[dict]:
    scores = hybrid_scores(query)
    ranked_indexes = scores.argsort()[::-1]

    results = []

    for idx in ranked_indexes:
        item = fetvas[int(idx)]
        item_category = item.get("category", "Genel")
        score = float(scores[int(idx)])

        if category != "Tümü" and item_category != category:
            continue

        min_score = 0.12 if category != "Tümü" else 0.15

        if score < min_score:
            continue

        results.append(
            {
                "score": round(score, 4),
                "category": item_category,
                "question": item.get("question", ""),
                "url": item.get("url", ""),
            }
        )

        if len(results) >= top_k:
            break

    return results


def main():
    test_cases = json.loads(TEST_CASES_FILE.read_text(encoding="utf-8"))

    top_1_success = 0
    top_3_success = 0
    total = len(test_cases)

    print("\nArama kalite testi başlıyor...\n")

    for index, case in enumerate(test_cases, start=1):
        query = case["query"]
        category = case.get("category", "Tümü")
        expected = case["expected_title_contains"]

        results = search(query=query, category=category, top_k=3)

        top_1_ok = False
        top_3_ok = False

        if results:
            top_1_ok = title_matches(results[0]["question"], expected)
            top_3_ok = any(
                title_matches(result["question"], expected)
                for result in results
            )

        if top_1_ok:
            top_1_success += 1

        if top_3_ok:
            top_3_success += 1

        print("=" * 80)
        print(f"Test {index}: {query}")
        print(f"Kategori: {category}")
        print(f"Beklenen: {expected}")

        if not results:
            print("Sonuç: Hiç sonuç bulunamadı.")
            continue

        print("\nİlk 3 sonuç:")

        for result_index, result in enumerate(results, start=1):
            marker = ""

            if title_matches(result["question"], expected):
                marker = "  <-- BEKLENEN"

            print(
                f"{result_index}. [{result['category']}] "
                f"{result['question']} "
                f"(skor: {result['score']}){marker}"
            )

        print(f"\nTop-1 doğru mu? {'Evet' if top_1_ok else 'Hayır'}")
        print(f"Top-3 içinde var mı? {'Evet' if top_3_ok else 'Hayır'}")

    print("\n" + "=" * 80)
    print("GENEL SONUÇ")
    print(f"Top-1 başarı: {top_1_success}/{total} ({top_1_success / total:.1%})")
    print(f"Top-3 başarı: {top_3_success}/{total} ({top_3_success / total:.1%})")


if __name__ == "__main__":
    main()