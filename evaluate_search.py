import json
from pathlib import Path

from app import normalize_for_search, search_fetvas


TEST_CASES_FILE = Path("search_test_cases.json")

# True olursa test, arayüz gibi davranır.
# Yani sistem düşük güven görürse sonucu kullanıcıya göstermiyor kabul eder.
USE_CONFIDENCE_GATE = True

# Testte kaç sonuç incelensin?
MAX_RANK = 10

# Reranker aday havuzu kaç olsun?
CANDIDATE_POOL_SIZE = 50


def title_matches(actual_title: str, expected_title_contains: str) -> bool:
    actual = normalize_for_search(actual_title)
    expected = normalize_for_search(expected_title_contains)

    return expected in actual


def reciprocal_rank(rank: int) -> float:
    if rank <= 0:
        return 0.0

    return 1.0 / rank


def get_search_results(
    query: str,
    category: str,
    top_k: int = MAX_RANK,
) -> tuple[list[dict], dict]:
    results, metadata = search_fetvas(
        query=query,
        category=category,
        top_k=top_k,
        candidate_pool_size=CANDIDATE_POOL_SIZE,
    )

    if USE_CONFIDENCE_GATE and metadata.get("low_confidence", False):
        return [], metadata

    return results, metadata

def expected_titles(case: dict) -> list[str]:
    if "expected_title_contains_any" in case:
        return case["expected_title_contains_any"]

    return [case["expected_title_contains"]]

def main():
    if not TEST_CASES_FILE.exists():
        print(f"Test dosyası bulunamadı: {TEST_CASES_FILE}")
        return

    test_cases = json.loads(TEST_CASES_FILE.read_text(encoding="utf-8"))

    top_1_success = 0
    top_3_success = 0
    top_5_success = 0
    no_result_count = 0
    low_confidence_count = 0
    reciprocal_ranks = []

    total = len(test_cases)

    print("\nArama kalite testi başlıyor...")
    print(
        "Test modu: "
        + (
            "user-facing confidence gate açık"
            if USE_CONFIDENCE_GATE
            else "raw reranker results"
        )
    )
    print(f"Maksimum incelenen sıra: Top-{MAX_RANK}")
    print(f"Aday havuzu: {CANDIDATE_POOL_SIZE}\n")

    for index, case in enumerate(test_cases, start=1):
        query = case["query"]
        category = case.get("category", "Tümü")
        expected_list = expected_titles(case)
        expected_display = " OR ".join(expected_list)

        results, metadata = get_search_results(
            query=query,
            category=category,
            top_k=MAX_RANK,
        )

        if metadata.get("low_confidence", False):
            low_confidence_count += 1

        expected_rank = 0

        for result_index, result in enumerate(results, start=1):
            item = result["item"]
            title = item.get("question", "")

            if any(title_matches(title, expected) for expected in expected_list):
                expected_rank = result_index
                break

        top_1_ok = expected_rank == 1
        top_3_ok = 1 <= expected_rank <= 3
        top_5_ok = 1 <= expected_rank <= 5

        if not results:
            no_result_count += 1

        if top_1_ok:
            top_1_success += 1

        if top_3_ok:
            top_3_success += 1

        if top_5_ok:
            top_5_success += 1

        reciprocal_ranks.append(reciprocal_rank(expected_rank))

        print("=" * 80)
        print(f"Test {index}: {query}")
        print(f"Kategori: {category}")
        print(f"Beklenen: {expected_display}")
        print(f"Arama modu: {metadata.get('search_mode', '')}")
        print(f"Aday sayısı: {metadata.get('candidate_count', 0)}")
        print(f"Top confidence: {metadata.get('top_confidence', 0):.4f}")
        print(
            "Low confidence?: "
            + ("Evet" if metadata.get("low_confidence", False) else "Hayır")
        )

        if not results:
            print("\nSonuç: Kullanıcıya gösterilecek güvenilir sonuç bulunamadı.")
            print(f"Beklenen sonuç sırası: Bulunamadı")
            print("Top-1 doğru mu? Hayır")
            print("Top-3 içinde var mı? Hayır")
            print("Top-5 içinde var mı? Hayır")
            continue

        print("\nİlk 5 sonuç:")

        for result_index, result in enumerate(results[:5], start=1):
            item = result["item"]
            title = item.get("question", "")
            category_name = item.get("category", "Genel")

            marker = ""

            if any(title_matches(title, expected) for expected in expected_list):
                marker = "  <-- BEKLENEN"

            print(
                f"{result_index}. [{category_name}] "
                f"{title} "
                f"(final: {result.get('score', 0):.4f}, "
                f"confidence: {result.get('confidence_score', 0):.4f}, "
                f"retrieval: {result.get('retrieval_score', 0):.4f})"
                f"{marker}"
            )

        print(
            "\nBeklenen sonuç sırası: "
            + (str(expected_rank) if expected_rank > 0 else "Bulunamadı")
        )
        print(f"Top-1 doğru mu? {'Evet' if top_1_ok else 'Hayır'}")
        print(f"Top-3 içinde var mı? {'Evet' if top_3_ok else 'Hayır'}")
        print(f"Top-5 içinde var mı? {'Evet' if top_5_ok else 'Hayır'}")

    mrr = sum(reciprocal_ranks) / total if total else 0.0

    print("\n" + "=" * 80)
    print("GENEL SONUÇ")
    print(f"Toplam test: {total}")
    print(f"Top-1 başarı: {top_1_success}/{total} ({top_1_success / total:.1%})")
    print(f"Top-3 başarı: {top_3_success}/{total} ({top_3_success / total:.1%})")
    print(f"Top-5 başarı: {top_5_success}/{total} ({top_5_success / total:.1%})")
    print(f"MRR: {mrr:.3f}")
    print(f"Güven eşiğine takılan sorgu: {low_confidence_count}/{total}")
    print(f"Kullanıcıya sonuç gösterilmeyen sorgu: {no_result_count}/{total}")


if __name__ == "__main__":
    main()