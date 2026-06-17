import csv
from pathlib import Path

from app import fetvas, hybrid_scores, normalize_for_search


BENCHMARK_FILE = Path("diyanet_comparison_benchmark.csv")
OUTPUT_DIR = Path("results")
OUTPUT_FILE = OUTPUT_DIR / "diyanet_comparison_results.csv"


def title_matches(actual_title: str, expected_title_contains: str) -> bool:
    actual = normalize_for_search(actual_title)
    expected = normalize_for_search(expected_title_contains)

    return expected in actual


def parse_rank(value: str) -> int | None:
    value = (value or "").strip()

    if value == "":
        return None

    try:
        return int(value)
    except ValueError:
        return None


def reciprocal_rank(rank: int | None) -> float:
    if rank is None or rank <= 0:
        return 0.0

    return 1.0 / rank


def get_our_rank(
    query: str,
    category: str,
    expected_title_contains: str,
    max_rank: int = 10,
) -> int:
    scores = hybrid_scores(query)
    ranked_indexes = scores.argsort()[::-1]

    rank = 0

    for idx in ranked_indexes:
        item = fetvas[int(idx)]
        item_category = item.get("category", "Genel")
        score = float(scores[int(idx)])

        if category != "Tümü" and item_category != category:
            continue

        min_score = 0.12 if category != "Tümü" else 0.15

        if score < min_score:
            continue

        rank += 1

        if title_matches(item.get("question", ""), expected_title_contains):
            return rank

        if rank >= max_rank:
            break

    return 0


def top_k_success(rank: int | None, k: int) -> bool:
    return rank is not None and 1 <= rank <= k


def summarize_ranks(label: str, ranks: list[int | None]) -> dict:
    valid_ranks = [rank for rank in ranks if rank is not None]
    total = len(valid_ranks)

    if total == 0:
        return {
            "label": label,
            "total": 0,
            "top1": 0,
            "top3": 0,
            "top5": 0,
            "mrr": 0.0,
        }

    top1 = sum(top_k_success(rank, 1) for rank in valid_ranks)
    top3 = sum(top_k_success(rank, 3) for rank in valid_ranks)
    top5 = sum(top_k_success(rank, 5) for rank in valid_ranks)
    mrr = sum(reciprocal_rank(rank) for rank in valid_ranks) / total

    return {
        "label": label,
        "total": total,
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "mrr": mrr,
    }


def print_summary(summary: dict):
    total = summary["total"]

    print(f"\n{summary['label']}")

    if total == 0:
        print("Henüz ölçülecek kayıt yok.")
        return

    print(f"Top-1: {summary['top1']}/{total} ({summary['top1'] / total:.1%})")
    print(f"Top-3: {summary['top3']}/{total} ({summary['top3'] / total:.1%})")
    print(f"Top-5: {summary['top5']}/{total} ({summary['top5'] / total:.1%})")
    print(f"MRR: {summary['mrr']:.3f}")


def main():
    rows = []

    with BENCHMARK_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        sample = file.read(4096)
        file.seek(0)

        first_line = sample.splitlines()[0] if sample.splitlines() else ""

        if "\t" in first_line:
            delimiter = "\t"
        else:
            delimiter = ","

        reader = csv.DictReader(file, delimiter=delimiter)

        for row in reader:
            query = row["query"]
            category = row["category"]
            expected = row["expected_title_contains"]

            diyanet_exact_rank = parse_rank(row.get("diyanet_exact_rank", ""))
            diyanet_relevant_rank = parse_rank(row.get("diyanet_relevant_rank", ""))

            our_rank = get_our_rank(
                query=query,
                category=category,
                expected_title_contains=expected,
                max_rank=10,
            )

            rows.append(
                {
                    "query": query,
                    "category": category,
                    "expected_title_contains": expected,
                    "query_type": row.get("query_type", ""),
                    "our_rank": our_rank,
                    "diyanet_exact_rank": ""
                    if diyanet_exact_rank is None
                    else diyanet_exact_rank,
                    "diyanet_relevant_rank": ""
                    if diyanet_relevant_rank is None
                    else diyanet_relevant_rank,
                    "our_rr": round(reciprocal_rank(our_rank), 4),
                    "diyanet_exact_rr": ""
                    if diyanet_exact_rank is None
                    else round(reciprocal_rank(diyanet_exact_rank), 4),
                    "diyanet_relevant_rr": ""
                    if diyanet_relevant_rank is None
                    else round(reciprocal_rank(diyanet_relevant_rank), 4),
                    "notes": row.get("notes", ""),
                }
            )

    OUTPUT_DIR.mkdir(exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        fieldnames = [
            "query",
            "category",
            "expected_title_contains",
            "query_type",
            "our_rank",
            "diyanet_exact_rank",
            "diyanet_relevant_rank",
            "our_rr",
            "diyanet_exact_rr",
            "diyanet_relevant_rr",
            "notes",
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    our_ranks = [int(row["our_rank"]) for row in rows]

    diyanet_exact_ranks = [
        parse_rank(str(row["diyanet_exact_rank"]))
        for row in rows
        if str(row["diyanet_exact_rank"]).strip() != ""
    ]

    diyanet_relevant_ranks = [
        parse_rank(str(row["diyanet_relevant_rank"]))
        for row in rows
        if str(row["diyanet_relevant_rank"]).strip() != ""
    ]

    print("\nKarşılaştırma benchmark sonucu")
    print("=" * 80)
    print(f"Toplam test sorgusu: {len(rows)}")
    print(f"Diyanet exact rank bilgisi girilmiş sorgu: {len(diyanet_exact_ranks)}")
    print(f"Diyanet relevant rank bilgisi girilmiş sorgu: {len(diyanet_relevant_ranks)}")

    print_summary(summarize_ranks("Bizim sistem", our_ranks))
    print_summary(summarize_ranks("Diyanet araması - exact match", diyanet_exact_ranks))
    print_summary(summarize_ranks("Diyanet araması - relevant match", diyanet_relevant_ranks))

    print("\nDetaylı sonuç dosyası oluşturuldu:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()