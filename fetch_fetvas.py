import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup


URL_FILE = Path("fetva_urls.txt")
OUTPUT_FILE = Path("data/fetvas.json")


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\n\s*\n+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def read_fetva_sources() -> list[dict]:
    sources = []

    for line in URL_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        parts = [part.strip() for part in line.split("|")]

        if len(parts) == 3:
            category, title, url = parts
        elif len(parts) == 2:
            category = "Genel"
            title, url = parts
        else:
            category = "Genel"
            title = ""
            url = line

        sources.append(
            {
                "category": category,
                "manual_title": title,
                "url": url,
            }
        )

    return sources


def fetch_page(url: str) -> str:
    headers = {
        "User-Agent": "DiyanetFetvaAsistaniDemo/0.2 educational-project"
    }

    response = requests.get(url, headers=headers, timeout=25)
    response.raise_for_status()
    return response.text


def extract_answer_from_page(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")

    raw_text = soup.get_text("\n", strip=True)
    text = clean_text(raw_text)

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    answer_lines = []

    for i, line in enumerate(lines):
        if line.lower() == "cevap":
            answer_lines = lines[i + 1 :]
            break

    stop_words = [
        "paylaş",
        "whatsapp",
        "facebook",
        "copy link",
        "iletişim",
        "contact",
        "©",
        "sıkça sorulan sorular",
        "benzer fetvalar",
    ]

    cleaned_answer_lines = []

    for line in answer_lines:
        lower = line.lower()

        if any(stop in lower for stop in stop_words):
            break

        if lower in ["a-", "a+", "soru", "cevap", "din işleri yüksek kurulu"]:
            continue

        cleaned_answer_lines.append(line)

    answer = clean_text("\n".join(cleaned_answer_lines))

    date_match = re.search(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b", text)
    date = date_match.group(0) if date_match else ""

    return answer, date


def extract_fetva(source: dict) -> dict:
    url = source["url"]
    manual_title = source["manual_title"]
    category = source["category"]

    html = fetch_page(url)
    answer, date = extract_answer_from_page(html)

    return {
        "category": category,
        "url": url,
        "title": manual_title,
        "question": manual_title,
        "answer": answer,
        "date": date,
    }


def main():
    sources = read_fetva_sources()
    results = []

    for source in sources:
        print(f"Çekiliyor: [{source['category']}] {source['manual_title']}")

        try:
            item = extract_fetva(source)

            if not item["answer"]:
                print("Uyarı: Cevap metni çekilemedi.")
                print("Başlık:", item["question"])

            results.append(item)

            time.sleep(2)

        except Exception as error:
            print("Hata oluştu:", source["url"])
            print(error)

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nTamamlandı. {len(results)} kayıt kaydedildi: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()