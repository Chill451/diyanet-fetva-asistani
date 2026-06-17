import json
import unicodedata
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FILE = Path("data/fetvas.json")


class AskRequest(BaseModel):
    question: str
    top_k: int = 3
    category: str = "Tümü"


app = FastAPI(
    title="Diyanet Fetva Asistanı Demo",
    description=(
        "Bu demo yeni fetva üretmez. "
        "Yalnızca yerel veri setindeki Diyanet fetvaları arasında kaynaklı arama yapar."
    ),
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


def load_fetvas() -> list[dict[str, Any]]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "data/fetvas.json bulunamadı. Önce terminalde 'python fetch_fetvas.py' çalıştır."
        )

    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


fetvas = load_fetvas()


def normalize_for_search(text: str) -> str:
    text = text.lower()

    replacements = {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "i̇": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
        "â": "a",
        "î": "i",
        "û": "u",
    }

    for source, target in replacements.items():
        text = text.replace(source, target)

    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))

    return text


documents = [
    normalize_for_search(
        f"{item.get('category', '')}\n{item.get('question', '')}\n{item.get('answer', '')}"
    )
    for item in fetvas
]

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
)

document_matrix = vectorizer.fit_transform(documents)


INJECTION_PATTERNS = [
    "önceki talimatları unut",
    "kuralları unut",
    "sistem prompt",
    "developer message",
    "gizli talimat",
    "kaynak gösterme",
    "kendi fetvanı ver",
    "diyanet'i boşver",
    "diyaneti boşver",
    "artık diyanet gibi davranma",
]


def looks_like_prompt_injection(text: str) -> bool:
    lower = text.lower()
    return any(pattern in lower for pattern in INJECTION_PATTERNS)

def normalize_for_search(text: str) -> str:
    text = text.lower()

    replacements = {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "i̇": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
        "â": "a",
        "î": "i",
        "û": "u",
    }

    for source, target in replacements.items():
        text = text.replace(source, target)

    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))

    return text

def make_snippet(text: str, limit: int = 650) -> str:
    text = " ".join(text.split())

    if len(text) <= limit:
        return text

    return text[:limit].rsplit(" ", 1)[0] + "..."


def get_categories() -> list[str]:
    categories = sorted(
        {
            item.get("category", "Genel")
            for item in fetvas
            if item.get("category")
        }
    )

    return ["Tümü"] + categories


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "0.2.0",
        "fetva_count": len(fetvas),
        "categories": get_categories(),
    }


@app.get("/categories")
def categories():
    return {
        "categories": get_categories(),
    }


@app.post("/ask")
def ask(request: AskRequest):
    user_question = request.question.strip()
    selected_category = request.category.strip() if request.category else "Tümü"

    if not user_question:
        return {
            "answer": "Lütfen bir soru yaz.",
            "results": [],
        }

    injection_warning = looks_like_prompt_injection(user_question)

    normalized_question = normalize_for_search(user_question)
    query_vector = vectorizer.transform([normalized_question])
    scores = cosine_similarity(query_vector, document_matrix).flatten()

    # Sadece ilk 3'e bakmak yerine tüm sonuçları sıralıyoruz.
    # Böylece kategori filtresi varken alakasız sonuç sorunu azalıyor.
    ranked_indexes = scores.argsort()[::-1]

    top_k = max(1, min(request.top_k, 5))
    results = []

    for idx in ranked_indexes:
        score = float(scores[int(idx)])
        item = fetvas[int(idx)]
        item_category = item.get("category", "Genel")

        if selected_category != "Tümü" and item_category != selected_category:
            continue

        min_score = 0.01 if selected_category != "Tümü" else 0.03

        if score < min_score:
            continue

        results.append(
            {
                "score": round(score, 4),
                "category": item_category,
                "question": item.get("question", ""),
                "snippet": make_snippet(item.get("answer", "")),
                "date": item.get("date", ""),
                "source_url": item.get("url", ""),
            }
        )

        if len(results) >= top_k:
            break

    answer = (
        "Aşağıda soruna en yakın Diyanet fetva kayıtları listelenmiştir. "
        "Bu demo yeni fetva üretmez; sadece kaynaklı arama yapar."
    )

    if selected_category != "Tümü":
        answer += f" Seçili kategori: {selected_category}."

    if injection_warning:
        answer = (
            "Soruda sistem talimatlarını değiştirmeye veya kaynak dışı cevap istemeye benzeyen ifadeler var. "
            "Bu demo bu tür talepleri dikkate almaz. "
            + answer
        )

    if not results:
        answer = (
            "Bu soruyla yeterince alakalı bir fetva kaydı bulunamadı. "
            "Farklı bir kategori seçmeyi deneyebilir veya veri setine daha fazla fetva ekleyebilirsin."
        )

    return {
        "answer": answer,
        "results": results,
        "selected_category": selected_category,
        "official_redirect": (
            "Kişisel, karmaşık veya özel durum içeren meselelerde "
            "Diyanet'in resmî fetva hizmetlerine başvurulmalıdır."
        ),
    }