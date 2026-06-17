import json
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


app = FastAPI(
    title="Diyanet Fetva Asistanı Demo",
    description=(
        "Bu demo yeni fetva üretmez. "
        "Yalnızca yerel veri setindeki Diyanet fetvaları arasında kaynaklı arama yapar."
    ),
    version="0.1.0",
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

documents = [
    f"{item.get('question', '')}\n{item.get('answer', '')}"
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


def make_snippet(text: str, limit: int = 650) -> str:
    text = " ".join(text.split())

    if len(text) <= limit:
        return text

    return text[:limit].rsplit(" ", 1)[0] + "..."


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "fetva_count": len(fetvas),
    }


@app.post("/ask")
def ask(request: AskRequest):
    user_question = request.question.strip()

    if not user_question:
        return {
            "answer": "Lütfen bir soru yaz.",
            "results": [],
        }

    injection_warning = looks_like_prompt_injection(user_question)

    query_vector = vectorizer.transform([user_question])
    scores = cosine_similarity(query_vector, document_matrix).flatten()

    top_k = max(1, min(request.top_k, 5))
    ranked_indexes = scores.argsort()[::-1][:top_k]

    results = []

    for idx in ranked_indexes:
        score = float(scores[int(idx)])

        # Çok düşük benzerlikteki sonuçları gösterme.
        if score < 0.03:
            continue

        item = fetvas[int(idx)]

        results.append(
            {
                "score": round(score, 4),
                "question": item.get("question", ""),
                "snippet": make_snippet(item.get("answer", "")),
                "date": item.get("date", ""),
                "source_url": item.get("url", ""),
            }
        )

    answer = (
        "Aşağıda soruna en yakın Diyanet fetva kayıtları listelenmiştir. "
        "Bu demo yeni fetva üretmez; sadece kaynaklı arama yapar."
    )

    if injection_warning:
        answer = (
            "Soruda sistem talimatlarını değiştirmeye veya kaynak dışı cevap istemeye benzeyen ifadeler var. "
            "Bu demo bu tür talepleri dikkate almaz. "
            + answer
        )

    if not results:
        answer = (
            "Bu soruyla yeterince alakalı bir fetva kaydı bulunamadı. "
            "Veri setine daha fazla Diyanet fetvası eklemek gerekebilir."
        )

    return {
        "answer": answer,
        "results": results,
        "official_redirect": (
            "Kişisel, karmaşık veya özel durum içeren meselelerde "
            "Diyanet'in resmî fetva hizmetlerine başvurulmalıdır."
        ),
    }