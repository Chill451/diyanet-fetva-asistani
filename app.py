import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FILE = Path("data/fetvas.json")

# Türkçe için multilingual model kullanıyoruz.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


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
    version="0.3.0",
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


def build_document(item: dict[str, Any]) -> str:
    return (
        f"Kategori: {item.get('category', '')}\n"
        f"Soru: {item.get('question', '')}\n"
        f"Cevap: {item.get('answer', '')}"
    )

def build_title(item: dict[str, Any]) -> str:
    return (
        f"Kategori: {item.get('category', '')}\n"
        f"Soru: {item.get('question', '')}"
    )

fetvas = load_fetvas()

documents = [build_document(item) for item in fetvas]
titles = [build_title(item) for item in fetvas]

normalized_documents = [normalize_for_search(doc) for doc in documents]
normalized_titles = [normalize_for_search(title) for title in titles]

# Klasik kelime tabanlı arama.
document_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
)
document_tfidf_matrix = document_vectorizer.fit_transform(normalized_documents)

title_vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
)
title_tfidf_matrix = title_vectorizer.fit_transform(normalized_titles)

# Semantik embedding tabanlı arama.
print("Embedding modeli yükleniyor...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

print("Fetva cevap embeddingleri hesaplanıyor...")
document_embedding_matrix = embedding_model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

print("Fetva başlık embeddingleri hesaplanıyor...")
title_embedding_matrix = embedding_model.encode(
    titles,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

print("Arama sistemi hazır.")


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

def get_categories() -> list[str]:
    categories = sorted(
        {
            item.get("category", "Genel")
            for item in fetvas
            if item.get("category")
        }
    )

    return ["Tümü"] + categories


def expand_query(query: str) -> str:
    normalized = normalize_for_search(query)
    additions = []

    if "kas" in normalized:
        additions.append("kaş uygulaması kaş kontürü microblading")

    if "gunah" in normalized or "haram" in normalized:
        additions.append("caiz midir dinî hükmü nedir uygun mudur")

    if "nikah" in normalized:
        additions.append("dinî nikâh evlilik nişanlılık")

    if "faiz" in normalized or "banka" in normalized:
        additions.append("vadeli mevduat kredi faiz dinî hüküm")

    if "gusul" in normalized or "yikanmak" in normalized:
        additions.append("gusül boy abdesti gerekir mi")

    # v0.6 benchmark iyileştirmeleri

    if "leke" in normalized:
        additions.append("âdet geciktirici hap leke âdet hayız oruç tutabilir mi")

    if "namaz" in normalized and (
    "hata" in normalized
    or "yanlis" in normalized
    or "unut" in normalized
    or "yanil" in normalized
):
        additions.append(
            "sehiv secdesi namazda hata yanılma unutma "
            "namaz hangi hallerde bozulabilir"
        )

    if "namaz" in normalized and (
        "bozul" in normalized
        or "bozuld" in normalized
        or "bozar" in normalized
        ):
        additions.append(
            "namaz hangi hallerde bozulabilir "
            "sehiv secdesi namazı bozan haller"
        )

    if "yanlis" in normalized and "namaz" in normalized:
        additions.append("sehiv secdesi namazda yanlış yapmak")

    if "bilerek" in normalized and "oruc" in normalized:
        additions.append("orucu kasten bozmanın hükmü kefaret kaza")

    if "kasten" in normalized and "oruc" in normalized:
        additions.append("orucu kasten bozmanın hükmü")

    if "igne" in normalized and "oruc" in normalized:
        additions.append("orucu bozan ve bozmayan muayene tedavi yöntemleri iğne enjeksiyon serum")

    if "dernek" in normalized and "zekat" in normalized:
        additions.append("sivil toplum kuruluşlarına zekât verilebilir mi")

    if "stk" in normalized and "zekat" in normalized:
        additions.append("sivil toplum kuruluşlarına zekât verilebilir mi")

    return query + " " + " ".join(additions)


def semantic_scores(query: str) -> tuple[np.ndarray, np.ndarray]:
    expanded_query = expand_query(query)

    query_embedding = embedding_model.encode(
        [expanded_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    document_scores = document_embedding_matrix @ query_embedding
    title_scores = title_embedding_matrix @ query_embedding

    return document_scores, title_scores


def tfidf_scores(query: str) -> tuple[np.ndarray, np.ndarray]:
    expanded_query = expand_query(query)
    normalized_question = normalize_for_search(expanded_query)

    document_query_vector = document_vectorizer.transform([normalized_question])
    title_query_vector = title_vectorizer.transform([normalized_question])

    document_scores = cosine_similarity(
        document_query_vector,
        document_tfidf_matrix,
    ).flatten()

    title_scores = cosine_similarity(
        title_query_vector,
        title_tfidf_matrix,
    ).flatten()

    return document_scores, title_scores


def exact_title_bonus(query: str) -> np.ndarray:
    normalized_query = normalize_for_search(query)
    query_words = {
        word
        for word in normalized_query.split()
        if len(word) >= 3
    }

    bonuses = []

    for title in normalized_titles:
        title_words = set(title.split())
        matched_words = query_words.intersection(title_words)

        bonus = min(0.12, 0.04 * len(matched_words))
        bonuses.append(bonus)

    return np.array(bonuses)

def intent_bonus(query: str) -> np.ndarray:
    normalized_query = normalize_for_search(query)
    bonuses = np.zeros(len(fetvas))

    for index, item in enumerate(fetvas):
        title = normalize_for_search(item.get("question", ""))

        # Namazda hata/yanılma/unutma niyeti
        if "namaz" in normalized_query and (
            "hata" in normalized_query
            or "yanlis" in normalized_query
            or "unut" in normalized_query
            or "yanil" in normalized_query
        ):
            if "sehiv secdesi" in title:
                bonuses[index] += 0.28

            if "namaz hangi hallerde bozulabilir" in title:
                bonuses[index] += 0.22

        # Namaz bozuldu mu / namazı bozan haller niyeti
        if "namaz" in normalized_query and (
            "bozul" in normalized_query
            or "bozuld" in normalized_query
            or "bozar" in normalized_query
        ):
            if "namaz hangi hallerde bozulabilir" in title:
                bonuses[index] += 0.32

            if "sehiv secdesi" in title:
                bonuses[index] += 0.18

        # Kullanıcı kaza namazı sormuyorsa kaza başlıklarını hafif geriye it
        if "namaz" in normalized_query and not any(
            word in normalized_query
            for word in ["kaza", "borc", "borcu", "ezan"]
        ):
            if "kaza namazi" in title:
                bonuses[index] -= 0.22

        # Kullanıcı abdest/özür sormuyorsa özür sahibi abdesti sonucunu hafif geriye it
        if "namaz" in normalized_query and not any(
            word in normalized_query
            for word in ["abdest", "ozur", "ozür", "vakit"]
        ):
            if "ozur sahibi" in title:
                bonuses[index] -= 0.18

    return bonuses


def hybrid_scores(query: str) -> np.ndarray:
    document_sem_scores, title_sem_scores = semantic_scores(query)
    document_lex_scores, title_lex_scores = tfidf_scores(query)
    title_bonus = exact_title_bonus(query)
    rule_bonus = intent_bonus(query)

    return (
        (0.25 * document_sem_scores)
        + (0.45 * title_sem_scores)
        + (0.10 * document_lex_scores)
        + (0.20 * title_lex_scores)
        + title_bonus
        + rule_bonus
    )


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "0.3.0",
        "fetva_count": len(fetvas),
        "categories": get_categories(),
        "search_mode": "title-weighted hybrid semantic search",
        "embedding_model": EMBEDDING_MODEL_NAME,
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

    scores = hybrid_scores(user_question)
    ranked_indexes = scores.argsort()[::-1]

    top_k = max(1, min(request.top_k, 5))
    results = []

    for idx in ranked_indexes:
        score = float(scores[int(idx)])
        item = fetvas[int(idx)]
        item_category = item.get("category", "Genel")

        if selected_category != "Tümü" and item_category != selected_category:
            continue

        # Embedding skorları TF-IDF'den farklı olduğu için eşik daha düşük değil, daha makul tutulur.
        min_score = 0.12 if selected_category != "Tümü" else 0.15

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
        "search_mode": "hybrid semantic search",
        "official_redirect": (
            "Kişisel, karmaşık veya özel durum içeren meselelerde "
            "Diyanet'in resmî fetva hizmetlerine başvurulmalıdır."
        ),
    }