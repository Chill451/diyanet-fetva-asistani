import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FILE = Path("data/fetvas.json")
APP_VERSION = "1.0.0"
SEARCH_MODE = "hybrid retrieval + cross-encoder reranker"

# Türkçe için multilingual model kullanıyoruz.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
print("Reranker modeli yükleniyor...")
reranker_model = CrossEncoder(RERANKER_MODEL_NAME)

CANDIDATE_POOL_SIZE = 30
RERANK_TEXT_CHAR_LIMIT = 1600
LOW_FINAL_SCORE_THRESHOLD = 0.40
LOW_RETRIEVAL_SCORE_THRESHOLD = 0.80
LOW_CONFIDENCE_THRESHOLD = 0.15


class AskRequest(BaseModel):
    question: str
    top_k: int = 3
    category: str = "Tümü"


app = FastAPI(
    title="Diyanet Kaynaklı Fetva Arama Demo",
    description=(
        "Bu demo yeni fetva üretmez. "
        "Yalnızca yerel veri setindeki Diyanet fetvaları arasında kaynaklı arama yapar."
    ),
    version=APP_VERSION,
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
    
def sigmoid(value: float) -> float:
    value = float(np.clip(value, -50, 50))
    return 1.0 / (1.0 + np.exp(-value))


def normalize_minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return values

    min_value = values.min()
    max_value = values.max()

    if max_value - min_value < 1e-9:
        return np.zeros_like(values)

    return (values - min_value) / (max_value - min_value)


def build_rerank_text(item: dict) -> str:
    category = item.get("category", "Genel")
    title = item.get("question", "")
    answer = item.get("answer", "")

    text = (
        f"Kategori: {category}\n"
        f"Başlık: {title}\n"
        f"Cevap: {answer}"
    )

    return text[:RERANK_TEXT_CHAR_LIMIT]


def get_candidate_indexes(
    query: str,
    category: str = "Tümü",
    pool_size: int = CANDIDATE_POOL_SIZE,
) -> list[tuple[int, float]]:
    scores = hybrid_scores(query)
    ranked_indexes = scores.argsort()[::-1]

    candidates = []

    for idx in ranked_indexes:
        idx = int(idx)
        item = fetvas[idx]
        item_category = item.get("category", "Genel")

        if category != "Tümü" and item_category != category:
            continue

        candidates.append((idx, float(scores[idx])))

        if len(candidates) >= pool_size:
            break

    return candidates


def rerank_candidates(
    query: str,
    candidates: list[tuple[int, float]],
) -> list[dict]:
    if not candidates:
        return []

    title_pairs = []
    full_pairs = []

    for idx, _retrieval_score in candidates:
        item = fetvas[idx]
        category = item.get("category", "Genel")
        title = item.get("question", "")

        title_text = f"Kategori: {category}\nBaşlık: {title}"

        title_pairs.append((query, title_text))
        full_pairs.append((query, build_rerank_text(item)))

    raw_title_scores = np.asarray(reranker_model.predict(title_pairs), dtype=float)
    raw_full_scores = np.asarray(reranker_model.predict(full_pairs), dtype=float)

    title_confidence_scores = np.asarray(
        [sigmoid(score) for score in raw_title_scores],
        dtype=float,
    )

    full_confidence_scores = np.asarray(
        [sigmoid(score) for score in raw_full_scores],
        dtype=float,
    )

    retrieval_scores = np.asarray(
        [retrieval_score for _idx, retrieval_score in candidates],
        dtype=float,
    )

    normalized_retrieval_scores = normalize_minmax(retrieval_scores)

    final_scores = (
        0.45 * title_confidence_scores
        + 0.35 * full_confidence_scores
        + 0.20 * normalized_retrieval_scores
    )

    reranked = []

    for i, (idx, retrieval_score) in enumerate(candidates):
        reranked.append(
            {
                "index": idx,
                "item": fetvas[idx],
                "score": float(final_scores[i]),
                "retrieval_score": float(retrieval_score),
                "rerank_title_raw_score": float(raw_title_scores[i]),
                "rerank_full_raw_score": float(raw_full_scores[i]),
                "title_confidence_score": float(title_confidence_scores[i]),
                "confidence_score": float(full_confidence_scores[i]),
            }
        )

    reranked.sort(key=lambda item: item["score"], reverse=True)

    return reranked

def apply_top_category_filter(
    reranked_results: list[dict],
    selected_category: str,
) -> list[dict]:
    if selected_category != "Tümü":
        return reranked_results

    if not reranked_results:
        return reranked_results

    top_result = reranked_results[0]
    top_category = top_result["item"].get("category", "Genel")
    top_score = top_result["score"]

    # İlk sonuç yeterince güçlüyse, ana kategori olarak onu kabul et.
    if top_score < 0.30:
        return reranked_results

    filtered_results = []

    for result in reranked_results:
        result_category = result["item"].get("category", "Genel")
        result_score = result["score"]

        same_category = result_category == top_category
        very_close_score = result_score >= top_score * 0.85

        if same_category or very_close_score:
            filtered_results.append(result)

    # Çok az sonuç kalırsa eski listeye dön.
    if len(filtered_results) < 3:
        return reranked_results

    return filtered_results

def search_fetvas(
    query: str,
    category: str = "Tümü",
    top_k: int = 3,
    candidate_pool_size: int = CANDIDATE_POOL_SIZE,
) -> tuple[list[dict], dict]:
    candidates = get_candidate_indexes(
        query=query,
        category=category,
        pool_size=candidate_pool_size,
    )

    reranked_results = rerank_candidates(query, candidates)
    reranked_results = apply_top_category_filter(reranked_results, category)

    top_confidence = 0.0
    top_final_score = 0.0
    top_retrieval_score = 0.0

    if reranked_results:
        top_result = reranked_results[0]
        top_confidence = top_result["confidence_score"]
        top_final_score = top_result["score"]
        top_retrieval_score = top_result["retrieval_score"]
        
    low_confidence = (
        top_final_score < LOW_FINAL_SCORE_THRESHOLD
        and top_retrieval_score < LOW_RETRIEVAL_SCORE_THRESHOLD
    )

    metadata = {
        "candidate_count": len(candidates),
        "top_confidence": top_confidence,
        "top_final_score": top_final_score,
        "top_retrieval_score": top_retrieval_score,
        "low_confidence": low_confidence,
        "search_mode": SEARCH_MODE,
    }

    return reranked_results[:top_k], metadata


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": APP_VERSION,
        "fetva_count": len(fetvas),
        "categories": get_categories(),
        "search_mode": SEARCH_MODE,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker_model": RERANKER_MODEL_NAME,
    }


@app.get("/categories")
def categories():
    return {
        "categories": get_categories(),
    }


@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    category = request.category.strip() if request.category else "Tümü"
    top_k = request.top_k

    if not question:
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    if looks_like_prompt_injection(question):
        message = (
            "Bu istek sistem talimatlarını değiştirmeye veya kaynak dışı cevap "
            "ürettirmeye çalışıyor olabilir. Bu demo yeni fetva üretmez; "
            "yalnızca Diyanet kaynaklı kayıtlar arasında arama yapar."
        )

        return {
            "question": question,
            "category": category,
            "selected_category": category,
            "search_mode": "security filter",
            "message": message,
            "answer": message,
            "safety_note": "",
            "warning": "",
            "official_redirect": "",
            "results": [],
            "debug": {},
        }

    ranked_results, metadata = search_fetvas(
        query=question,
        category=category,
        top_k=top_k,
    )

    safety_note = (
        "Kişisel, karmaşık veya özel durum içeren meselelerde "
        "Diyanet'in resmî fetva hizmetlerine başvurulmalıdır."
    )

    if not ranked_results or metadata.get("low_confidence", False):
        message = (
            "Bu soruya veri setinde yeterince güvenilir bir Diyanet fetva kaydı bulunamadı. "
            "Bu demo yeni fetva üretmez; yalnızca eklenmiş kaynaklar arasında arama yapar."
        )

        return {
            "question": question,
            "category": category,
            "selected_category": category,
            "search_mode": metadata.get(
                "search_mode",
                SEARCH_MODE,
            ),
            "message": message,
            "answer": message,
            "safety_note": safety_note,
            "warning": safety_note,
            "official_redirect": safety_note,
            "results": [],
            "debug": metadata,
        }

    results = []

    for rank, result in enumerate(ranked_results, start=1):
        item = result["item"]
        title = item.get("question", "")

        results.append(
            {
                "rank": rank,
                "category": item.get("category", "Genel"),

                # Yeni alanlar
                "title": title,
                "url": item.get("url", ""),

                # Eski frontend uyumluluğu
                "question": title,
                "source_url": item.get("url", ""),

                "snippet": make_snippet(item.get("answer", "")),
                "date": item.get("date", ""),
                "score": round(result.get("score", 0.0), 4),
                "confidence_score": round(result.get("confidence_score", 0.0), 4),
                "retrieval_score": round(result.get("retrieval_score", 0.0), 4),
            }
        )

    message = (
        "Aşağıda soruna en yakın Diyanet fetva kayıtları listelenmiştir. "
        "Bu demo yeni fetva üretmez; sadece kaynaklı arama yapar."
    )

    return {
        "question": question,
        "category": category,
        "selected_category": category,
        "search_mode": metadata.get(
            "search_mode",
            SEARCH_MODE,
        ),
        "message": message,
        "answer": message,
        "safety_note": safety_note,
        "warning": safety_note,
        "official_redirect": safety_note,
        "results": results,
        "debug": metadata,
    }
