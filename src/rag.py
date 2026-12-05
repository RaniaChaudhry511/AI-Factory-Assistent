"""Page-aware SOP retrieval with an optional, context-grounded LLM answer."""

import json
import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import quote

import numpy as np
import requests
from dotenv import load_dotenv
from pypdf import PdfReader

# This app uses the PyTorch backend; keep Transformers from loading TensorFlow.
os.environ["USE_TF"] = "0"


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)


def _configured_pdf_path() -> Path:
    configured = Path(os.getenv("SOP_PDF_PATH", "data/Machine_SOP.pdf")).expanduser()
    if not configured.is_absolute():
        configured = ROOT / configured
    return configured.resolve()


SOP_PDF_PATH = _configured_pdf_path()
EMBEDDING_MODEL_NAME = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3
_GEMINI_MODELS_LISTED = False
SAMPLE_QUESTIONS = [
    "What steps should be taken for overheating?",
    "What should happen when tool wear is above 80 percent?",
    "How should defective products be handled?",
]
RAG_UNAVAILABLE_MESSAGE = "RAG unavailable: sentence-transformers not installed"


def _load_embedding_model() -> Tuple[Optional[Any], Optional[str]]:
    """Load the optional sentence-transformers model without breaking app startup."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(EMBEDDING_MODEL_NAME), None
    except ImportError:
        return None, RAG_UNAVAILABLE_MESSAGE


class SOPRetriever:
    """Load the configured SOP, embed its chunks, and search by cosine similarity."""

    def __init__(self) -> None:
        if not SOP_PDF_PATH.is_file():
            raise FileNotFoundError(f"Configured SOP PDF does not exist: {SOP_PDF_PATH}")

        self.chunks = self._load_chunks(SOP_PDF_PATH)
        if not self.chunks:
            raise ValueError(f"No extractable text found in SOP PDF: {SOP_PDF_PATH}")

        self.embedding_model, self.unavailable_message = _load_embedding_model()
        if self.embedding_model is None:
            self.embeddings = np.empty((0, 0), dtype=np.float32)
            self._faiss = None
            self.search_backend = "unavailable"
            return

        self.embeddings = self.embedding_model.encode(
            [chunk["text"] for chunk in self.chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        self._faiss = None
        self.search_backend = "numpy"
        try:
            import faiss

            index = faiss.IndexFlatIP(self.embeddings.shape[1])
            index.add(self.embeddings)
            self._faiss = index
            self.search_backend = "faiss"
        except ImportError:
            pass
        except Exception as exc:
            warnings.warn(
                f"FAISS could not initialize ({type(exc).__name__}: {exc}); "
                "using NumPy cosine search.",
                RuntimeWarning,
                stacklevel=2,
            )

    @staticmethod
    def _chunk_page(text: str) -> List[str]:
        normalized = re.sub(r"\s+", " ", text).strip()
        chunks = []
        start = 0
        while start < len(normalized):
            end = min(start + CHUNK_SIZE, len(normalized))
            if end < len(normalized):
                boundary = normalized.rfind(" ", start, end)
                if boundary > start + CHUNK_SIZE // 2:
                    end = boundary

            chunk = normalized[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(normalized):
                break
            next_start = max(start + 1, end - CHUNK_OVERLAP)
            next_word = normalized.find(" ", next_start, end)
            start = next_word + 1 if next_word >= 0 else next_start
        return chunks

    @classmethod
    def _load_chunks(cls, pdf_path: Path) -> List[Dict[str, object]]:
        reader = PdfReader(str(pdf_path))
        chunks = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for text in cls._chunk_page(page_text):
                chunks.append(
                    {
                        "text": text,
                        "source": pdf_path.name,
                        "page": page_number,
                    }
                )
        return chunks

    def search(
        self,
        question: str,
    ) -> Union[List[Dict[str, object]], Dict[str, object]]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")
        if self.unavailable_message:
            return {
                "answer": self.unavailable_message,
                "retrieved": [],
                "mode": "unavailable",
            }

        query_embedding = self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        result_count = min(TOP_K, len(self.chunks))

        if self._faiss is not None:
            try:
                scores, indices = self._faiss.search(query_embedding, result_count)
                ranked = zip(indices[0].tolist(), scores[0].tolist())
            except Exception as exc:
                warnings.warn(
                    f"FAISS search failed ({type(exc).__name__}: {exc}); "
                    "using NumPy cosine search.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                ranked = self._numpy_search(query_embedding[0], result_count)
        else:
            ranked = self._numpy_search(query_embedding[0], result_count)

        results = []
        for index, score in ranked:
            result = dict(self.chunks[index])
            result["score"] = float(score)
            results.append(result)
        return results

    def _numpy_search(
        self,
        query_embedding: np.ndarray,
        result_count: int,
    ) -> List[Tuple[int, float]]:
        scores = self.embeddings @ query_embedding
        indices = np.argsort(scores)[::-1][:result_count]
        return [(int(index), float(scores[index])) for index in indices]


_RETRIEVER: Optional[SOPRetriever] = None


def _get_retriever() -> SOPRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = SOPRetriever()
    return _RETRIEVER


def search(
    question: str,
) -> Union[List[Dict[str, object]], Dict[str, object]]:
    """Return top SOP chunks, or a structured unavailable result."""
    return _get_retriever().search(question)


def _configured_provider() -> Optional[Tuple[str, str]]:
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        return "gemini", gemini_key
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        return "groq", groq_key
    return None


def _http_status(error: Exception) -> Optional[int]:
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None)


def _print_gemini_generation_models(api_key: str) -> None:
    global _GEMINI_MODELS_LISTED
    if _GEMINI_MODELS_LISTED:
        return
    _GEMINI_MODELS_LISTED = True

    endpoint = "https://generativelanguage.googleapis.com/v1beta/models"
    model_names = []
    page_token = None
    try:
        while True:
            params = {"key": api_key}
            if page_token:
                params["pageToken"] = page_token
            response = requests.get(endpoint, params=params, timeout=30)
            if not 200 <= response.status_code < 300:
                print(f"ListModels HTTP status: {response.status_code}")
                return

            response_data = response.json()
            for model in response_data.get("models", []):
                methods = model.get("supportedGenerationMethods", [])
                name = model.get("name")
                if "generateContent" in methods and name:
                    model_names.append(name)

            page_token = response_data.get("nextPageToken")
            if not page_token:
                break
    except requests.RequestException as exc:
        status = _http_status(exc)
        if status is not None:
            print(f"ListModels HTTP status: {status}")
        return
    except Exception:
        return

    print("Gemini models supporting generateContent:")
    if model_names:
        for name in model_names:
            print(name)
    else:
        print("No matching models returned.")


def _call_llm(
    question: str,
    provider: Tuple[str, str],
    context: Optional[str],
    fallback_answer: str,
) -> Tuple[str, bool]:
    provider_name = ""
    try:
        provider_name, api_key = provider
        if context is not None:
            system_prompt = "Answer ONLY from the given context."
            user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
        else:
            system_prompt = (
                "Answer using general knowledge only. State that the answer is not "
                "based on the SOP."
            )
            user_prompt = question

        if provider_name == "gemini":
            model_name = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
            endpoint = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{quote(model_name, safe='')}:generateContent"
            )
            response = requests.post(
                endpoint,
                params={"key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                },
                timeout=60,
            )
            response.raise_for_status()
            response_data = response.json()
            answer = response_data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.1,
                },
                timeout=60,
            )
            response.raise_for_status()
            response_data = response.json()
            answer = response_data["choices"][0]["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("LLM returned no answer text.")
        return answer.strip(), True
    except requests.HTTPError as exc:
        status = _http_status(exc)
        if status is not None:
            print(f"LLM HTTP status: {status}")
        if provider_name == "gemini" and status == 404:
            _print_gemini_generation_models(api_key)
        return fallback_answer, False
    except requests.RequestException as exc:
        status = _http_status(exc)
        if status is not None:
            print(f"LLM HTTP status: {status}")
        return fallback_answer, False
    except Exception:
        return fallback_answer, False


def _retrieval_fallback(
    question: str,
    retrieved: List[Dict[str, object]],
) -> str:
    excerpts = "\n\n".join(
        f"[{item['source']}, page {item['page']}]\n{item['text']}"
        for item in retrieved
    )
    return (
        f"Based on the SOP passages retrieved for '{question}', the relevant "
        f"guidance is:\n\n{excerpts}"
    )


def answer_with_rag(question: str) -> Dict[str, object]:
    """Answer from retrieved SOP context, using a local template without an API key."""
    retrieved = search(question)
    if isinstance(retrieved, dict):
        return retrieved

    provider = _configured_provider()
    if provider:
        context = "\n\n".join(
            f"[{item['source']}, page {item['page']}]\n{item['text']}"
            for item in retrieved
        )
        fallback_answer = _retrieval_fallback(question, retrieved)
        answer, llm_succeeded = _call_llm(
            question,
            provider,
            context,
            fallback_answer,
        )
        mode = provider[0] if llm_succeeded else "retrieval_fallback"
    else:
        answer = _retrieval_fallback(question, retrieved)
        mode = "retrieval_fallback"

    return {"answer": answer, "retrieved": retrieved, "mode": mode}


def compare_with_without_rag(question: str) -> Dict[str, object]:
    """Compare an SOP-grounded answer with an answer generated without retrieval."""
    with_rag = answer_with_rag(question)
    provider = _configured_provider()
    if provider:
        no_rag_fallback = (
            "No SOP context was retrieved for this response, so an "
            "SOP-specific answer cannot be grounded."
        )
        answer, llm_succeeded = _call_llm(
            question,
            provider,
            None,
            no_rag_fallback,
        )
        without_rag = {
            "answer": answer,
            "mode": f"{provider[0]}_without_rag" if llm_succeeded else "no_rag_fallback",
        }
    else:
        without_rag = {
            "answer": (
                "No SOP context was retrieved for this response, so an "
                "SOP-specific answer cannot be grounded."
            ),
            "mode": "no_rag_no_api",
        }
    return {
        "question": question,
        "with_rag": with_rag,
        "without_rag": without_rag,
    }


def main() -> None:
    print(f"SOP PDF: {SOP_PDF_PATH}")
    retriever = _get_retriever()
    print(f"Search backend: {retriever.search_backend}")
    for question in SAMPLE_QUESTIONS:
        print(json.dumps(compare_with_without_rag(question), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
