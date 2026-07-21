import threading

from src.hr_ijp_filter.services import ConfigurationError

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMS = 384

_model = None  # loaded once per process, same singleton pattern as markitdown/Tesseract
_lock = threading.Lock()  # ingestion is now concurrent; serialize load + encode (encode is ~ms, LLM dominates)


def _get_model():
    global _model
    if _model is None:
        try:
            import torch

            torch.manual_seed(42)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(MODEL_NAME)
        except Exception as e:
            raise ConfigurationError(f"embedding model failed to load: {e.__class__.__name__}") from e
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    """Swap point: to change models, edit MODEL_NAME/DIMS and this body only."""
    with _lock:
        model = _get_model()
        # Encode individually to ensure deterministic behavior regardless of batch size
        vectors = [model.encode(text, normalize_embeddings=True) for text in texts]
    return [v.tolist() for v in vectors]
