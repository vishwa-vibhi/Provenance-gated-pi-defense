# config.py — Central configuration for the project

# ── Ollama settings ──────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_MODEL = "llama3.2"          # victim LLM
OLLAMA_EMBED_MODEL = "nomic-embed-text" # embedding model for semantic drift

# ── Cryptographic Provenance ─────────────────────────────────────────────────
# In production this would be loaded from a secure key store.
# For this project we use a fixed demo key.
HMAC_SECRET_KEY = b"demo-secret-key-change-in-prod-32b"

# ── Statistical Detector Thresholds ──────────────────────────────────────────
# These are starting defaults; tuned during evaluation (Phase 6)
PERPLEXITY_THRESHOLD = 35.32
SEMANTIC_DRIFT_THRESHOLD = 0.5121
INSTRUCTION_DENSITY_THRESHOLD = 0.00

# ── Ensemble weights (must sum to 1.0) ───────────────────────────────────────
ENSEMBLE_WEIGHTS = {
    "perplexity": 0.3,
    "semantic_drift": 0.0,
    "instruction_density": 0.7,
}
ENSEMBLE_RISK_THRESHOLD = 0.157

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR = "evaluation/data"
RESULTS_DIR = "evaluation/results"
