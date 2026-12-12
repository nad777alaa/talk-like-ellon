"""Service settings. Values come from Member 3's upload (eval_quantize.ipynb)."""

# Required by the course contract
HF_REPO_ID = "mennatawfik/qwen2.5-1.5b-elon-gguf"
GGUF_FILENAME = "qwen2.5-1.5b-elon.Q4_K_M.gguf"

# Must be the exact system prompt used during fine-tuning and evaluation.
SYSTEM_PROMPT = (
    "You are an AI conversational assistant trained on public interview "
    "transcripts of Elon Musk. Respond in a direct, conversational style "
    "inspired by the interview responses in your training data. "
    "You are an AI simulation, not Elon Musk himself. Do not claim to be "
    "Elon Musk, claim personal experiences, or invent quotations."
)

# Reported by GET /health
BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"
QUANTIZATION = "Q4_K_M"

# Inference settings (match the evaluation notebook)
N_CTX = 2048
REPEAT_PENALTY = 1.1  # recommended in the Hugging Face model card
TOP_P = 0.9
