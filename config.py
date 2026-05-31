"""
config.py
---------
Single source of truth for project configuration. Every script reads from here.

Values are grouped by lifecycle:
  - Data    : corpus + preprocessing
  - Model   : architecture (locked by the checkpoint once trained)
  - Train   : optimisation + early stopping
  - Generate: defaults for text generation
  - Paths   : where artefacts live
  - Report  : seed phrases used to produce the report examples
"""

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
CORPUS_URL  = "https://www.gutenberg.org/files/1661/1661-0.txt"
CORPUS_PATH = "data/sherlock.txt"

SEQ_LEN   = 30      # context window length (tokens)
MIN_COUNT = 2       # words appearing fewer than this many times -> <unk>
VAL_FRAC  = 0.10    # last fraction of the token stream held out for validation

# ---------------------------------------------------------------------------
# Model (locked by the checkpoint -- changing these requires retraining)
# ---------------------------------------------------------------------------
EMBED_DIM  = 128
HIDDEN_DIM = 256
ATTN_DIM   = 128
DROPOUT    = 0.3

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
EPOCHS       = 25
BATCH_SIZE   = 128
LR           = 1e-3
WEIGHT_DECAY = 1e-6
GRAD_CLIP    = 5.0
PATIENCE     = 4         # early-stop if val perplexity doesn't improve for N epochs
RANDOM_SEED  = 42

# ---------------------------------------------------------------------------
# Generation defaults
# ---------------------------------------------------------------------------
GEN_LENGTH   = 40        # words generated per sample (spec requires >= 30)
GEN_STRATEGY = "top_k"   # 'top_k' | 'greedy'
TOP_K        = 10
TEMPERATURE  = 0.8

# ---------------------------------------------------------------------------
# Artefact paths
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = "output/best_model.pt"
HISTORY_PATH    = "output/history.json"
RESULTS_PATH    = "output/results.txt"
PLOTS_DIR       = "plots"        # one PNG per metric is written here

# ---------------------------------------------------------------------------
# Report-time seed phrases (used by main.py to produce the 5 examples)
# ---------------------------------------------------------------------------
SEED_PHRASES = [
    "To Sherlock Holmes she is always",
    "I had seen little of Holmes lately",
    "My dear Holmes",
    "The game is afoot",
    "You see but you do not observe",
    "It is a capital mistake to theorise",
    "The man with the twisted lip",
    "I am lost without my Boswell",
    "The curious incident of the dog in the night-time",
    "Elementary my dear Watson"
]
