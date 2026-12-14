
"""
Legacy: the first model of the project, kept for reference. It is not used in
the report (see src/legacy/README.md).

Regression of the 12 criteria (values -1/0/1 treated as numbers) from a frozen
CamemBERT (almanach/camembert-base; L. Martin et al., "CamemBERT: a Tasty French
Language Model", ACL 2020). Each article is cut into chunks of 400 tokens; the
mean-pooled chunk embeddings are averaged into one vector per article, and a
small MLP (768 -> 128 -> 12) is trained with an MSE loss and early stopping on
validation.

    python src/legacy/train.py

Input:  data/cleaned/merged.json (first extraction; comes with decadree_pipeline.zip)
Output: test MAE per criterion and of the training-mean baseline (printed),
        runs/camembert_regression.pt (the MLP weights)

The split is random (70/15/15 of the articles, seed 42), with no near-duplicate
grouping and no temporal test set, so its scores cannot be compared with the
main result table (prepare_data.py split).
"""

import json
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel


# ============================================================
# 1. CONFIGURATION
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "cleaned" / "merged.json"
SAVE_PATH = REPO_ROOT / "runs" / "camembert_regression.pt"

MODEL = "almanach/camembert-base"

CHUNK_SIZE = 400
ENCODE_BATCH_SIZE = 8
TRAIN_BATCH_SIZE = 16

EPOCHS = 30
LEARNING_RATE = 1e-3
PATIENCE = 5
SEED = 42

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Device:", device)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# 2. LOAD DATASET
# ============================================================

with open(DATA_PATH, encoding="utf-8") as f:
    articles = json.load(f)

if not isinstance(articles, list) or not articles:
    raise ValueError("Expected a non-empty list of articles")

# Establish a fixed order for the 12 criteria
criterion_names = [
    c["criterion"] for c in articles[0]["criteria"]
]

if len(criterion_names) != 12 or len(set(criterion_names)) != 12:
    raise ValueError("Expected 12 unique criterion names")

X = []
Y = []

for article in articles:
    text = article["text"]
    criteria = article["criteria"]

    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Invalid text in article {article['id']}")

    values = {c["criterion"]: c["value"] for c in criteria}

    if set(values) != set(criterion_names) or len(criteria) != 12:
        raise ValueError(
            f"Invalid criteria in article {article['id']}"
        )

    scores = [values[name] for name in criterion_names]

    if any(
        v is None or not np.isfinite(float(v))
        or not -1 <= float(v) <= 1
        for v in scores
    ):
        raise ValueError(f"Invalid scores in article {article['id']}")

    X.append(text)
    Y.append(scores)

Y = np.array(Y, dtype=np.float32)

print(f"Total articles: {len(X)}")
print(f"Target shape: {Y.shape}")


# ============================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, Y, test_size=0.30, random_state=SEED
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED
)

print(f"Training articles: {len(X_train)}")
print(f"Validation articles: {len(X_val)}")
print(f"Testing articles: {len(X_test)}")


# ============================================================
# 4. LOAD CAMEMBERT
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL)
encoder = AutoModel.from_pretrained(MODEL).to(device)

# Frozen encoder: we only train the regression head
encoder.eval()

for parameter in encoder.parameters():
    parameter.requires_grad = False


# ============================================================
# 5. ENCODE ARTICLES
# ============================================================

@torch.no_grad()
def encode_articles(texts):
    """
    Convert a list of articles into embeddings.

    Each article:
      - is split into chunks of CHUNK_SIZE tokens
      - each chunk is encoded using CamemBERT
      - token embeddings are mean-pooled
      - chunk embeddings are averaged

    Returns:
        Tensor of shape (N, 768)
    """

    all_chunks = []
    article_indices = []

    # Tokenize and split articles
    for article_idx, text in enumerate(texts):
        token_ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )["input_ids"]

        for start in range(0, len(token_ids), CHUNK_SIZE):
            chunk = token_ids[start:start + CHUNK_SIZE]

            # Add CamemBERT special tokens manually
            chunk = [
                tokenizer.bos_token_id,
                *chunk,
                tokenizer.eos_token_id
            ]

            all_chunks.append(chunk)
            article_indices.append(article_idx)

    embedding_dim = encoder.config.hidden_size

    article_embeddings = torch.zeros(
        (len(texts), embedding_dim), dtype=torch.float32
    )

    counts = torch.zeros(len(texts), dtype=torch.float32)

    # Process chunks in batches
    for start in range(0, len(all_chunks), ENCODE_BATCH_SIZE):
        batch_chunks = all_chunks[
            start:start + ENCODE_BATCH_SIZE
        ]

        batch = tokenizer.pad(
            {"input_ids": batch_chunks},
            padding=True,
            return_tensors="pt"
        ).to(device)

        outputs = encoder(**batch)

        # Mean pooling over non-padding tokens
        mask = batch["attention_mask"].unsqueeze(-1)

        chunk_embeddings = (
            (outputs.last_hidden_state * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        chunk_embeddings = chunk_embeddings.cpu()

        indices = torch.tensor(
            article_indices[start:start + len(batch_chunks)],
            dtype=torch.long
        )

        article_embeddings.index_add_(
            0, indices, chunk_embeddings
        )

        counts.index_add_(
            0, indices, torch.ones(len(indices))
        )

    # Average all chunks belonging to each article
    article_embeddings /= counts.clamp(min=1).unsqueeze(1)

    return article_embeddings


print("\nEncoding training articles...")
train_embeddings = encode_articles(X_train)

print("Encoding validation articles...")
val_embeddings = encode_articles(X_val)

print("Encoding test articles...")
test_embeddings = encode_articles(X_test)

print("Training embeddings:", train_embeddings.shape)
print("Validation embeddings:", val_embeddings.shape)
print("Test embeddings:", test_embeddings.shape)

# Encoder is no longer needed for head training
encoder.cpu()
del encoder

if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ============================================================
# 6. DEFINE REGRESSION HEAD
# ============================================================

class RegressionHead(nn.Module):
    def __init__(self, input_dim=768):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 12),
            nn.Tanh()
        )

    def forward(self, x):
        return self.network(x)


head = RegressionHead(
    input_dim=train_embeddings.shape[1]
).to(device)

loss_fn = nn.MSELoss()

optimizer = torch.optim.AdamW(
    head.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 7. CREATE DATALOADERS
# ============================================================

train_dataset = TensorDataset(
    train_embeddings,
    torch.tensor(y_train, dtype=torch.float32)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=TRAIN_BATCH_SIZE,
    shuffle=True
)

val_embeddings = val_embeddings.to(device)
test_embeddings = test_embeddings.to(device)

val_targets = torch.tensor(
    y_val, dtype=torch.float32, device=device
)


# ============================================================
# 8. TRAIN MODEL
# ============================================================

best_val_loss = float("inf")
best_state = None
patience_counter = 0

for epoch in range(EPOCHS):

    head.train()
    total_loss = 0.0

    for embeddings, targets in train_loader:
        embeddings = embeddings.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        predictions = head(embeddings)
        loss = loss_fn(predictions, targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(targets)

    train_loss = total_loss / len(train_dataset)

    # Validation
    head.eval()

    with torch.no_grad():
        val_predictions = head(val_embeddings)
        val_loss = loss_fn(
            val_predictions, val_targets
        ).item()

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train MSE: {train_loss:.4f} | "
        f"Val MSE: {val_loss:.4f}"
    )

    # Keep the best model
    if val_loss < best_val_loss - 1e-6:
        best_val_loss = val_loss
        best_state = copy.deepcopy(head.state_dict())
        patience_counter = 0

    else:
        patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping")
            break


# ============================================================
# 9. EVALUATE ON TEST SET
# ============================================================

head.load_state_dict(best_state)
head.eval()

with torch.no_grad():
    predictions = head(test_embeddings).cpu().numpy()

mae_per_criterion = np.mean(
    np.abs(predictions - y_test),
    axis=0
)

print("\n" + "=" * 55)
print("TEST RESULTS")
print("=" * 55)

for name, mae in zip(criterion_names, mae_per_criterion):
    print(f"{name}: MAE = {mae:.4f}")

print(f"\nOverall MAE: {mae_per_criterion.mean():.4f}")

# Baseline: always predict the training mean
baseline = np.mean(y_train, axis=0)

baseline_mae = mean_absolute_error(
    y_test,
    np.broadcast_to(baseline, y_test.shape)
)

print(f"Baseline MAE: {baseline_mae:.4f}")


# ============================================================
# 10. SAVE MODEL
# ============================================================

Path(SAVE_PATH).parent.mkdir(
    parents=True, exist_ok=True
)

torch.save({
    "model_state_dict": head.state_dict(),
    "model_name": MODEL,
    "criterion_names": criterion_names,
    "chunk_size": CHUNK_SIZE,
    "input_dim": train_embeddings.shape[1],
    "best_val_loss": best_val_loss,
    "overall_test_mae": float(mae_per_criterion.mean())
}, SAVE_PATH)

print(f"\nModel saved to: {SAVE_PATH}")
