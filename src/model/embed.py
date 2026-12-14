"""
Frozen sentence encoder (multilingual-e5), used by train_mil.py, baselines.py and predict.py.

Default model: intfloat/multilingual-e5-base from the Hugging Face Hub (about
1 GB, downloaded on first use, then cached by transformers). It is not
fine-tuned. As its model card recommends, every sentence gets the "query: "
prefix, and the embedding is the mean of the token states, L2-normalised.
Reference: L. Wang et al., "Multilingual E5 Text Embeddings: A Technical
Report", arXiv:2402.05672, 2024.
"""

import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_ENCODER = "intfloat/multilingual-e5-base"


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SentenceEncoder:
    def __init__(self, model_name: str = DEFAULT_ENCODER, device: str | None = None, max_length: int = 256):
        self.device = pick_device(device)
        self.max_length = max_length
        self.prefix = "query: " if "e5" in model_name else ""
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.device.type == "cuda":
            self.model.half()

    @torch.no_grad()
    def encode(self, sentences: list[str], batch_size: int = 64, show_progress: bool = False) -> torch.Tensor:
        """Mean-pooled, L2-normalised embeddings, (n, dim) float32 on CPU."""
        out = torch.zeros((len(sentences), self.model.config.hidden_size))
        # sort by length so that batches contain similar lengths (much faster)
        order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
        starts = range(0, len(order), batch_size)
        if show_progress:
            from tqdm import tqdm
            starts = tqdm(starts, desc="encoding", unit="batch")
        for start in starts:
            idx = order[start:start + batch_size]
            batch = self.tokenizer(
                [self.prefix + sentences[i] for i in idx],
                padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out[idx] = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu()
        return out


def encode_articles(articles, model_name: str = DEFAULT_ENCODER):
    """Embeddings of all the sentences, one after the other, and where each article starts."""
    encoder = SentenceEncoder(model_name)
    sentences, offsets = [], [0]
    for a in articles:
        sentences.extend(a["sentences"])
        offsets.append(len(sentences))
    print(f"Encoding {len(sentences)} sentences with {model_name} on {encoder.device}")
    emb = encoder.encode(sentences, batch_size=128, show_progress=True)
    return emb.half(), offsets
