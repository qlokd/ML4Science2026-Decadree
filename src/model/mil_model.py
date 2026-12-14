"""
Multi-criterion additive attention-MIL over sentences.

An article is a bag of sentences. For every criterion c and sentence s:

    h_s          = sentence representation: frozen encoder embedding + lexicon
                   counts + position, through a small projection
    a_{s,c}      = gated attention weight (softmax over the sentences)
    f_c(h_s)     = sentence-level logits over the 3 classes (-1, 0, 1)
    logit_c      = sum_s a_{s,c} * f_c(h_s) + b_c          ("additive MIL")

Because the article logit is an exact sum of per-sentence terms, contrib_{s,c,k} = a_{s,c} * f_c(h_s)_k tells how much sentence s pushes the article towards class k for criterion c.
h_s depends on sentence s only, so what a sentence pushes towards comes from its own text and position; the attention weights compare the sentences (softmax).

References:
  - gated attention pooling: M. Ilse, J. M. Tomczak, M. Welling, "Attention-based
    Deep Multiple Instance Learning", ICML 2018 (arXiv:1802.04712);
  - additive MIL (attention-weighted sum of instance logits, exact per-instance
    contributions): S. A. Javed et al., "Additive MIL: Intrinsically Interpretable
    Multiple Instance Learning for Pathology", NeurIPS 2022 (arXiv:2206.01794).
Here the bag is an article and the instances its sentences. The gate is shared by the 12 criteria; the
attention weights and the sentence-level logits are computed for each criterion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveMIL(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        n_lex: int,
        n_criteria: int = 12,
        n_classes: int = 3,
        hidden: int = 256,
        att_dim: int = 128,
        dropout: float = 0.2,
        max_pos: int = 32,
    ):
        super().__init__()
        self.config = dict(
            emb_dim=emb_dim, n_lex=n_lex, n_criteria=n_criteria, n_classes=n_classes,
            hidden=hidden, att_dim=att_dim, dropout=dropout, max_pos=max_pos,
        )
        self.n_criteria = n_criteria
        self.n_classes = n_classes
        self.max_pos = max_pos

        # +1 for the relative position scalar
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(emb_dim + n_lex + 1, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        # absolute sentence index, capped: the title / lead matter (hiérarchisation)
        self.pos = nn.Embedding(max_pos, hidden)

        self.att_v = nn.Linear(hidden, att_dim)
        self.att_u = nn.Linear(hidden, att_dim)
        self.att_w = nn.Linear(att_dim, n_criteria)

        self.instance = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, n_criteria * n_classes),
        )
        self.bias = nn.Parameter(torch.zeros(n_criteria, n_classes))

    def forward(self, emb, lex, mask):
        """
        emb  : (B, S, D) sentence embeddings
        lex  : (B, S, L) lexicon counts
        mask : (B, S) bool, True for real sentences
        returns logits (B, C, K), attention (B, S, C), contrib (B, S, C, K)
        """
        B, S, _ = emb.shape
        lengths = mask.sum(1, keepdim=True).clamp(min=1).float()
        idx = torch.arange(S, device=emb.device).unsqueeze(0).expand(B, S)
        rel_pos = (idx.float() / (lengths - 1).clamp(min=1)).unsqueeze(-1)

        x = torch.cat([emb, torch.log1p(lex), rel_pos], dim=-1)
        h = self.proj(x) + self.pos(idx.clamp(max=self.max_pos - 1))

        gate = torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))
        att_logits = self.att_w(gate)                                   # B,S,C
        att_logits = att_logits.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        att = torch.softmax(att_logits, dim=1)
        att = torch.nan_to_num(att, nan=0.0)                            # empty bags

        inst = self.instance(h).view(B, S, self.n_criteria, self.n_classes)
        contrib = att.unsqueeze(-1) * inst                              # B,S,C,K
        logits = contrib.sum(1) + self.bias
        return logits, att, contrib


def multitask_loss(logits, targets, class_weights, sample_weights, ignore_index=-100):
    """
    logits (B,C,K), targets (B,C) class indices, class_weights (C,K), sample_weights (B,)
    Weighted cross-entropy per criterion, averaged over the valid labels.
    """
    total = logits.new_zeros(())
    n_valid = 0
    for c in range(logits.shape[1]):
        loss = F.cross_entropy(
            logits[:, c], targets[:, c], weight=class_weights[c],
            ignore_index=ignore_index, reduction="none",
        )
        valid = targets[:, c] != ignore_index
        if valid.any():
            total = total + (loss * sample_weights)[valid].sum()
            n_valid += int(valid.sum())
    return total / max(n_valid, 1)


@torch.no_grad()
def sentence_evidence(contrib, att, pred):
    """
    For one article: contrib (S,C,K), att (S,C), pred (C,) predicted class index.

    Returns two (S, C) tensors:
      support   = contrib[s,c,pred] - max_{k != pred} contrib[s,c,k]
                  (> 0: sentence s supports the predicted label)
      towards_bad = contrib[s,c,0] - contrib[s,c,2]
                  (> 0: sentence s pushes towards -1 rather than 1)
    """
    S, C, K = contrib.shape
    pred_c = contrib.gather(2, pred.view(1, C, 1).expand(S, C, 1)).squeeze(-1)
    others = contrib.clone()
    others.scatter_(2, pred.view(1, C, 1).expand(S, C, 1), float("-inf"))
    support = pred_c - others.max(dim=2).values
    towards_bad = contrib[..., 0] - contrib[..., 2]
    return support, towards_bad
