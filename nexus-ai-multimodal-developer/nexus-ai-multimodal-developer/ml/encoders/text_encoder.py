"""
Text Encoder
============
PRETRAINED (preferred, requires internet on first run):
    transformers.AutoModel + AutoTokenizer, e.g. "bert-base-uncased"
    (set TEXT_MODEL in .env to any Hugging Face model id).

FALLBACK: a real trainable embedding + BiLSTM encoder with a lightweight
whitespace tokenizer + hashing vocabulary. Not a mock -- a genuine forward
pass -- just untrained/semantically weaker than a pretrained Transformer
until you fine-tune it or get internet access to download BERT.
"""
import logging
import hashlib
import os
import re

import torch
import torch.nn as nn

logger = logging.getLogger("nexus.text_encoder")

TEXT_EMBED_DIM_PRETRAINED = 768
TEXT_EMBED_DIM_FALLBACK = 512
VOCAB_HASH_SIZE = 30522  # matches BERT vocab size for parity


def _hash_tokenize(text: str, max_len: int = 64) -> torch.Tensor:
    tokens = re.findall(r"\w+", text.lower())[:max_len]
    ids = [
        int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "big")
        % VOCAB_HASH_SIZE
        for tok in tokens
    ] or [0]
    return torch.tensor(ids, dtype=torch.long)


class BiLSTMFallbackEncoder(nn.Module):
    def __init__(self, out_dim: int = TEXT_EMBED_DIM_FALLBACK):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_HASH_SIZE, 256, padding_idx=0)
        self.lstm = nn.LSTM(256, out_dim // 2, batch_first=True, bidirectional=True)

    def forward(self, texts: list) -> torch.Tensor:
        seqs = [_hash_tokenize(t) for t in texts]
        padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
        emb = self.embedding(padded)
        out, (h_n, _) = self.lstm(emb)
        # concat final forward/backward hidden states
        return torch.cat([h_n[0], h_n[1]], dim=-1)


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        preference = os.getenv("TEXT_MODEL", "lightweight_bilstm")
        self.backend_name = "bilstm_fallback"
        self.embed_dim = TEXT_EMBED_DIM_FALLBACK
        self.tokenizer = None
        self.model = BiLSTMFallbackEncoder(self.embed_dim)
        self._use_hf = False

        if preference in {"lightweight_bilstm", "fallback", "none"}:
            return

        try:
            from transformers import AutoTokenizer, AutoModel

            self.tokenizer = AutoTokenizer.from_pretrained(preference)
            self.model = AutoModel.from_pretrained(preference)
            self.embed_dim = TEXT_EMBED_DIM_PRETRAINED
            self.backend_name = f"{preference} (HF pretrained)"
            self._use_hf = True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not load pretrained text model '%s' (%s). "
                "Falling back to untrained BiLSTM encoder.",
                preference, exc,
            )

    def forward(self, texts: list) -> torch.Tensor:
        if self._use_hf:
            device = next(self.model.parameters()).device
            enc = self.tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True, max_length=128
            ).to(device)
            out = self.model(**enc)
            # mean-pool token embeddings (attention-masked) -> sentence embedding
            mask = enc["attention_mask"].unsqueeze(-1).float()
            summed = (out.last_hidden_state * mask).sum(1)
            counts = mask.sum(1).clamp(min=1e-9)
            return summed / counts
        return self.model(texts)
