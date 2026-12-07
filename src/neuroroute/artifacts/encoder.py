"""ONNX TextEncoder (onnxruntime + tokenizers). No PyTorch, no transformers.

Reproduces sentence-transformers' bge-small pipeline the router was trained with
(training/features/embed.py): lowercase the text (`do_lower_case`), tokenize with the model's
tokenizer.json, truncate to `max_seq_length` tokens, run the encoder, take the CLS vector,
L2-normalise. The ONNX graph is the CLS-output export from training/export/onnx_router.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from tokenizers import Tokenizer

from neuroroute.core.encoder import Embeddings, l2_normalise

_PAD = "[PAD]"  # noqa: S105  (BERT WordPiece padding token, not a secret)


class OnnxTextEncoder:
    def __init__(
        self,
        *,
        name: str,
        model_path: Path,
        tokenizer_path: Path,
        max_seq_length: int,
        do_lower_case: bool,
        dim: int,
        threads: int,
    ) -> None:
        self.name = name
        self.dim = dim
        self.max_seq_length = max_seq_length
        self._lower = do_lower_case
        tok = Tokenizer.from_file(str(tokenizer_path))
        tok.enable_truncation(max_length=max_seq_length)
        pad = tok.token_to_id(_PAD)
        tok.enable_padding(pad_id=0 if pad is None else pad, pad_token=_PAD)
        self._tok = tok
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self._feeds = {i.name for i in self._sess.get_inputs()}

    def encode(self, texts: list[str]) -> Embeddings:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = self._tok.encode_batch([t.lower() if self._lower else t for t in texts])
        arrays = {
            "input_ids": np.array([e.ids for e in batch], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in batch], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in batch], dtype=np.int64),
        }
        cls = self._sess.run(None, {k: v for k, v in arrays.items() if k in self._feeds})[0]
        return l2_normalise(cls)
