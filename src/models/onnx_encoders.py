"""ONNX Runtime Bi-Encoder, Cross-Encoder Reranker, and NLI Faithfulness Verifier."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

from src.utils.config import PROJECT_ROOT, load_config

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _make_session(model_path: Path, num_threads: int = 6) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def ensure_onnx_models(config_path: Path | None = None) -> dict[str, Path]:
    """Ensure HF ONNX FP32/quantized models and local INT8 artifacts exist under models/."""
    cfg = load_config(config_path)["models"]
    models_dir = PROJECT_ROOT / "models"
    hf_cache = models_dir / "hf_cache"
    models_dir.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)

    bi_sub = hf_cache / cfg["bi_encoder_repo"].replace("/", "__")
    bi_fp32 = Path(hf_hub_download(cfg["bi_encoder_repo"], cfg["bi_encoder_onnx_file"], local_dir=bi_sub))
    bi_tok = Path(hf_hub_download(cfg["bi_encoder_repo"], "tokenizer.json", local_dir=bi_sub))
    bi_int8 = models_dir / "bge_small_int8.onnx"
    if not bi_int8.exists():
        quantize_dynamic(str(bi_fp32), str(bi_int8), weight_type=QuantType.QUInt8)

    ce_sub = hf_cache / cfg["cross_encoder_repo"].replace("/", "__")
    ce_fp32 = Path(hf_hub_download(cfg["cross_encoder_repo"], cfg["cross_encoder_onnx_file"], local_dir=ce_sub))
    ce_tok = Path(hf_hub_download(cfg["cross_encoder_repo"], "tokenizer.json", local_dir=ce_sub))
    ce_int8 = models_dir / "reranker_minilm_int8.onnx"
    if not ce_int8.exists():
        quantize_dynamic(str(ce_fp32), str(ce_int8), weight_type=QuantType.QUInt8)

    nli_sub = hf_cache / cfg["nli_repo"].replace("/", "__")
    nli_onnx = Path(hf_hub_download(cfg["nli_repo"], cfg["nli_onnx_file"], local_dir=nli_sub))
    nli_tok = Path(hf_hub_download(cfg["nli_repo"], "tokenizer.json", local_dir=nli_sub))

    return {
        "bi_fp32": bi_fp32,
        "bi_int8": bi_int8,
        "bi_tokenizer": bi_tok,
        "ce_fp32": ce_fp32,
        "ce_int8": ce_int8,
        "ce_tokenizer": ce_tok,
        "nli_onnx": nli_onnx,
        "nli_tokenizer": nli_tok,
    }


class OnnxBiEncoder:
    """CPU ONNX Runtime dense bi-encoder using CLS pooling and L2 normalization."""

    def __init__(self, model_path: Path, tokenizer_path: Path, max_length: int = 256) -> None:
        self.model_path = Path(model_path)
        self.session = _make_session(self.model_path)
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        n = len(texts)
        if n <= batch_size:
            order = np.arange(n)
        else:
            order = np.argsort([len(str(t)) for t in texts])
        out = np.zeros((n, 384), dtype=np.float32)
        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            batch = [str(texts[int(i)]) for i in idxs]
            encs = self.tokenizer.encode_batch(batch)
            input_ids = np.asarray([e.ids for e in encs], dtype=np.int64)
            attn_mask = np.asarray([e.attention_mask for e in encs], dtype=np.int64)
            feed: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
            }
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.asarray([e.type_ids for e in encs], dtype=np.int64)
            last_hidden = self.session.run(None, feed)[0]
            cls_vecs = last_hidden[:, 0, :].astype(np.float32)
            norms = np.linalg.norm(cls_vecs, axis=1, keepdims=True)
            cls_vecs /= np.maximum(norms, 1e-12)
            out[idxs] = cls_vecs
        return out

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        prefixed = [f"{BGE_QUERY_PREFIX}{q}" for q in queries]
        return self.encode(prefixed, batch_size=batch_size)


class OnnxCrossEncoder:
    """CPU ONNX Runtime cross-encoder reranker over (query, passage) pairs."""

    def __init__(self, model_path: Path, tokenizer_path: Path, max_length: int = 320) -> None:
        self.model_path = Path(model_path)
        self.session = _make_session(self.model_path)
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    def score_pairs(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        all_scores: list[np.ndarray] = []
        for start in range(0, len(pairs), batch_size):
            batch = [(str(q), str(p)) for q, p in pairs[start : start + batch_size]]
            encs = self.tokenizer.encode_batch(batch)
            feed: dict[str, np.ndarray] = {
                "input_ids": np.asarray([e.ids for e in encs], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encs], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.asarray([e.type_ids for e in encs], dtype=np.int64)
            logits = self.session.run(None, feed)[0]
            all_scores.append(logits.reshape(-1).astype(np.float32))
        return np.concatenate(all_scores)


class OnnxNliVerifier:
    """Local CPU DeBERTa NLI verifier (label 0=contradiction, 1=entailment, 2=neutral)."""

    def __init__(self, model_path: Path, tokenizer_path: Path, max_length: int = 256) -> None:
        self.model_path = Path(model_path)
        self.session = _make_session(self.model_path)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    def verify_pairs(
        self,
        premise_hypothesis_pairs: Sequence[tuple[str, str]],
        batch_size: int = 16,
    ) -> list[dict[str, float]]:
        if not premise_hypothesis_pairs:
            return []
        outputs: list[dict[str, float]] = []
        for start in range(0, len(premise_hypothesis_pairs), batch_size):
            batch = [(str(p), str(h)) for p, h in premise_hypothesis_pairs[start : start + batch_size]]
            encs = self.tokenizer.encode_batch(batch)
            feed = {
                "input_ids": np.asarray([e.ids for e in encs], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encs], dtype=np.int64),
            }
            logits = self.session.run(None, feed)[0].astype(np.float64)
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            probs = np.exp(shifted)
            probs /= np.sum(probs, axis=1, keepdims=True)
            for row in probs:
                outputs.append(
                    {
                        "contradiction": float(row[0]),
                        "entailment": float(row[1]),
                        "neutral": float(row[2]),
                        "faithful_prob": float(row[1] + 0.5 * row[2]),
                    }
                )
        return outputs
