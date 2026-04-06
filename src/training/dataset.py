"""Dataset and tokenizer utilities for the benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..generators.base import Example


class SimpleTokenizer:
    """Character/token-level tokenizer for benchmark tasks."""

    def __init__(self, vocab: dict[str, int] | None = None):
        self.token_to_id: dict[str, int] = vocab or {}
        self.id_to_token: dict[int, str] = {v: k for k, v in self.token_to_id.items()}
        self._pad_id = 0
        self._unk_id = 1

        if not self.token_to_id:
            self.token_to_id["<PAD>"] = 0
            self.token_to_id["<UNK>"] = 1
            self.id_to_token[0] = "<PAD>"
            self.id_to_token[1] = "<UNK>"

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self._pad_id

    def build_vocab(self, examples: list[Example]):
        """Build vocabulary from examples."""
        for ex in examples:
            for token in ex.input_text.split():
                if token not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[token] = idx
                    self.id_to_token[idx] = token
        # Also add individual characters for character-level fallback
        for ex in examples:
            for ch in ex.input_text:
                if ch not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[ch] = idx
                    self.id_to_token[idx] = ch

    def encode(self, text: str, mode: str = "word") -> list[int]:
        """Encode text to token IDs."""
        if mode == "word":
            tokens = text.split()
        elif mode == "char":
            tokens = list(text)
        else:
            tokens = text.split()

        return [self.token_to_id.get(t, self._unk_id) for t in tokens]

    def decode(self, ids: list[int], mode: str = "word") -> str:
        sep = " " if mode == "word" else ""
        return sep.join(self.id_to_token.get(i, "<UNK>") for i in ids if i != self._pad_id)

    def save(self, path: str | Path):
        with open(path, "w") as f:
            json.dump(self.token_to_id, f)

    @classmethod
    def load(cls, path: str | Path) -> SimpleTokenizer:
        with open(path) as f:
            vocab = json.load(f)
        return cls(vocab)


class BenchmarkDataset(Dataset):
    """PyTorch dataset for benchmark examples."""

    def __init__(
        self,
        examples: list[Example],
        tokenizer: SimpleTokenizer,
        max_len: int = 1024,
        encode_mode: str = "word",
        target_map: dict[str, int] | None = None,
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.encode_mode = encode_mode
        self.target_map = target_map or {"0": 0, "1": 1, "FALSE": 0, "TRUE": 1}

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self.examples[idx]

        # Encode input
        ids = self.tokenizer.encode(ex.input_text, mode=self.encode_mode)
        ids = ids[: self.max_len]
        length = len(ids)

        # Pad
        pad_len = self.max_len - length
        input_ids = ids + [self.tokenizer.pad_id] * pad_len
        attention_mask = [1] * length + [0] * pad_len

        # Encode target
        target = self.target_map.get(ex.target, 0)

        # Encode intermediate targets if available
        intermediate = []
        if "block_parities" in ex.intermediate_targets:
            intermediate = ex.intermediate_targets["block_parities"]
        elif "carry_chain" in ex.intermediate_targets:
            intermediate = ex.intermediate_targets["carry_chain"]
        elif "node_values" in ex.intermediate_targets:
            vals = ex.intermediate_targets["node_values"]
            intermediate = list(vals.values()) if isinstance(vals, dict) else vals

        # Pad intermediates
        max_inter = 32
        intermediate = intermediate[:max_inter]
        inter_pad = max_inter - len(intermediate)
        intermediate = intermediate + [-1] * inter_pad

        result = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "target": torch.tensor(target, dtype=torch.long),
            "intermediate_targets": torch.tensor(intermediate, dtype=torch.long),
            "length": torch.tensor(length, dtype=torch.long),
        }

        return result

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        tokenizer: SimpleTokenizer,
        max_len: int = 1024,
        encode_mode: str = "word",
    ) -> BenchmarkDataset:
        examples = []
        with open(path) as f:
            for line in f:
                examples.append(Example.from_dict(json.loads(line)))
        return cls(examples, tokenizer, max_len, encode_mode)


class OracleHANDataset(Dataset):
    """Dataset that provides oracle segment boundaries for HAN models."""

    def __init__(
        self,
        examples: list[Example],
        tokenizer: SimpleTokenizer,
        max_seg_len: int = 128,
        max_segments: int = 32,
        encode_mode: str = "word",
        target_map: dict[str, int] | None = None,
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seg_len = max_seg_len
        self.max_segments = max_segments
        self.encode_mode = encode_mode
        self.target_map = target_map or {"0": 0, "1": 1, "FALSE": 0, "TRUE": 1}

    def __len__(self) -> int:
        return len(self.examples)

    def _extract_segments(self, ex: Example) -> list[str]:
        """Extract segment texts from oracle structure."""
        oracle = ex.oracle_structure
        segments = []

        if "blocks" in oracle:
            for block in oracle["blocks"]:
                tokens = block.get("tokens", [])
                segments.append(" ".join(str(t) for t in tokens))
        elif "chunks" in oracle:
            for chunk in oracle["chunks"]:
                text = f"{chunk.get('a_chunk', '')} {chunk.get('b_chunk', '')}"
                segments.append(text.strip())
        elif "subtrees" in oracle:
            for sub in oracle["subtrees"]:
                segments.append(json.dumps(sub.get("subtree_spec", {})))
        elif "doc_agents" in oracle:
            for agent in oracle["doc_agents"]:
                segments.append(agent.get("document_text", ""))
        elif "pair_agents" in oracle:
            for agent in oracle["pair_agents"]:
                a = " ".join(str(b) for b in agent.get("block_a", []))
                b = " ".join(str(b) for b in agent.get("block_b", []))
                segments.append(f"{a} | {b}")
        else:
            # Fallback: split by newlines
            segments = [s for s in ex.input_text.split("\n") if s.strip()]

        return segments

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self.examples[idx]
        segments = self._extract_segments(ex)
        segments = segments[: self.max_segments]

        all_seg_ids = []
        all_seg_masks = []
        for seg_text in segments:
            ids = self.tokenizer.encode(seg_text, mode=self.encode_mode)
            ids = ids[: self.max_seg_len]
            length = len(ids)
            pad_len = self.max_seg_len - length
            all_seg_ids.append(ids + [self.tokenizer.pad_id] * pad_len)
            all_seg_masks.append([1] * length + [0] * pad_len)

        # Pad to max_segments
        num_segs = len(all_seg_ids)
        for _ in range(self.max_segments - num_segs):
            all_seg_ids.append([self.tokenizer.pad_id] * self.max_seg_len)
            all_seg_masks.append([0] * self.max_seg_len)

        segment_count_mask = [1] * num_segs + [0] * (self.max_segments - num_segs)

        target = self.target_map.get(ex.target, 0)

        # Intermediate targets per segment
        intermediate = []
        if "block_parities" in ex.intermediate_targets:
            intermediate = ex.intermediate_targets["block_parities"]
        elif "carry_chain" in ex.intermediate_targets:
            intermediate = ex.intermediate_targets["carry_chain"]
        intermediate = intermediate[: self.max_segments]
        inter_pad = self.max_segments - len(intermediate)
        intermediate = intermediate + [-1] * inter_pad

        return {
            "segment_ids": torch.tensor(all_seg_ids, dtype=torch.long),
            "segment_masks": torch.tensor(all_seg_masks, dtype=torch.long),
            "segment_count_mask": torch.tensor(segment_count_mask, dtype=torch.long),
            "target": torch.tensor(target, dtype=torch.long),
            "intermediate_targets": torch.tensor(intermediate, dtype=torch.long),
        }
