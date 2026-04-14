"""Dataset and tokeniser utilities for the benchmark.

Motivation
----------
This module bridges the gap between the generator output (``Example``
dataclass with natural-language text) and the model input (padded
integer tensors with attention masks).  It provides three components:

``SimpleTokenizer``
    A minimal word/character-level tokeniser that builds a vocabulary
    from training examples.  Not a learned tokeniser (no BPE or
    SentencePiece) — this is deliberate: the benchmark tasks use
    controlled vocabularies (R0, R1, D0, D1, etc.) where sub-word
    tokenisation would be counterproductive.  The tokeniser assigns
    sequential integer IDs, with reserved tokens <PAD> (0) and <UNK> (1).

``BenchmarkDataset``
    PyTorch Dataset for flat models (FlatTransformer, FlatTransformerIntermediate,
    LearnedHTN).  Encodes ``input_text`` to padded token IDs with
    attention masks, maps string targets to integer class indices via
    ``target_map``, and extracts intermediate targets from the example's
    ``intermediate_targets`` dict (block parities, carry chains, or
    node values depending on task family).

``OracleHTNDataset``
    PyTorch Dataset for Oracle-HTN.  Instead of encoding the full input
    as a flat sequence, it extracts per-segment token sequences from the
    ``oracle_structure`` field.  Each segment is independently tokenised
    and padded to ``max_seg_len``, and the number of segments is padded
    to ``max_segments``.  A ``segment_count_mask`` indicates which
    segments are real vs. padding.

    The ``_extract_segments()`` method handles all task families:
    - tree_parity: ``oracle_structure["blocks"]`` -> block token lists
    - segmented_addition: ``oracle_structure["chunks"]`` -> chunk pairs
    - tree_formula: ``oracle_structure["subtrees"]`` -> serialised subtrees
    - sparse_certificate: ``oracle_structure["doc_agents"]`` -> document texts
    - crossblock_match: ``oracle_structure["pair_agents"]`` -> block pairs
    - Fallback: split input_text by newlines

Implementation Notes
--------------------
* Intermediate targets are padded to a fixed length (32 for flat, or
  max_segments for oracle) with -1 as the padding value.  The training
  loop masks out -1 targets when computing auxiliary loss.
* ``target_map`` supports both bit-string targets ("0"/"1") and
  Boolean targets ("TRUE"/"FALSE") via a unified mapping to 0/1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..generators.base import Example


class SimpleTokenizer:
    """Minimal word/character-level tokeniser with sequential ID assignment.

    Builds vocabulary from training examples by iterating over
    whitespace-split tokens and individual characters.  No sub-word
    tokenisation — the benchmark's controlled vocabularies (R0, R1, D0,
    D1, block/region markers) are best handled at the word level.

    Special tokens: <PAD> = 0, <UNK> = 1.
    """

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
    """PyTorch Dataset for flat models (FlatTransformer, FlatTransformerIntermediate, LearnedHTN).

    Encodes each example's ``input_text`` as a padded token ID tensor
    with an attention mask, maps the string target to an integer class
    index, and extracts task-specific intermediate targets for auxiliary
    supervision.
    """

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
        it = ex.intermediate_targets
        if "block_parities" in it:
            intermediate = list(it["block_parities"])
        elif "carry_chain" in it:
            intermediate = list(it["carry_chain"])
        elif "node_values" in it:
            vals = it["node_values"]
            if isinstance(vals, dict):
                subtrees = ex.oracle_structure.get("subtrees", [])
                if subtrees:
                    intermediate = [vals.get(sub["subtree_root"], -1) for sub in subtrees]
                else:
                    intermediate = list(vals.values())
            else:
                intermediate = list(vals)
        elif "doc_certificate_status" in it:
            status = it["doc_certificate_status"]
            if isinstance(status, dict):
                intermediate = [1 if v == "valid" else 0 for v in status.values()]
            else:
                intermediate = list(status)
        elif "pair_results" in it:
            pairs = it["pair_results"]
            intermediate = [p["result"] if isinstance(p, dict) else p for p in pairs]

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


class OracleHTNDataset(Dataset):
    """PyTorch Dataset for Oracle-HTN with ground-truth segment boundaries.

    Extracts per-segment token sequences from ``oracle_structure``,
    tokenises and pads each segment independently, and provides a
    ``segment_count_mask`` indicating real vs. padding segments.

    Unlike ``BenchmarkDataset``, this produces 3D tensors:
    ``(num_segments, seg_len)`` for segment_ids and segment_masks.
    """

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

    def _extract_intermediate_targets(self, ex: Example) -> list[int]:
        """Extract per-segment intermediate targets as a list of 0/1 ints."""
        it = ex.intermediate_targets
        if "block_parities" in it:
            # tree_parity: list of 0/1 ints
            return list(it["block_parities"])
        elif "carry_chain" in it:
            # segmented_addition: list of 0/1 ints
            return list(it["carry_chain"])
        elif "node_values" in it:
            # tree_formula: dict of node_name -> 0/1
            # First segment is root gate (intermediate target = root value),
            # then one per subtree root
            vals = it["node_values"]
            subtrees = ex.oracle_structure.get("subtrees", [])
            agg = ex.oracle_structure.get("aggregator_input", {})
            targets = []
            if agg.get("root_gate") and subtrees and isinstance(vals, dict):
                targets.append(vals.get("Node0", -1))  # root segment target
                targets.extend(vals.get(sub["subtree_root"], -1) for sub in subtrees)
                return targets
            elif subtrees and isinstance(vals, dict):
                return [vals.get(sub["subtree_root"], -1) for sub in subtrees]
            elif isinstance(vals, dict):
                return list(vals.values())
            return list(vals)
        elif "doc_certificate_status" in it:
            # sparse_certificate: dict of doc_id -> "valid"/"invalid"/"absent"
            status = it["doc_certificate_status"]
            if isinstance(status, dict):
                return [1 if v == "valid" else 0 for v in status.values()]
            return list(status)
        elif "pair_results" in it:
            # crossblock_match: list of {'pair': [...], 'result': 0/1}
            pairs = it["pair_results"]
            return [p["result"] if isinstance(p, dict) else p for p in pairs]
        # global_hash and others: no per-segment binary targets
        return []

    @staticmethod
    def _subtree_to_text(spec: dict) -> str:
        """Convert a subtree spec dict to readable formula text.

        Uses space-separated format matching the input_text style so
        that all tokens are in the vocabulary.
        """
        lines = []

        def _visit(node: dict):
            nid = node.get("node_id", "?")
            if node.get("type") == "leaf":
                lines.append(f"{nid} = {node.get('value', 0)}")
            else:
                gate = node.get("gate", "?")
                children = node.get("children", [])
                child_ids = ", ".join(c.get("node_id", "?") for c in children)
                lines.append(f"{nid} = {gate}({child_ids})")
                for c in children:
                    _visit(c)

        _visit(spec)
        return "\n".join(lines)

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
                # Space-separate digits so each character is a known token
                a = " ".join(chunk.get("a_chunk", ""))
                b = " ".join(chunk.get("b_chunk", ""))
                segments.append(f"{a} {b}")
        elif "subtrees" in oracle:
            # Include root gate as first segment so the aggregator knows
            # which operation to apply to the subtree summary vectors.
            agg = oracle.get("aggregator_input", {})
            root_gate = agg.get("root_gate")
            if root_gate:
                subtree_roots = [s.get("subtree_root", "?") for s in oracle["subtrees"]]
                root_line = f"Node0 = {root_gate}({', '.join(subtree_roots)})"
                segments.append(root_line)
            for sub in oracle["subtrees"]:
                segments.append(self._subtree_to_text(sub.get("subtree_spec", {})))
        elif "doc_agents" in oracle:
            for agent in oracle["doc_agents"]:
                segments.append(agent.get("document_text", ""))
        elif "pair_agents" in oracle:
            for agent in oracle["pair_agents"]:
                a = " ".join(str(b) for b in agent.get("block_a", []))
                b = " ".join(str(b) for b in agent.get("block_b", []))
                segments.append(f"{a} {b}")
        elif "chunk_agents" in oracle:
            for agent in oracle["chunk_agents"]:
                tokens = agent.get("tokens", [])
                segments.append(" ".join(str(t) for t in tokens))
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

        # Intermediate targets per segment (one binary label per segment)
        intermediate = self._extract_intermediate_targets(ex)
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
