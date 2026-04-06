"""Sparse Certificate Retrieval with Adversarial Distractors (Task Family 4).

Motivation
----------
This is the positive-case task closest to real-world long-context
reasoning.  The input consists of many *documents* (segments), only a
few of which contain locally verifiable *certificates*.  The global
answer is an aggregation over document-level certificate signals.

The task tests whether hierarchical models can:

1. **Independently verify** each document's certificate using only local
   information (the verification rule is self-contained per document).
2. **Aggregate** the document-level signals via a simple counting or
   consistency rule that does not require cross-document attention.
3. **Ignore** adversarial distractor documents that either contain no
   certificate, contain a subtly invalid certificate (near-miss), or
   mimic the format of valid certificates (format-clone).

This design maps directly to real tasks like multi-document fact
verification, evidence aggregation, and citation checking.

Compositional Structure
-----------------------
Given D documents d_1, ..., d_D:

    For each document d_i:
        has_cert_i, valid_i = verify_certificate(d_i, rule)

    target = aggregate(valid_1, ..., valid_D, rule, k)

Certificate Types
-----------------
* ``checksum``     — Valid iff ``tag == (a + b) mod 10`` AND
  ``header_key == witness_key``.
* ``key-match``    — Valid iff ``header_key == witness_key``.
* ``triplet-rule`` — Valid iff ``z == (x * y) mod 31``.

Aggregator Rules
----------------
* ``exists_k``    — TRUE iff >= k valid certificates exist.
* ``exact_k``     — TRUE iff exactly k valid certificates exist.
* ``all_types``   — TRUE iff every document with a certificate has a
  valid one.
* ``consistency`` — TRUE iff all valid certificates share the same
  ``header_key`` (mutual consistency check).

Label Balance
-------------
To avoid degenerate label distributions (e.g. always TRUE when
num_relevant >= k), the generator randomises the actual number of
relevant documents per example: ``actual_relevant = rng.randint(0,
num_relevant_docs)``.  This ensures both TRUE and FALSE labels appear
with non-trivial frequency across the dataset.

Distractor Styles
-----------------
* ``random``       — Pure filler text, no certificate fields.
* ``near_miss``    — Contains certificate fields but with incorrect
  values.
* ``format_clone`` — Mimics valid certificate format but values fail
  the verification rule.

Extrapolation Axes
------------------
* **Length** — Increase ``num_docs`` (more documents to scan).
* **Noise** — Increase ``fake_cert_ratio`` (more adversarial fakes).

Scientific Implication
----------------------
Success demonstrates that hierarchical models exploit local verifiability:
each document agent can independently determine certificate status, and
the aggregator merely counts.  Flat models must attend across all
documents simultaneously, which becomes harder as document count grows.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

from .base import BaseGenerator, Example


@dataclass
class SparseCertConfig:
    """Configuration for the Sparse Certificate Retrieval generator.

    Parameters
    ----------
    num_docs : int
        Total number of documents in the input.
    doc_length : int
        Number of filler words per document.
    num_relevant_docs : int
        Maximum number of documents that may contain valid certificates.
        The actual count per example is randomised in [0, num_relevant_docs]
        to ensure non-degenerate label distributions.  Must be <= num_docs.
    fake_cert_ratio : float
        Fraction of non-relevant documents that receive invalid
        (adversarial) certificates.
    certificate_type : str
        Verification rule type: "checksum" (modular arithmetic),
        "key-match" (header/witness key equality), "triplet-rule"
        (multiplicative modular identity).
    aggregator_rule : str
        How document-level signals are combined: "exists_k" (at least k
        valid), "exact_k" (exactly k valid), "all_types" (all certs
        valid), "consistency" (all valid certs mutually consistent).
    aggregator_k : int
        Threshold parameter for exists_k and exact_k rules.
    distractor_style : str
        How non-relevant documents are constructed: "random" (pure filler),
        "near_miss" (broken cert fields), "format_clone" (valid format,
        invalid values).
    mention_noise : float
        Reserved for future use (random noise in certificate mentions).
    seed : int
        Random seed for reproducibility.
    """
    num_docs: int = 16
    doc_length: int = 50
    num_relevant_docs: int = 3
    fake_cert_ratio: float = 0.3
    certificate_type: str = "checksum"  # "checksum", "key-match", "triplet-rule"
    aggregator_rule: str = "exists_k"  # "exists_k", "exact_k", "all_types", "consistency"
    aggregator_k: int = 2
    distractor_style: str = "random"  # "random", "near_miss", "format_clone"
    mention_noise: float = 0.0
    seed: int = 42

    def __post_init__(self):
        if self.num_relevant_docs > self.num_docs:
            raise ValueError(
                f"num_relevant_docs ({self.num_relevant_docs}) must be <= num_docs ({self.num_docs})"
            )


class SparseCertificateGenerator(BaseGenerator):
    """Generator for the Sparse Certificate Retrieval task.

    Produces multi-document inputs where a few documents contain locally
    verifiable certificates and the rest are distractors or adversarial
    near-misses.  The global label is determined by an aggregation rule
    over per-document certificate validity signals.

    The oracle structure assigns one local agent per document, each tasked
    with determining whether its document contains a valid certificate.
    The aggregator then applies the counting or consistency rule.
    """
    task_family = "sparse_certificate"

    def __init__(self, config: SparseCertConfig | None = None, seed: int = 42):
        super().__init__(seed)
        self.config = config or SparseCertConfig(seed=seed)

    def _gen_key(self) -> str:
        return f"K{self.rng.randint(10, 99)}"

    def _gen_filler_text(self, length: int) -> str:
        words = ["data", "info", "report", "note", "entry", "log", "ref", "status",
                 "value", "item", "record", "field", "code", "tag", "mark"]
        return " ".join(self.rng.choice(words) + str(self.rng.randint(0, 99)) for _ in range(length))

    def _make_checksum_cert(self, valid: bool, modulus: int = 10) -> dict:
        a = self.rng.randint(0, 20)
        b = self.rng.randint(0, 20)
        header_key = self._gen_key()
        witness_key = header_key if valid else self._gen_key()
        correct_tag = (a + b) % modulus
        tag = correct_tag if valid else ((correct_tag + self.rng.randint(1, modulus - 1)) % modulus)
        return {
            "header_key": header_key,
            "witness_key": witness_key,
            "a": a,
            "b": b,
            "tag": tag,
            "modulus": modulus,
            "valid": valid and (header_key == witness_key),
        }

    def _make_key_match_cert(self, valid: bool) -> dict:
        key1 = self._gen_key()
        key2 = key1 if valid else self._gen_key()
        token = self.rng.randint(100, 999)
        return {
            "header_key": key1,
            "witness_key": key2,
            "consistency_token": token,
            "valid": valid and (key1 == key2),
        }

    def _make_triplet_cert(self, valid: bool) -> dict:
        x = self.rng.randint(1, 20)
        y = self.rng.randint(1, 20)
        correct_z = (x * y) % 31
        z = correct_z if valid else ((correct_z + self.rng.randint(1, 30)) % 31)
        return {
            "x": x,
            "y": y,
            "z": z,
            "valid": valid and (z == correct_z),
        }

    def _make_certificate(self, valid: bool) -> dict:
        cfg = self.config
        if cfg.certificate_type == "checksum":
            return self._make_checksum_cert(valid)
        elif cfg.certificate_type == "key-match":
            return self._make_key_match_cert(valid)
        elif cfg.certificate_type == "triplet-rule":
            return self._make_triplet_cert(valid)
        return self._make_checksum_cert(valid)

    def _cert_to_text(self, cert: dict) -> str:
        cfg = self.config
        if cfg.certificate_type == "checksum":
            return (
                f"header_key={cert['header_key']} witness_key={cert['witness_key']} "
                f"a={cert['a']} b={cert['b']} tag={cert['tag']}"
            )
        elif cfg.certificate_type == "key-match":
            return (
                f"header_key={cert['header_key']} witness_key={cert['witness_key']} "
                f"token={cert['consistency_token']}"
            )
        elif cfg.certificate_type == "triplet-rule":
            return f"x={cert['x']} y={cert['y']} z={cert['z']}"
        return str(cert)

    def _make_document(self, doc_id: int, has_cert: bool, cert_valid: bool) -> dict:
        cfg = self.config
        filler = self._gen_filler_text(cfg.doc_length)

        if not has_cert:
            if cfg.distractor_style == "near_miss":
                # Include certificate-like fields but obviously broken
                fake = self._make_certificate(False)
                cert_text = self._cert_to_text(fake)
                text = f"[Doc {doc_id}] {filler} | {cert_text} | {filler}"
                return {"doc_id": doc_id, "text": text, "has_cert": False, "cert_valid": False, "cert": None}
            elif cfg.distractor_style == "format_clone":
                fake = self._make_certificate(False)
                cert_text = self._cert_to_text(fake)
                text = f"[Doc {doc_id}] {cert_text} {filler}"
                return {"doc_id": doc_id, "text": text, "has_cert": True, "cert_valid": False, "cert": fake}
            else:
                text = f"[Doc {doc_id}] {filler}"
                return {"doc_id": doc_id, "text": text, "has_cert": False, "cert_valid": False, "cert": None}

        cert = self._make_certificate(cert_valid)
        cert_text = self._cert_to_text(cert)
        # Place cert in middle of filler
        half = cfg.doc_length // 2
        filler1 = self._gen_filler_text(half)
        filler2 = self._gen_filler_text(cfg.doc_length - half)
        text = f"[Doc {doc_id}] {filler1} | CERT: {cert_text} | {filler2}"

        return {"doc_id": doc_id, "text": text, "has_cert": True, "cert_valid": cert["valid"], "cert": cert}

    def _aggregate(self, doc_statuses: list[dict]) -> bool:
        cfg = self.config
        valid_count = sum(1 for d in doc_statuses if d["cert_valid"])

        if cfg.aggregator_rule == "exists_k":
            return valid_count >= cfg.aggregator_k
        elif cfg.aggregator_rule == "exact_k":
            return valid_count == cfg.aggregator_k
        elif cfg.aggregator_rule == "all_types":
            # All docs with certs must be valid
            has_cert = [d for d in doc_statuses if d["has_cert"]]
            return all(d["cert_valid"] for d in has_cert) and len(has_cert) > 0
        elif cfg.aggregator_rule == "consistency":
            # No conflicting certificates
            valid_certs = [d for d in doc_statuses if d["cert_valid"]]
            if len(valid_certs) < 2:
                return len(valid_certs) == 1
            # Check all valid certs have same header_key
            keys = set()
            for d in valid_certs:
                if d["cert"] and "header_key" in d["cert"]:
                    keys.add(d["cert"]["header_key"])
            return len(keys) <= 1
        return False

    def generate_one(self, **params) -> Example:
        cfg = self.config
        for k, v in params.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

        # Randomize the number of relevant docs per example (0 to num_relevant_docs)
        # to ensure non-degenerate label distributions
        actual_relevant = self.rng.randint(0, cfg.num_relevant_docs)
        relevant_ids = sorted(self.rng.sample(range(cfg.num_docs), actual_relevant))
        num_fake = int(cfg.fake_cert_ratio * (cfg.num_docs - cfg.num_relevant_docs))
        remaining = [i for i in range(cfg.num_docs) if i not in relevant_ids]
        fake_ids = sorted(self.rng.sample(remaining, min(num_fake, len(remaining))))

        docs = []
        for i in range(cfg.num_docs):
            if i in relevant_ids:
                docs.append(self._make_document(i, has_cert=True, cert_valid=True))
            elif i in fake_ids:
                docs.append(self._make_document(i, has_cert=True, cert_valid=False))
            else:
                docs.append(self._make_document(i, has_cert=False, cert_valid=False))

        label = self._aggregate(docs)

        # Build certificate rule description
        if cfg.certificate_type == "checksum":
            rule_desc = (
                "A certificate is valid if:\n"
                "1. the document contains fields a, b, and tag\n"
                "2. tag = (a + b) mod 10\n"
                "3. the header key matches the witness key"
            )
        elif cfg.certificate_type == "key-match":
            rule_desc = (
                "A certificate is valid if:\n"
                "1. header_key matches witness_key"
            )
        elif cfg.certificate_type == "triplet-rule":
            rule_desc = (
                "A certificate is valid if:\n"
                "1. the document contains fields x, y, z\n"
                "2. z = (x * y) mod 31"
            )
        else:
            rule_desc = "Check certificate validity."

        # Aggregator description
        if cfg.aggregator_rule == "exists_k":
            agg_desc = f"Return TRUE if at least {cfg.aggregator_k} valid certificates exist.\nReturn FALSE otherwise."
        elif cfg.aggregator_rule == "exact_k":
            agg_desc = f"Return TRUE if exactly {cfg.aggregator_k} valid certificates exist.\nReturn FALSE otherwise."
        elif cfg.aggregator_rule == "all_types":
            agg_desc = "Return TRUE if all documents with certificates have valid ones.\nReturn FALSE otherwise."
        elif cfg.aggregator_rule == "consistency":
            agg_desc = "Return TRUE if all valid certificates are mutually consistent.\nReturn FALSE otherwise."
        else:
            agg_desc = "Aggregate certificates."

        lines = [
            f"There are {cfg.num_docs} documents.",
            "A document may contain a valid certificate.",
            "",
            rule_desc,
            "",
        ]
        for doc in docs:
            lines.append(doc["text"])
        lines.append("")
        lines.append(agg_desc)

        input_text = "\n".join(lines)
        target = "TRUE" if label else "FALSE"

        # Doc statuses for intermediate targets
        doc_statuses = {}
        valid_ids = []
        for doc in docs:
            did = doc["doc_id"]
            if doc["cert_valid"]:
                doc_statuses[f"doc_{did}"] = "valid"
                valid_ids.append(did)
            elif doc["has_cert"]:
                doc_statuses[f"doc_{did}"] = "invalid"
            else:
                doc_statuses[f"doc_{did}"] = "absent"

        task_name = f"sparse_cert_{cfg.certificate_type}_{cfg.aggregator_rule}_d{cfg.num_docs}"

        return Example(
            task_family=self.task_family,
            task_name=task_name,
            split="",
            input_text=input_text,
            target=target,
            intermediate_targets={
                "doc_certificate_status": doc_statuses,
                "valid_doc_ids": valid_ids,
            },
            meta={
                "seed": self.seed,
                "num_docs": cfg.num_docs,
                "num_relevant_docs": cfg.num_relevant_docs,
                "fake_cert_ratio": cfg.fake_cert_ratio,
                "certificate_type": cfg.certificate_type,
                "aggregator_rule": cfg.aggregator_rule,
                "difficulty": "easy" if cfg.num_docs <= 8 else ("medium" if cfg.num_docs <= 32 else "hard"),
            },
            oracle_structure={
                "doc_agents": [
                    {
                        "doc_id": doc["doc_id"],
                        "document_text": doc["text"],
                        "certificate_rule": {"type": cfg.certificate_type},
                    }
                    for doc in docs
                ],
                "aggregator_input": {
                    "doc_summaries": [
                        {"doc_id": doc["doc_id"], "certificate_valid": doc["cert_valid"]}
                        for doc in docs
                    ],
                    "aggregator_rule": cfg.aggregator_rule,
                    "k": cfg.aggregator_k,
                },
            },
            verifier_info={
                "docs": [
                    {"doc_id": d["doc_id"], "has_cert": d["has_cert"], "cert_valid": d["cert_valid"], "cert": d["cert"]}
                    for d in docs
                ],
                "label": label,
            },
            raw_structured_input={
                "docs": [{"doc_id": d["doc_id"], "text": d["text"]} for d in docs],
                "relevant_ids": relevant_ids,
                "fake_ids": fake_ids,
            },
        )

    def verify(self, example: Example) -> bool:
        vi = example.verifier_info
        expected = "TRUE" if vi["label"] else "FALSE"
        return example.target == expected


def main():
    parser = argparse.ArgumentParser(description="Generate Sparse Certificate dataset")
    parser.add_argument("--output", type=str, default="data/sparse_certificate/")
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-docs", type=int, default=16)
    parser.add_argument("--num-relevant", type=int, default=3)
    parser.add_argument("--cert-type", type=str, default="checksum")
    parser.add_argument("--aggregator", type=str, default="exists_k")
    args = parser.parse_args()

    cfg = SparseCertConfig(
        num_docs=args.num_docs,
        num_relevant_docs=args.num_relevant,
        certificate_type=args.cert_type,
        aggregator_rule=args.aggregator,
        seed=args.seed,
    )
    gen = SparseCertificateGenerator(cfg, seed=args.seed)
    output = Path(args.output)

    train = gen.generate_dataset("train", args.n_train, base_seed=args.seed)
    test = gen.generate_dataset("test", args.n_test, base_seed=args.seed + 100000)
    gen.save_dataset(train, output / "iid_train.jsonl")
    gen.save_dataset(test, output / "iid_test.jsonl")

    # Length extrapolation: more docs
    cfg_short = SparseCertConfig(**{**cfg.__dict__, "num_docs": 8})
    cfg_long = SparseCertConfig(**{**cfg.__dict__, "num_docs": 64})
    gen_s = SparseCertificateGenerator(cfg_short, seed=args.seed)
    gen_l = SparseCertificateGenerator(cfg_long, seed=args.seed + 200000)
    gen.save_dataset(gen_s.generate_dataset("train", args.n_train), output / "length_extrap_train.jsonl")
    gen.save_dataset(gen_l.generate_dataset("test", args.n_test, base_seed=args.seed + 200000), output / "length_extrap_test.jsonl")

    # Noise extrapolation: more fakes
    cfg_clean = SparseCertConfig(**{**cfg.__dict__, "fake_cert_ratio": 0.1})
    cfg_noisy = SparseCertConfig(**{**cfg.__dict__, "fake_cert_ratio": 0.8})
    gen_c = SparseCertificateGenerator(cfg_clean, seed=args.seed)
    gen_n = SparseCertificateGenerator(cfg_noisy, seed=args.seed + 300000)
    gen.save_dataset(gen_c.generate_dataset("train", args.n_train), output / "noise_extrap_train.jsonl")
    gen.save_dataset(gen_n.generate_dataset("test", args.n_test, base_seed=args.seed + 300000), output / "noise_extrap_test.jsonl")

    print(f"Generated Sparse Certificate dataset in {output}")


if __name__ == "__main__":
    main()
