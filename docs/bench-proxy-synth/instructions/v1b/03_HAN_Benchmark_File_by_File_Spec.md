# HAN Separation Benchmark: File-by-File Build Spec

This document is the implementation-rigid companion to the higher-level benchmark brief.
It is intended to be handed directly to Claude Code or another coding agent.

It assumes the following project-level claim:

> Hierarchical architectures should outperform flat models specifically on tasks that admit sufficient, verifiable, compositional summaries, and should not automatically help on tasks without such summaries.

This file translates that claim into exact repository structure, module contracts, function signatures, configuration schemas, and staged implementation tasks. It builds directly on the benchmark roadmap and bilevel-first theorem plan.  

---

## 0. Build priorities

### Phase 1 MVP

Implement these three first:

1. `tree_parity`
2. `segmented_addition`
3. `crossblock_match`

These are sufficient for the first clean story:

- exact-summary positive case,
- compact-state positive case,
- no-summary negative control. 

### Phase 2

4. `sparse_certificate`
5. `tree_formula`
6. `global_hash`

---

## 1. Target repository layout

```text
han-separation-bench/
  README.md
  ROADMAP.md
  requirements.txt
  pyproject.toml
  configs/
    tree_parity.yaml
    segmented_addition.yaml
    tree_formula.yaml
    sparse_certificate.yaml
    crossblock_match.yaml
    global_hash.yaml
    training/
      flat.yaml
      flat_aux.yaml
      han_oracle.yaml
      han_learned.yaml
  data/
    raw/
    processed/
  results/
  scripts/
    generate_dataset.py
    train_model.py
    evaluate_model.py
    run_experiment.py
    run_mvp.sh
  src/
    han_bench/
      __init__.py
      constants.py
      types.py
      io_utils.py
      registry.py
      seed.py
      token_counting.py
      budget.py
      task_base.py
      verifier_base.py
      model_base.py
      metrics_base.py
      tasks/
        __init__.py
        tree_parity.py
        segmented_addition.py
        tree_formula.py
        sparse_certificate.py
        crossblock_match.py
        global_hash.py
      models/
        __init__.py
        flat_transformer.py
        flat_aux_transformer.py
        han_oracle.py
        han_learned.py
        modules/
          embeddings.py
          local_encoder.py
          summary_bottleneck.py
          aggregator.py
          router.py
          segmenter.py
      verifiers/
        __init__.py
        tree_parity_verifier.py
        segmented_addition_verifier.py
        tree_formula_verifier.py
        sparse_certificate_verifier.py
        crossblock_match_verifier.py
        global_hash_verifier.py
      metrics/
        __init__.py
        accuracy.py
        extrapolation.py
        sensitivity.py
        summary_fidelity.py
        routing.py
        certificate.py
        budget_metrics.py
      training/
        __init__.py
        trainer.py
        losses.py
        datamodule.py
        collate.py
        optimizer_factory.py
      evaluation/
        __init__.py
        evaluator.py
        perturbation.py
        prediction_dump.py
      plots/
        __init__.py
        plot_accuracy_vs_length.py
        plot_accuracy_vs_noise.py
        plot_sample_efficiency.py
        plot_depth_curves.py
        plot_budget_frontier.py
  tests/
    test_tree_parity_generator.py
    test_segmented_addition_generator.py
    test_crossblock_match_generator.py
    test_tree_formula_generator.py
    test_sparse_certificate_generator.py
    test_global_hash_generator.py
    test_verifiers.py
    test_registry.py
    test_metrics.py
```

---

## 2. Global type contracts

Create `src/han_bench/types.py` with the following dataclasses.

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class Example:
    task_family: str
    task_name: str
    split: str
    input_text: str
    target: str
    intermediate_targets: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    oracle_structure: Dict[str, Any] = field(default_factory=dict)
    verifier_info: Dict[str, Any] = field(default_factory=dict)
    raw_structured_input: Dict[str, Any] = field(default_factory=dict)

@dataclass
class DatasetBundle:
    train: List[Example]
    val: List[Example]
    test_iid: List[Example]
    test_length: List[Example]
    test_noise: List[Example]
    test_structure: List[Example]

@dataclass
class Prediction:
    example_id: str
    final_answer: str
    confidence: Optional[float]
    intermediate_outputs: Dict[str, Any] = field(default_factory=dict)
    support_outputs: Dict[str, Any] = field(default_factory=dict)
    raw_output_text: Optional[str] = None

@dataclass
class BudgetTrace:
    billed_tokens: int = 0
    raw_tokens_read: int = 0
    unique_source_tokens: int = 0
    peak_active_tokens: int = 0
    integrated_active_tokens: int = 0
    quadratic_active_proxy: int = 0
    num_model_calls: int = 0
    num_messages: int = 0
    num_verifier_calls: int = 0
    num_branches: int = 0
    latency_ms: Optional[float] = None
```

---

## 3. Base interfaces

### 3.1 Task base

Create `src/han_bench/task_base.py`.

```python
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List
from .types import Example, DatasetBundle

class TaskFamily(ABC):
    name: str

    @abstractmethod
    def generate_bundle(self, config: Dict[str, Any]) -> DatasetBundle:
        ...

    @abstractmethod
    def generate_example(self, split: str, difficulty: str, seed: int, **kwargs: Any) -> Example:
        ...

    @abstractmethod
    def verify_target(self, example: Example) -> bool:
        ...

    @abstractmethod
    def perturb_example(self, example: Example, perturbation_type: str, seed: int) -> Example:
        ...

    @abstractmethod
    def get_summary_schema(self) -> Dict[str, Any]:
        ...
```

### 3.2 Verifier base

Create `src/han_bench/verifier_base.py`.

```python
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict
from .types import Example, Prediction

class LocalVerifier(ABC):
    name: str

    @abstractmethod
    def verify_local(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        ...

    @abstractmethod
    def verify_prediction(self, example: Example, prediction: Prediction) -> Dict[str, Any]:
        ...
```

### 3.3 Model base

Create `src/han_bench/model_base.py`.

```python
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from .types import Example, Prediction, BudgetTrace

class BenchmarkModel(ABC):
    name: str

    @abstractmethod
    def fit(self, train_examples: List[Example], val_examples: List[Example], config: Dict[str, Any]) -> None:
        ...

    @abstractmethod
    def predict(self, examples: List[Example], config: Dict[str, Any]) -> List[Prediction]:
        ...

    @abstractmethod
    def estimate_budget(self, examples: List[Example], predictions: List[Prediction], config: Dict[str, Any]) -> BudgetTrace:
        ...
```

---

## 4. Registry layer

Create `src/han_bench/registry.py`.

```python
from typing import Dict, Type
from .task_base import TaskFamily
from .model_base import BenchmarkModel
from .verifier_base import LocalVerifier

TASK_REGISTRY: Dict[str, Type[TaskFamily]] = {}
MODEL_REGISTRY: Dict[str, Type[BenchmarkModel]] = {}
VERIFIER_REGISTRY: Dict[str, Type[LocalVerifier]] = {}

def register_task(name: str, cls: Type[TaskFamily]) -> None:
    TASK_REGISTRY[name] = cls

def register_model(name: str, cls: Type[BenchmarkModel]) -> None:
    MODEL_REGISTRY[name] = cls

def register_verifier(name: str, cls: Type[LocalVerifier]) -> None:
    VERIFIER_REGISTRY[name] = cls
```

---

## 5. Shared JSON example format

All saved examples must serialize to this schema:

```json
{
  "task_family": "tree_parity",
  "task_name": "tree_parity_depth3_noise20",
  "split": "train",
  "input_text": "...",
  "target": "1",
  "intermediate_targets": {},
  "meta": {
    "seed": 123,
    "difficulty": "medium"
  },
  "oracle_structure": {},
  "verifier_info": {},
  "raw_structured_input": {}
}
```

This matches the detailed generator-spec plan. 

---

## 6. Task-specific module contracts

## 6.1 `tasks/tree_parity.py`

### Config dataclass

```python
from dataclasses import dataclass

@dataclass
class TreeParityConfig:
    num_blocks: int
    block_size: int
    num_relevant_per_block: int
    distractor_ratio: float
    tree_branching_factor: int
    tree_depth: int
    relevant_marker_mode: str
    symbol_alphabet_size: int
    distractor_type: str
    output_mode: str
    seed: int
```

### Required functions

```python
def generate_tree_parity_instance(config: TreeParityConfig, split: str, difficulty: str, seed: int) -> Example:
    ...

def build_xor_tree(block_bits: list[int], branching_factor: int) -> dict:
    ...

def compute_block_parity(relevant_bits: list[int]) -> int:
    ...

def render_tree_parity_prompt(raw: dict, marker_mode: str) -> str:
    ...

def perturb_tree_parity(example: Example, perturbation_type: str, seed: int) -> Example:
    ...
```

### `raw_structured_input` must contain

```json
{
  "blocks": [
    {
      "tokens": ["D0", "R1", "D1"],
      "relevant_indices": [1],
      "relevant_bits": [1],
      "block_parity": 1
    }
  ],
  "composition_tree": {...}
}
```

### `intermediate_targets` must contain

```json
{
  "block_parities": [1, 0, 1, 1],
  "tree_internal_values": [1, 0, 1]
}
```

### Verifier file

`verifiers/tree_parity_verifier.py`

```python
class TreeParityVerifier(LocalVerifier):
    def verify_local(self, payload: dict) -> dict:
        ...

    def verify_prediction(self, example: Example, prediction: Prediction) -> dict:
        ...
```

Verifier should check:
- whether predicted relevant positions are correct,
- whether predicted block parity matches exact parity,
- whether final answer matches tree aggregation.

---

## 6.2 `tasks/segmented_addition.py`

### Config dataclass

```python
@dataclass
class SegmentedAdditionConfig:
    total_bits: int
    chunk_size: int
    base: int
    carry_density_mode: str
    formatting_noise: float
    expose_carry_in: bool
    request_intermediate_outputs: bool
    seed: int
```

### Required functions

```python
def generate_segmented_addition_instance(config: SegmentedAdditionConfig, split: str, difficulty: str, seed: int) -> Example:
    ...

def split_into_chunks(bitstring: str, chunk_size: int) -> list[str]:
    ...

def add_chunk(a_chunk: str, b_chunk: str, carry_in: int, base: int = 2) -> tuple[str, int]:
    ...

def compute_carry_chain(a_bits: str, b_bits: str, chunk_size: int) -> dict:
    ...

def render_addition_prompt(raw: dict, style: str) -> str:
    ...
```

### `raw_structured_input` must contain

```json
{
  "a_bits": "10110110",
  "b_bits": "01101101",
  "chunks": [
    {
      "chunk_id": 0,
      "a_chunk": "0110",
      "b_chunk": "1101",
      "carry_in": 1,
      "sum_chunk": "0100",
      "carry_out": 1
    }
  ]
}
```

### `intermediate_targets` must contain

```json
{
  "carry_chain": [0, 1, 1, 0],
  "chunk_sums": ["10", "01", "11", "00"]
}
```

### Verifier checks

- exact final sum,
- carry chain consistency,
- chunk sum correctness.

---

## 6.3 `tasks/tree_formula.py`

### Config dataclass

```python
@dataclass
class TreeFormulaConfig:
    num_leaves: int
    tree_depth: int
    branching_factor: int
    gate_set: list[str]
    xor_fraction: float
    balanced: bool
    representation_mode: str
    distractor_subtrees: int
    seed: int
```

### Required functions

```python
def generate_tree_formula_instance(config: TreeFormulaConfig, split: str, difficulty: str, seed: int) -> Example:
    ...

def sample_tree_shape(num_leaves: int, branching_factor: int, balanced: bool, seed: int) -> dict:
    ...

def evaluate_formula_tree(tree: dict) -> tuple[int, dict]:
    ...

def render_formula_prompt(tree: dict, representation_mode: str) -> str:
    ...
```

### `intermediate_targets`

Must include node values for all internal nodes.

### Verifier

Recursive evaluator over the machine-readable tree.

---

## 6.4 `tasks/sparse_certificate.py`

### Config dataclass

```python
@dataclass
class SparseCertConfig:
    num_docs: int
    doc_length: int
    num_relevant_docs: int
    fake_cert_ratio: float
    certificate_type: str
    aggregator_rule: str
    distractor_style: str
    mention_noise: float
    seed: int
```

### Required functions

```python
def generate_sparse_certificate_instance(config: SparseCertConfig, split: str, difficulty: str, seed: int) -> Example:
    ...

def generate_document(cert_type: str, is_valid: bool, is_relevant: bool, length: int, seed: int) -> dict:
    ...

def evaluate_certificate(doc_struct: dict, cert_type: str) -> dict:
    ...

def aggregate_certificates(doc_statuses: list[dict], rule: str) -> dict:
    ...

def render_sparse_certificate_prompt(raw: dict) -> str:
    ...
```

### `intermediate_targets`

```json
{
  "doc_certificate_status": {
    "doc_1": "invalid",
    "doc_2": "valid",
    "doc_3": "absent"
  },
  "valid_doc_ids": [2, 9]
}
```

### Verifier checks

- local certificate validity,
- support set correctness,
- final rule aggregation.

This family should remain language-wrapped but exactly scorable, matching the benchmark design. 

---

## 6.5 `tasks/crossblock_match.py`

### Config dataclass

```python
@dataclass
class CrossBlockMatchConfig:
    num_blocks: int
    block_size: int
    interaction_rule: str
    reveal_matching: bool
    distractor_ratio: float
    seed: int
```

### Required functions

```python
def generate_crossblock_match_instance(config: CrossBlockMatchConfig, split: str, difficulty: str, seed: int) -> Example:
    ...

def sample_hidden_matching(num_blocks: int, seed: int) -> list[tuple[int, int]]:
    ...

def pair_interaction(block_a: dict, block_b: dict, rule: str) -> int:
    ...

def render_crossblock_prompt(raw: dict, reveal_matching: bool) -> str:
    ...
```

### Verifier checks

- matching consistency,
- pairwise rule application,
- final XOR / aggregation.

This is a no-summary negative control and must remain so. 

---

## 6.6 `tasks/global_hash.py`

### Config dataclass

```python
@dataclass
class GlobalHashConfig:
    sequence_length: int
    vocab_size: int
    modulus: int
    A: int
    B: int
    accept_set_size: int
    distractor_style: str
    seed: int
```

### Required functions

```python
def generate_global_hash_instance(config: GlobalHashConfig, split: str, difficulty: str, seed: int) -> Example:
    ...

def compute_global_hash(tokens: list[int], A: int, B: int, modulus: int) -> int:
    ...

def render_global_hash_prompt(raw: dict) -> str:
    ...
```

### Verifier checks

- exact recurrence,
- accept-set membership.

---

## 7. Model contracts

## 7.1 `models/flat_transformer.py`

Implement `FlatTransformerModel(BenchmarkModel)`.

### Required constructor signature

```python
class FlatTransformerModel(BenchmarkModel):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, num_classes: int, max_seq_len: int):
        ...
```

### Required behavior

- consume `input_text` tokenization only,
- predict final answer only by default,
- no explicit use of `oracle_structure` or `intermediate_targets`.

---

## 7.2 `models/flat_aux_transformer.py`

Implement `FlatAuxTransformerModel(BenchmarkModel)`.

### Additional responsibilities

- optionally predict intermediate states,
- auxiliary losses for block parity / carry chain / node values / certificate status.

### Required methods

```python
def forward(self, input_ids, attention_mask=None, targets=None, aux_targets=None) -> dict:
    ...
```

Return dictionary with:
- `logits`
- `loss`
- `aux_losses`
- `aux_outputs`

---

## 7.3 `models/han_oracle.py`

Implement `OracleHANModel(BenchmarkModel)`.

This is the first most important hierarchy baseline.

### Required behavior

- consume `oracle_structure`,
- split example into true local units,
- compute local summaries using task-specific local encoder,
- aggregate with task-specific global aggregator,
- optionally use local verifier.

### Required methods

```python
def build_local_inputs(self, example: Example) -> list[dict]:
    ...

def compute_local_summary(self, local_payload: dict) -> dict:
    ...

def aggregate_summaries(self, summaries: list[dict], example: Example) -> Prediction:
    ...
```

### Important

The oracle model must **not** be allowed to silently access unavailable flat information at aggregation time. It should use only the summaries plus any explicitly allowed structure.

---

## 7.4 `models/han_learned.py`

Implement `LearnedHANModel(BenchmarkModel)`.

### Required internal modules

- `segmenter`
- `local_encoder`
- `summary_bottleneck`
- `aggregator`
- optional `router`

### Required forward signature

```python
def forward(self, batch: dict, targets: dict | None = None) -> dict:
    ...
```

Return:
- final logits,
- optional routing outputs,
- optional local summary outputs,
- optional auxiliary losses.

### Important design rule

Keep this bilevel. Do not attempt full pseudo-recursive coordination in v1.

---

## 8. Metrics contracts

## 8.1 `metrics/accuracy.py`

```python
def compute_accuracy(predictions: list[Prediction], examples: list[Example]) -> dict:
    ...
```

Return at least:
- `accuracy`
- `exact_match`

## 8.2 `metrics/extrapolation.py`

```python
def summarize_extrapolation(results_by_split: dict[str, dict]) -> dict:
    ...
```

Must aggregate:
- IID,
- length extrapolation,
- noise extrapolation,
- structure extrapolation.

## 8.3 `metrics/sensitivity.py`

```python
def compute_perturbation_sensitivity(model: BenchmarkModel, examples: list[Example], task: TaskFamily, perturbation_type: str, num_trials: int, seed: int) -> dict:
    ...
```

Must estimate probability that small perturbations flip the answer.

## 8.4 `metrics/summary_fidelity.py`

```python
def compute_summary_fidelity(predictions: list[Prediction], examples: list[Example]) -> dict:
    ...
```

Examples:
- block parity accuracy,
- carry chain accuracy,
- node value accuracy,
- certificate validity accuracy.

## 8.5 `metrics/budget_metrics.py`

```python
def compute_budget_metrics(trace: BudgetTrace) -> dict:
    ...
```

Must include:
- `R_bill`
- `R_raw`
- `U_raw`
- `duplication_ratio`
- `M_max`
- `M_sum`
- `Q_quadratic_proxy`
- `coordination_overhead`

These metrics follow the active-state / total-cost decomposition emphasized in the HAN memo. 

---

## 9. Training layer

## 9.1 `training/datamodule.py`

```python
def load_examples(path: str) -> list[Example]:
    ...

def build_dataloaders(train_examples: list[Example], val_examples: list[Example], tokenizer, batch_size: int, shuffle: bool = True):
    ...
```

## 9.2 `training/collate.py`

```python
def collate_examples(examples: list[Example], tokenizer, max_length: int) -> dict:
    ...
```

Must preserve:
- original example IDs,
- intermediate targets if needed,
- oracle structure for HAN models.

## 9.3 `training/losses.py`

```python
def compute_main_loss(outputs: dict, targets: dict) -> Any:
    ...

def compute_aux_loss(outputs: dict, aux_targets: dict, weights: dict[str, float]) -> Any:
    ...
```

## 9.4 `training/trainer.py`

```python
class Trainer:
    def __init__(self, model: BenchmarkModel, optimizer, scheduler, device: str):
        ...

    def fit(self, train_loader, val_loader, config: dict) -> dict:
        ...

    def evaluate(self, loader, config: dict) -> dict:
        ...
```

---

## 10. CLI scripts

## 10.1 `scripts/generate_dataset.py`

CLI:

```bash
python scripts/generate_dataset.py --task tree_parity --config configs/tree_parity.yaml --output data/processed/tree_parity/
```

Must:
- load task config,
- instantiate registered task,
- generate full split bundle,
- save JSONL files by split.

## 10.2 `scripts/train_model.py`

CLI:

```bash
python scripts/train_model.py --task tree_parity --model flat --task-config configs/tree_parity.yaml --train-config configs/training/flat.yaml --data-dir data/processed/tree_parity/ --output-dir results/tree_parity/flat/
```

## 10.3 `scripts/evaluate_model.py`

CLI:

```bash
python scripts/evaluate_model.py --task tree_parity --model flat --checkpoint results/tree_parity/flat/best.pt --data-dir data/processed/tree_parity/ --output-dir results/tree_parity/flat_eval/
```

## 10.4 `scripts/run_experiment.py`

This should chain generation, training, evaluation, and plotting for one `(task, model)` pair.

## 10.5 `scripts/run_mvp.sh`

This should run all three MVP tasks across all four required baselines.

---

## 11. Config schemas

## 11.1 Task config example: `configs/tree_parity.yaml`

```yaml
name: tree_parity
seed: 123
splits:
  train_size: 5000
  val_size: 1000
  test_iid_size: 1000
  test_length_size: 1000
  test_noise_size: 1000
  test_structure_size: 1000
train_range:
  num_blocks: [4, 8]
  block_size: [8, 16]
  distractor_ratio: [0.1, 0.3]
  tree_depth: [1, 2]
test_length_range:
  num_blocks: [16, 32]
  block_size: [32, 64]
  distractor_ratio: [0.1, 0.3]
  tree_depth: [3, 4]
rendering:
  relevant_marker_mode: explicit
  output_mode: bit
```

## 11.2 Training config example: `configs/training/han_oracle.yaml`

```yaml
model_name: han_oracle
batch_size: 32
num_epochs: 20
learning_rate: 0.0003
weight_decay: 0.01
device: cuda
max_seq_len: 1024
aux_loss_weights:
  block_parity: 1.0
  verifier_trace: 0.2
budget_tracking: true
```

---

## 12. Per-file TODO order for Claude Code

### Step 1: core infra

Implement first:
- `types.py`
- `task_base.py`
- `verifier_base.py`
- `model_base.py`
- `registry.py`
- `io_utils.py`
- `seed.py`

### Step 2: MVP generators + verifiers

Implement next:
- `tasks/tree_parity.py`
- `tasks/segmented_addition.py`
- `tasks/crossblock_match.py`
- corresponding verifier files
- tests for each generator/verifier

### Step 3: flat baselines

Implement:
- `models/flat_transformer.py`
- `models/flat_aux_transformer.py`
- trainer stack
- evaluation stack

### Step 4: oracle hierarchy

Implement:
- `models/han_oracle.py`
- task-specific local-summary extraction
- summary-fidelity metrics

### Step 5: learned hierarchy

Implement:
- `models/han_learned.py`
- `modules/segmenter.py`
- `modules/summary_bottleneck.py`
- `modules/aggregator.py`

### Step 6: plotting and result tables

Implement:
- `plot_accuracy_vs_length.py`
- `plot_accuracy_vs_noise.py`
- `plot_sample_efficiency.py`
- `plot_budget_frontier.py`

### Step 7: second-wave tasks

Implement:
- `tree_formula`
- `sparse_certificate`
- `global_hash`

---

## 13. Minimum unit tests required before moving on

Before leaving MVP phase, ensure all of the following pass:

1. dataset generation is deterministic for fixed seeds,
2. every example verifies against its own target,
3. every task supports all 4 split types,
4. oracle structures serialize and deserialize cleanly,
5. verifiers reject at least a basic set of corrupted summaries,
6. flat model can overfit a tiny toy set,
7. oracle-HAN can overfit a tiny toy set,
8. evaluation scripts produce a valid metrics JSON,
9. plotting scripts run on dummy results.

---

## 14. Do-not-do list

Claude Code should not:

- generalize the claim into “hierarchy is better,”
- skip negative controls,
- replace exact local summaries with only fuzzy embeddings,
- start with full pseudo-recursive coordination,
- collapse theory and benchmark into one vague README,
- optimize learned-HAN before the oracle pipeline is correct.

Those are explicit project constraints from the roadmap and theorem plan. 

---

## 15. Short paste-ready instruction block

```text
Please implement the repo exactly in the staged order described in HAN_Benchmark_File_by_File_Spec.md.

Constraints:
- Start with the MVP only: tree_parity, segmented_addition, crossblock_match.
- Implement generators and exact verifiers before models.
- Implement flat and oracle-HAN before learned-HAN.
- Keep task JSON schema consistent across all tasks.
- Keep the benchmark claim narrow: hierarchy should help on summary-compatible tasks and should not automatically help on no-summary controls.
- Do not introduce pseudo-recursive multilevel HAN in this repo version.
- Make everything deterministic and testable.
```

---

## 16. Recommended companion files

Use this file together with:

- `HAN_Benchmark_Implementation_Brief.md`
- `HAN_Separation_Benchmark_Roadmap.md`
- `HAN_Bilevel_First_Theorem_Plan.md`
- `Project Repo.txt`


