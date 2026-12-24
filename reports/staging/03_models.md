## 3. Models and Methodologies

The benchmark compares four models arranged along two axes: flat versus hierarchical architecture, and oracle versus learned segmentation. Together they let us isolate exactly which ingredient — supervision signal, architectural bottleneck, or learned routing — drives performance on compositional tasks.

### 3.1 Flat Transformer (baseline)

**What it does.** A standard encoder-only transformer that treats the entire input as a single flat token sequence. A learnable CLS token is prepended; after encoding, its hidden state is passed through a classification head to produce the final prediction.

**Architecture flow.**
`Tokens -> Embedding + Sinusoidal PE -> Transformer Encoder (2 layers, 4 heads, d=64, ff=256) -> CLS pooling -> LayerNorm + MLP -> Logits`

**Scientific role.** This is the null-hypothesis model. It establishes a lower bound on positive-case tasks (where hierarchy should help) and a reference ceiling on negative-control tasks (where the hierarchical bottleneck should hurt). All HAN improvements are measured relative to this baseline at matched parameter count.

**Relation to ideal HAN.** The Flat Transformer has no hierarchical structure whatsoever — no levels, no segmentation, no summary bottleneck. It represents the maximally "un-HAN" endpoint.

### 3.2 Flat Transformer with Intermediate Supervision (Flat+Aux)

**What it does.** The same flat transformer, augmented with a bank of eight learnable query vectors that attend over the encoder's hidden states via cross-attention. Each query is trained to predict an intermediate target (block parity, carry bit, subtree value, etc.) with an auxiliary loss weighted at 0.5.

**Architecture flow.**
`Tokens -> Shared Flat Encoder (same config) -> Hidden States -> { CLS -> Main Loss ; 8 Query Slots + Cross-Attention -> Aux MLP -> Intermediate Loss }`

**Scientific role.** This model asks: *is the HAN advantage merely about the training signal?* If intermediate supervision alone closes the gap with Oracle-HTN, then the architectural constraint is unnecessary — the model just needed to know the decomposition targets. If a gap remains, the architecture itself is doing real work.

**Relation to ideal HAN.** Flat+Aux borrows one idea from HAN — that intermediate representations should be meaningful — but enforces none of the structural constraints. There is no information bottleneck, no local processing, and attention can still "cheat" by spreading intermediate information across all positions.

### 3.3 Oracle Hierarchical Transformer Network (Oracle-HTN)

**What it does.** A two-level hierarchical model that receives ground-truth segment boundaries. A shared local agent (small transformer) independently processes each segment, mean-pools its hidden states into a fixed-size summary vector, and predicts a local auxiliary target. A global aggregator transformer then reads the ordered sequence of summaries to make the final classification.

**Architecture flow.**
`(batch, num_segments, seg_len) -> LocalAgent (d=64, 2 layers) -> Mean Pool + Project (dim=32) -> Summaries -> GlobalAggregator (d=64, 2 layers) -> Mean Pool + MLP -> Logits`

**Scientific role.** Oracle-HTN is the upper-bound hierarchical model. Because it receives perfect segmentation, it isolates the value of the architectural inductive bias — local processing plus summary aggregation — from the difficulty of learning to segment. The comparison Oracle-HTN versus Flat measures whether hierarchy helps; Oracle-HTN versus Learned-HTN measures the cost of learning to route.

**Relation to ideal HAN.** Oracle-HTN implements the simplest bilevel case of HAN: one local level and one global level, with a strict information bottleneck at the summary. It omits top-down refinement, lateral coordination between segments, and pseudo-recursive re-entry. On negative-control tasks, the summary bottleneck should cause measurable information loss, confirming that the bottleneck is real and not vacuous.

### 3.4 Learned Hierarchical Transformer Network (Learned-HTN)

**What it does.** The most realistic model in the benchmark. Rather than receiving oracle boundaries, it discovers segmentation, summarisation, and aggregation entirely from data. A segmenter transformer reads the full input and produces a soft token-to-segment assignment matrix via Gumbel-softmax routing (up to 8 segments). Segment summaries are computed as probability-weighted pools of hidden states, projected to the same 32-dimensional summary space. The same global aggregator architecture from Oracle-HTN then produces the final prediction.

**Architecture flow.**
`Tokens -> LearnedSegmenter (Gumbel-softmax, max 8 segments) -> Soft Assignment Weights x Hidden States -> Weighted Pool + MLP -> Summaries -> GlobalAggregator -> Logits`

**Scientific role.** This is the critical test of whether hierarchical inductive bias is learnable end-to-end. If Learned-HTN approaches Oracle-HTN, the routing problem is tractable and the full HAN pipeline can work without hand-designed decomposition. A large gap quantifies the difficulty of learning to segment from task supervision alone.

**Relation to ideal HAN.** Like Oracle-HTN, Learned-HTN implements only the bilevel case, but adds the crucial challenge of autonomous boundary discovery. In a full HAN, segmentation would be refined through top-down feedback and re-entry; here it must be solved in a single feedforward pass, making any performance gap a lower bound on the benefit that richer HAN mechanisms could provide.
