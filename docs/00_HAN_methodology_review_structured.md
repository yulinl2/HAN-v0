# HAN vs. Related Hierarchical / Multi-Agent Methodologies

**Scope.** This note restructures the comparison using the paper list in `Key references.txt` and the current HAN theory line centered on **conditional sparsifiability**, **sufficient/verifiable summaries**, and **active-state reduction**.

---

## 1. Executive Summary

The main comparison is **not** “HAN vs. other hierarchical methods” in the generic sense.

The sharper distinction is this:

- many existing methods are **compiled hierarchies** or **hierarchical planning systems**;
- the current HAN target is a **test-time coordination regime** that tries to reduce the amount of information that must remain **jointly active** by routing computation through **small, sufficient, verifiable intermediate summaries**.

So the most important question is not whether a method is hierarchical, but:

> **Where does the hierarchy live, and what does it buy?**

In particular:

- **Base-model hierarchies** mostly organize **parameters, layers, or sparse attention**.
- **Hierarchical LLM-agent methods** mostly organize **plans, subgoals, and execution flow**.
- **General multi-agent theory** studies **communication, coordination, and tradeoffs**.
- **HAN**, as currently defined, aims at the intersection of these traditions but adds one missing principle:
  - hierarchy should be justified by the existence of **task-aligned summaries** that are
    1. **sufficient**,
    2. **locally verifiable**, and
    3. able to reduce **active-state burden**.

---

## 2. The HAN Lens for Comparison

Under the current theory memo / roadmap, HAN is best understood through four questions:

### 2.1 Where does the hierarchy live?

- **Weights / experts**
- **Attention structure**
- **Plans / subgoals**
- **Runtime state / memory / verification flow**

### 2.2 What is the intermediate object?

- hidden representation
- expert selection
- retrieved chunk embedding
- subgoal / milestone
- local certificate / exact state / verifiable summary

### 2.3 Does the method preserve revisitable local detail?

This matters because HAN is not trying to compress everything once and for all into one opaque state.
It is trying to **preserve exact detail locally**, while only moving smaller summaries across scales.

### 2.4 Is the method explicitly trying to reduce active-state burden?

A method may be hierarchical without targeting the quantity that HAN cares about most:

- how much information must stay **jointly active**,
- how much coordination overhead is paid,
- and whether hard dependence can be shifted from **raw-input space** to **summary space**.

---

## 3. Base Models (Hierarchical)

## 3.1 HILO
**Paper:** *Rank Also Matters: Hierarchical Configuration for Mixture of Adapter Experts in LLM Fine-Tuning*

### What it is
HILO is a PEFT / MoE-style method that hierarchically allocates both the **number of adapter experts** and their **rank** across layers, aiming for better accuracy under a trainable-parameter budget.

### What kind of hierarchy it uses
- hierarchy in **adapter-expert configuration across layers**
- still fundamentally a **compiled train-time model**

### Relation to HAN
**Weakly related.**

HILO shows that non-uniform structure across layers matters, but it does **not** instantiate:

- explicit task-time decomposition,
- local verifiers,
- persistent revisitable local caches,
- or dynamic routing over explicit local states.

### Best interpretation for HAN work
Treat HILO as a **compiled-hierarchy baseline** showing that “hierarchy” can live in the parameter space, but not as a direct realization of HAN.

---

## 3.2 Hierarchical Sparse Attention for Length Generalization
**Paper:** *Understanding and Improving Length Generalization in Hierarchical Sparse Attention Models*

### What it is
This paper studies chunk-based hierarchical sparse attention for long-context modeling and identifies three key ingredients for strong length extrapolation:

- expressive chunk encoding,
- bypassing residual paths,
- enforced selection sparsity.

It reports strong training-free extrapolation to extreme lengths.

### What kind of hierarchy it uses
- hierarchy in **attention / retrieval architecture**
- chunk-level summaries used for sparse long-context access

### Relation to HAN
**Much closer than HILO.**

This paper is near HAN on the **problem diagnosis** side:

- long context,
- length extrapolation,
- sparse access instead of full dense attention.

But it is still different from HAN in a key way:

- the chunk representations are primarily **learned retrieval states**, not necessarily **task-aligned, locally verifiable summaries**.

### Best interpretation for HAN work
This is one of the strongest **same-problem architectural neighbors** to HAN.
If you compare HAN to long-context compiled architectures, this should be near the top of the list.

---

## 3.3 HoE
**Paper:** *Multi-Objective Large Language Model Alignment with Hierarchical Experts*

### What it is
HoE is a hierarchical MoE-style framework for **multi-objective alignment** across user preferences and Pareto tradeoffs.
It combines LoRA experts, router experts, and preference routing.

### What kind of hierarchy it uses
- hierarchy in **preference-conditioned alignment and routing**
- not primarily a reasoning-organization or context-management method

### Relation to HAN
**Only loosely related.**

HoE is hierarchical, but it addresses a different problem:

- balancing preferences and objectives,
- not conditional sparsification of reasoning state.

### Best interpretation for HAN work
Useful as evidence that hierarchy can be deployed in other parts of the stack, but not a close conceptual rival to HAN.

---

## 4. Hierarchical LLM Agents

## 4.1 GoalAct
**Paper:** *Enhancing LLM-Based Agents via Global Planning and Hierarchical Execution*

### What it is
GoalAct adds:

- a continuously updated **global plan**,
- and **hierarchical execution** through high-level skills such as search, coding, writing, etc.

### What kind of hierarchy it uses
- hierarchy in **planning and execution flow**
- decomposes tasks into skill-level action structure

### Relation to HAN
**Closer than the base-model papers.**

GoalAct is a true **test-time hierarchy**, which makes it much more relevant than compiled PEFT/MoE methods.

But the central object is still different:

- GoalAct mainly improves **planning stability and action organization**;
- HAN, as currently framed, is trying to reduce **jointly active burden** via the right **verifiable intermediate summaries**.

### Best interpretation for HAN work
A strong **workflow neighbor**, but not yet the same theory object.

---

## 4.2 HiPlan
**Paper:** *HiPlan: Hierarchical Planning for LLM-Based Agents with Adaptive Global-Local Guidance*

### What it is
HiPlan combines:

- milestone-level global guidance,
- step-wise local hints,
- and an offline milestone library built from demonstrations.

### What kind of hierarchy it uses
- hierarchy in **global-local decision guidance**
- offline experience reuse + online adaptive planning

### Relation to HAN
**Very relevant on the control-flow side.**

HiPlan is one of the closest papers in terms of **top-down / local correction structure**.

Still, the gap remains:

- its intermediate objects are **milestones / hints**, not explicit **sufficient + verifiable summaries**;
- the theory target is still task success, not active-state or summary-compatibility analysis.

### Best interpretation for HAN work
One of the best **agentic hierarchy baselines** if HAN is implemented as a hierarchical controller.

---

## 4.3 Pensieve / StateLM
**Paper:** *The Pensieve Paradigm: Stateful Language Models Mastering Their Own Context*

### What it is
Pensieve introduces **StateLM**, a model with an internal reasoning loop and memory tools such as:

- context pruning,
- document indexing,
- note-taking,
- dynamic context engineering.

### What kind of hierarchy it uses
- hierarchy in **state and memory management**
- test-time control over what remains in active context

### Relation to HAN
**Closest paper on the long-context diagnosis side.**

Pensieve is the strongest neighbor to HAN’s claim that the bottleneck is not just intrinsic hardness, but the cost of keeping too much information jointly active.

The main remaining gap is:

- Pensieve is still closer to a **stateful single-model loop with memory tools**;
- HAN aims more explicitly at a **network of local states, cross-scale summaries, verifiers, and routing decisions**.

### Best interpretation for HAN work
Probably the **closest external same-problem neighbor** in your current list.

---

## 4.4 EPO
**Paper:** *EPO: Hierarchical LLM Agents with Environment Preference Optimization*

### What it is
EPO builds a hierarchical agent framework with:

- separate LLMs for subgoal prediction and low-level action generation,
- plus environment-derived preference optimization signals.

### What kind of hierarchy it uses
- hierarchy in **subgoal prediction vs low-level execution**
- training driven by environment feedback

### Relation to HAN
**Moderately close.**

EPO is hierarchical and agentic, and it introduces environmental feedback that is adjacent to bounded verification.

But its primary emphasis is still:

- learning from preference-like environment signals,
- not explicit summary sufficiency or active-state minimization.

### Best interpretation for HAN work
A relevant **agentic-hierarchy comparison point**, but not the closest conceptual match.

---

## 5. Multi-Agent (General)

## 5.1 MAS Outlook
**Paper:** *An Outlook on the Opportunities and Challenges of Multi-Agent AI Systems*

### What it is
A broad conceptual paper asking:

- when MAS genuinely outperform single-agent systems,
- what safety risks arise,
- and how to evaluate them.

### Relation to HAN
**Philosophically aligned.**

This paper is useful because HAN is also trying to avoid a weak claim like:

> “multi-agent / hierarchy is just better.”

Your roadmap similarly insists on:

- positive cases,
- negative controls,
- and structure-sensitive gains rather than universal superiority.

### Best interpretation for HAN work
Use this as **meta-framing support**, not as a direct algorithmic neighbor.

---

## 5.2 Survey of MADRL with Communication
**Paper:** *A Survey of Multi-Agent Deep Reinforcement Learning with Communication*

### What it is
A broad survey organizing the communication design space in multi-agent RL.

### Relation to HAN
Useful for communication taxonomy, message types, communication constraints, and coordination patterns.

But it is still mostly about:

- RL coordination with communication,
- not long-context reasoning via sufficient/verifiable summaries.

### Best interpretation for HAN work
Useful **background vocabulary and design-space context**, but not a close conceptual benchmark for HAN.

---

## 6. Theory Papers Most Relevant to HAN

## 6.1 Hahn & Rofin
**Paper:** *Why Are Sensitive Functions Hard for Transformers?*

### Main value for HAN
This paper gives a key explanation for why flat Transformers struggle with highly sensitive functions:

- high-sensitivity solutions are isolated in parameter space,
- sharp minima arise,
- low-sensitivity bias appears in learning and generalization.

### Why it matters here
HAN’s theoretical opportunity is **not** that hierarchy magically solves sensitivity.

It is that, on the right task families, hierarchy may move dependence from:

- **raw-input sensitivity**
- to **summary-space sensitivity**.

This paper is central to motivating that move.

---

## 6.2 Li, Liu, Zhou, Ma
**Paper:** *Chain of Thought Empowers Transformers to Solve Inherently Serial Problems*

### Main value for HAN
This paper explains why CoT helps:

- CoT creates an effective workspace,
- enabling serial computation that shallow Transformers otherwise lack.

### Why it matters here
This is the theory bridge for tasks where the correct intermediate object is a **compact exact state**, not just a semantic summary.

That is exactly the logic behind:

- segmented addition,
- state propagation,
- and other serial-state benchmark families in your HAN roadmap.

---

## 6.3 Kim & Suzuki
**Paper:** *Transformers Provably Solve Parity Efficiently with Chain of Thought*

### Main value for HAN
This gives a clean positive example where the right intermediate structure makes a classically hard target far easier.

### Why it matters here
Parity is one of the cleanest examples of a function that is:

- globally sensitive in raw space,
- but still admits an exact compositional summary algebra.

That is why parity-like tasks are such natural HAN benchmark families.

---

## 6.4 Rizvi-Martel et al.
**Paper:** *Benefits and Limitations of Communication in Multi-Agent Reasoning*

### Main value for HAN
This is probably the best external **theory scaffold** for HAN in the list.

It studies:

- when communication helps,
- agent-count / bandwidth tradeoffs,
- exact solvability vs constrained communication,
- and synthetic long-context reasoning regimes.

### Why it matters here
HAN needs exactly this sort of analysis, but with one added layer:

- not just communication,
- but communication over the **right summaries**, with local verifiability and explicit overhead accounting.

---

## 7. Where the Compared Methods Sit Relative to HAN

## 7.1 Closest to HAN’s long-context diagnosis
1. **Pensieve / StateLM**
2. **Hierarchical sparse attention for length generalization**

These are nearest to the claim that the real bottleneck is managing context and active state.

## 7.2 Closest to HAN’s control-flow structure
1. **HiPlan**
2. **GoalAct**
3. **EPO**

These are nearest in terms of top-down planning and hierarchical execution flow.

## 7.3 Closest to HAN’s theorem needs
1. **Rizvi-Martel et al.**
2. **Hahn & Rofin**
3. **Li et al. / Kim & Suzuki**

These are nearest to the kind of separation or limitation statements HAN wants to formalize.

## 7.4 Farthest from HAN’s central object, despite being hierarchical
1. **HILO**
2. **HoE**

These are genuinely hierarchical, but mostly in capacity allocation / alignment rather than runtime reasoning structure.

---

## 8. Clean One-Line Distinctions

### HILO / HoE
**Hierarchy in parameters.**

### Hierarchical sparse attention
**Hierarchy in attention / retrieval structure.**

### GoalAct / HiPlan / EPO
**Hierarchy in planning and execution.**

### Pensieve
**Hierarchy in stateful context management.**

### General MAS / MADRL communication
**Hierarchy in coordination and communication theory.**

### HAN (current target)
**Hierarchy in test-time multiscale reasoning over sufficient, verifiable summaries that reduce active-state burden.**

---

## 9. Final Verdict

The most important conclusion is this:

> **HAN is not mainly competing with one paper here.**
> It sits at the intersection of:
> - long-context architecture work,
> - hierarchical agent work,
> - and multi-agent communication theory.

What HAN adds, in its current sharper form, is the claim that hierarchy should be justified by **summary compatibility**:

- the task admits the right local summary type,
- the summary is sufficient,
- the summary is verifiable,
- and using it truly reduces jointly active burden.

That is why your benchmark logic is strong:

- **positive cases** where such summaries exist,
- **negative controls** where they do not,
- and metrics that go beyond IID success into extrapolation, distractor robustness, and resource burden.

Under that lens, many existing hierarchical methods become useful neighbors—but not substitutes for the HAN thesis.

---

## 10. Suggested Use in Writing

If you later turn this into a related-work section, the clean structure is:

1. **Compiled / train-time hierarchies**
   - HILO, HoE, hierarchical sparse attention
2. **Hierarchical agent execution frameworks**
   - GoalAct, HiPlan, EPO, Pensieve
3. **General multi-agent communication and theory**
   - MAS outlook, MADRL communication survey, Rizvi-Martel et al.
4. **Theory papers motivating HAN’s specific claim**
   - Hahn & Rofin
   - Li et al.
   - Kim & Suzuki

That keeps the comparison structured and prevents “everything hierarchical” from collapsing into one bucket.
