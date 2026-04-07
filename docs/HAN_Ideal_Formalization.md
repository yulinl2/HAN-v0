# HAN Ideal Formalization
## A Multilevel, Pseudo-Recursive Coordination View

**Status.**  
This note is the **ideal-version track** of the current HAN formalization effort. It is meant to sit alongside the **bilevel-first** theorem plan, not replace it. The bilevel setting remains the clean first proof track. This document tries to state what the **full picture** should look like, in case key mathematical insights only become visible once we model multilevel summaries, top-down refinement, lateral coordination, and pseudo-recursive re-entry.

---

## 1. Why this note exists

The bilevel setting already captures an important mechanism:

\[
f(x)=A\big(s_1(x_{B_1}),\dots,s_m(x_{B_m})\big).
\]

That is the clean first spine. But it does **not** yet capture:

- multilevel summary chains,
- top-down refinement,
- lateral coordination,
- asynchronous updates,
- pseudo-recursive re-entry,
- or the fact that exact local detail may be preserved even when only summaries cross scales.

So the right full-picture object is not just a one-shot factorization. It is a **multiscale state system**.

---

## 2. Core stance

The intended claim is still narrow:

> Hierarchical architectures should not be treated as universally better than flat models.  
> The relevant question is when a hard dependence on raw input can be reorganized into computation over smaller, sufficient, verifiable, multiscale intermediate states.

In this framing, HAN is not “more memory” in a vague sense. It is a way of reducing the amount of information that must remain **jointly active** and **globally interactable** during reasoning.

So the key transition is:

- from **raw-input sensitivity**
- to **summary-space sensitivity**.

The full multilevel version refines that further:

- from **raw-input sensitivity**
- to **interface-state sensitivity under a hierarchy of partial hypotheses**.

---

## 3. The right object: a multilevel state system

Let \(T\) be a rooted tree or DAG over the problem, with levels

\[
\ell = 0,1,\dots,L.
\]

Interpretation:

- \(\ell=0\): finest local regions,
- \(\ell=L\): coarsest global level.

Each node \(v\) corresponds to a region \(R_v\) of the problem.

Instead of assigning each node only a single summary, assign it a **working state** at round \(r\):

\[
\xi_v^{(r)}=
\big(
\omega_v,\;
z_v^{(r)},\;
h_v^{(r)},\;
b_v^{(r)},\;
q_v^{(r)}
\big).
\]

Where:

- \(\omega_v\): exact local cache, preserving fine detail,
- \(z_v^{(r)}\): upward summary currently exposed across scales,
- \(h_v^{(r)}\): top-down hypothesis / coarse frame,
- \(b_v^{(r)}\): boundary/interface state, unresolved obligations or constraints,
- \(q_v^{(r)}\): quality/confidence/budget state.

This already captures one thing the bilevel version misses:

> the summary is **not** the whole local state.

Exact detail may remain stored locally in \(\omega_v\), while only selected structure crosses levels through \(z_v^{(r)}\).

---

## 4. HAN execution is repeated multilevel coordination

Define four operator families:

\[
U_\ell \quad \text{(upward summarization)},
\]

\[
D_\ell \quad \text{(downward refinement / hypothesis dispatch)},
\]

\[
M_\ell \quad \text{(lateral coordination / sibling interaction)},
\]

\[
F_\ell \quad \text{(local state update)}.
\]

Then the node update at round \(r\) is modeled as follows.

### 4.1 Local update

\[
\xi_v^{(r+1)}
=
F_{\ell(v)}
\Big(
\omega_v,\;
h_v^{(r)},\;
\{\,\xi_u^{(r)} : u\in \mathrm{ch}(v)\,\},\;
\{\,m_{u\to v}^{(r)}\,\},\;
C
\Big).
\]

### 4.2 Upward message

\[
u_{v\to p(v)}^{(r+1)} = U_{\ell(v)}\!\big(\xi_v^{(r+1)}\big).
\]

### 4.3 Lateral message

\[
m_{u\to v}^{(r+1)}
=
M_{\ell(v)}
\big(
\xi_u^{(r+1)},\xi_v^{(r+1)}
\big).
\]

### 4.4 Downward refinement

\[
h_{c}^{(r+1)}
=
D_{\ell(v)}
\Big(
\xi_v^{(r+1)},\;
\{\,\xi_{u}^{(r+1)}:u\in \mathrm{sib}(c)\,\},\;
b_v^{(r+1)},\;
C
\Big),
\qquad c\in \mathrm{ch}(v).
\]

At the global level, this defines a multiround execution:

\[
\Xi^{(r+1)} = \mathcal H(\Xi^{(r)},X,C;\sigma^{(r)}),
\]

where \(\sigma^{(r)}\) is the schedule of which nodes update at round \(r\).

---

## 5. What “pseudo-recursive” means

HAN is not pure recursion in the strict programming-language sense. It is **pseudo-recursive** in the more relevant scientific sense:

- the same kind of message-passing logic repeats across levels,
- updates may be asynchronous,
- execution may be interrupted,
- coarse hypotheses can trigger fine-level re-entry,
- sibling conflicts can force revision,
- and not every step is a clean tree-style upward pass.

So the intended repeated flow is:

\[
\text{local draft} \;\to\; \text{local convergence} \;\to\; \text{upward summary} \;\to\; \text{lateral coordination} \;\to\; \text{downward adjustment} \;\to\; \text{repeat}.
\]

This is the real full-picture generalization of the bilevel mechanism.

---

## 6. Interface-sufficient summaries

The bilevel notion of sufficiency says:

\[
P(Y\mid X,C)=P(Y\mid Z,C).
\]

That is too coarse for the ideal version.

At node \(v\), the summary should be sufficient **relative to its role in the hierarchy**.

Let \(X_{R_v}\) denote the local region of node \(v\), and \(X_{\neg R_v}\) everything outside it.

We say \(z_v\) is **interface-sufficient** if

\[
P\!\left(
Y \mid X_{R_v}, X_{\neg R_v}, h_v, C
\right)
=
P\!\left(
Y \mid z_v, X_{\neg R_v}, h_v, C
\right).
\]

Interpretation:

- the subtree may retain exact local detail internally,
- but for communication with the rest of the system, its task-relevant effect is mediated by \(z_v\) under the current coarse frame \(h_v\).

A more refined boundary-aware version is:

\[
P\!\left(
Y \mid X_{R_v}, X_{\neg R_v}, h_v, b_v, C
\right)
=
P\!\left(
Y \mid z_v, X_{\neg R_v}, h_v, b_v, C
\right).
\]

This is closer to what the full system actually needs.

---

## 7. Conditional local verifiability

In the simple version, a summary is locally verifiable if a local checker can validate it.

In the ideal version, verification must also be conditional on the node’s current task, interface obligations, and hypothesis frame.

Define a verifier

\[
V_v(X_{R_v}, h_v, b_v, z_v)\in\{0,1\}.
\]

Ideally:

\[
V_v(X_{R_v}, h_v, b_v, z_v)=1
\iff
z_v = s_v(X_{R_v}; h_v,b_v,C).
\]

Approximate version:

- high acceptance on correct summaries,
- low acceptance on incorrect summaries.

This matters because correctness of a summary may depend on:

- what is being asked from above,
- what sibling conflicts already exist,
- what interface obligations remain open.

So local verification is not merely input-based; it is **interface-contract-based**.

---

## 8. Closed summary types and summary algebra

A summary type is useful only if it is compatible with the task’s composition law.

We say a summary type is **closed under composition** for a task family if local summaries can be aggregated upward without losing the information required for later stages.

Examples:

- parity  \(\to\) local parity bit,
- addition  \(\to\) carry / partial state,
- theorem-like structured reasoning  \(\to\) lemma / constraint cache,
- retrieval reasoning  \(\to\) verified evidence set.

A hierarchy helps only when the summary type is not merely compact, but **task-aligned**.

This is why the slogan is:

> HAN’s advantage is not “it is hierarchical.”  
> HAN’s advantage is that it can use the **right summary type**.

---

## 9. Pseudo-recursive summary compatibility

We now define the full favorable regime.

A task family is **pseudo-recursively summary-compatible** if there exists:

1. a multilevel decomposition \(T_n\),
2. node-local exact caches \(\omega_v\),
3. interface-sufficient summaries \(z_v\),
4. local verifiers \(V_v\),
5. repeated upward/lateral/downward operators \((U,D,M,F)\),
6. a schedule \(\sigma\),
7. and a bounded number of refinement rounds \(R(n)\),

such that the final answer is computed from the stabilized root state:

\[
Y = G(\xi_{\mathrm{root}}^{(R)}).
\]

This is the full-picture replacement for the static bilevel formula.

The bilevel case is recovered as a strict special case by setting:

- \(L=1\),
- \(R=1\),
- no lateral coordination,
- no downward re-entry,
- trivial \(h_v\) and \(b_v\),
- and no distinction between local cache and outward summary.

So the clean bilevel model remains valid — it is just a shallow special case of this broader structure.

---

## 10. Conditional neighborhood collapse

The strongest full-picture mathematical intuition is not just “summary exists,” but:

> after conditioning on the right multiscale summaries, the unresolved dependency graph collapses.

A node- and round-dependent version of this idea is:

\[
N_v^{(r)}
=
\Big\{
u :
I\big(
Y;\, X_{R_u}
\mid
X_{R_v},\, h_v^{(r)},\, z_v^{(r)},\, b_v^{(r)},\, C
\big)
>\tau_{\ell(v)}
\Big\}.
\]

Interpretation:

After the current hypothesis and current summary are in place, which other regions still matter enough to remain coupled to this node’s unresolved work?

Then define the total conditional interaction burden:

\[
\mathcal C_{\mathrm{HAN}}(x)
=
\sum_{r=1}^{R}
\sum_{v}
\Big(
|N_v^{(r)}|
+
\mathrm{verif}(v,r)
+
\mathrm{coord}(v,r)
+
\mathrm{reentry}(v,r)
\Big).
\]

This is the kind of quantity that the full model can see and the bilevel model largely cannot.

It captures:

- multilevel summary structure,
- repeated refinement,
- local verification cost,
- lateral coordination cost,
- re-entry cost,
- and the shrinking of the active dependency graph.

---

## 11. Ideal theorem target

The north-star theorem is not:

\[
\text{“HAN is always } O(n\operatorname{polylog}n)\text{.”}
\]

The better target is conditional.

### Ideal theorem target (informal)

Suppose a task family admits a pseudo-recursive hierarchical coordination scheme such that:

1. decisive low-level detail is preserved locally,
2. upward summaries are interface-sufficient,
3. summaries are locally verifiable,
4. conditional neighborhoods collapse rapidly after a small number of multiscale rounds,
5. refinement / re-entry remains bounded,
6. and the cost of constructing and revising summaries is not itself overwhelming.

Then a HAN-style architecture can reduce architecture-induced overhead relative to flat dense processing by keeping most exact reasoning local and transmitting only a small verified interface state across scales.

In favorable regimes, this yields a realized cost picture of the form

\[
T_{\mathrm{HAN}}(x)
=
T_{\mathrm{read}}(x)
+
T_{\mathrm{coord}}(x)
+
T_{\mathrm{solve}}(x),
\]

with

\[
T_{\mathrm{coord}}(x)\approx \mathcal C_{\mathrm{HAN}}(x),
\]

and the aspirational regime is

\[
T_{\mathrm{HAN}}(x)
\approx
T_{\mathrm{near-linear\ read}}
+
T_{\mathrm{sparse\ coord}}
+
T_{\mathrm{near-intrinsic\ solve}}.
\]

That is the ideal full-picture version of the claim.

---

## 12. What this ideal version reveals that the bilevel version misses

The full picture makes at least three things visible that the bilevel setting hides.

### 12.1 Hypothesis-dependent relevance
Relevance is not fixed once and for all. A coarse hypothesis may reveal which low-level details matter.

So summaries must sometimes be **re-openable**, not one-shot compressions.

### 12.2 Lateral coordination
Sometimes the main issue is not parent-child composition, but sibling conflict, competition, exclusion, or consistency.

This cannot be seen in a purely vertical two-level model.

### 12.3 Re-entry and revision
A good hierarchy may need to go back down after an upward pass and ask:

- recompute this region under the new coarse frame,
- revisit this boundary state,
- re-open these conflicting summaries,
- or refine only the still-uncertain branches.

This is exactly the pseudo-recursive phenomenon.

---

## 13. Relation to sensitive functions

The right full-picture conclusion is not:

> HAN is good for all sensitive functions.

The better statement is:

> HAN is structurally aligned with sensitive tasks whose raw dependence can be mediated through a multilevel, verifiable, re-entrant state system.

So the favorable class is not just “summary-compatible,” but more specifically:

> **pseudo-recursively summary-compatible sensitive tasks**.

That is the strongest and most precise version of the intuition.

---

## 14. Short version

If this note needs to be compressed into one paragraph, use:

> A full HAN should be modeled not as a one-shot hierarchy of summaries, but as a multilevel state system with local exact caches, interface-sufficient summaries, local verifiers, and repeated upward, lateral, and downward message passing. Its structural advantage arises when coarse hypotheses cause conditional dependency neighborhoods to collapse quickly enough that most exact reasoning remains localized and only a small verified interface state must cross scales. The bilevel setting remains the depth-1, single-round special case of this larger pseudo-recursive picture.

---

## 15. Immediate next step

The natural follow-up is to state the full model in a cleaner theorem-like format:

- **Definition:** multilevel summary state,
- **Definition:** pseudo-recursive HAN execution,
- **Definition:** interface sufficiency,
- **Definition:** conditional local verifiability,
- **Definition:** pseudo-recursive summary compatibility,
- **Conjecture / Proposition:** when HAN reduces active-state burden relative to flat processing.

That would turn this north-star note into a more paper-like mathematical section.
