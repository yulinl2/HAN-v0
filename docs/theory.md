# HAN — Architecture & Training Scheme

📅 *Last updated: February 2026*

---

## 1. System overview

HAN is a **Hierarchical Agentic Network**: a population of directed communication graphs
over *frozen* LLM atoms, where only the *routing*, *scheduling*, and *structural* policies
are trained.

```
Task (spec + tests)
       │
       ▼
┌──────────────────────────────────────────────┐
│  Episode loop (han/core/episode.py)           │
│                                              │
│  Scheduler  ──► Node to run next             │
│  Atom[n]    ──► AtomOutput (text + metadata) │
│  Router     ──► Target nodes to route to     │
│  Tester     ──► pass_rate                    │
│  (repeat until max_steps or pass_rate == 1)  │
└──────────────────────────────────────────────┘
       │
       ▼
reward = task_weight × pass_rate
       − cost_weight × tokens
       − redundancy_weight × redundancy
```

---

## 2. Is the graph fixed width / depth?

**No.** The graph is a *learnable, variable-topology DAG* (or cyclic graph — no topological constraint is enforced) over a fixed *atom vocabulary*.

| Property | Current v1 | Planned v2+ |
|----------|-----------|------------|
| Node set | Fixed: {SpecCompressor, Planner, Coder, Critic, Retriever, Tester} | Expandable via motif library |
| Edge set | Starts from `DEFAULT_EDGES`; EditorPolicy can add/remove edges | Population evolves multiple graphs |
| Width | Variable: router chooses fanout ≤ `max_fanout` (default 2) per step | Same |
| Depth (steps) | Bounded by `max_steps` (default 14); scheduler can stop early | Same |
| Recurrence | Allowed (e.g. Critic → Coder → Tester → Critic loop) | Same |

The graph's *shape* is thus not a static hyperparameter — it is an output of the Editor + Population evolution.

---

## 3. Training scheme — pseudocode

```
# ── Outer loop (population evolution) ─────────────────────────────────────
for generation in 1..num_generations:
    for episode in 1..episodes_per_generation:

        # ── Inner loop (episode) ───────────────────────────────────────────
        inbox = {start_node: [bootstrap_message(task)]}
        for step in 1..max_steps:
            next_node, stop = Scheduler(graph, inbox, step)
            if stop: break

            output = Atom[next_node](inbox[next_node], step)
            if next_node == "Coder":
                test_result = Tester(output.code, task.tests)
                pass_rate   = test_result.pass_rate
                if not test_result.all_passed:
                    inbox["Critic"].append(critique_message(output.code, traces))

            log(step, next_node, output, pass_rate)
            targets = Router(graph, output)          # ← LEARNED
            route messages to targets

            if pass_rate >= 1.0: break

        R = compute_reward(pass_rate, tokens_used, redundancy)

        # ── Policy updates (end of episode) ───────────────────────────────
        Router.update(active_edges, R)               # LinUCB arm update
        Scheduler.update(R, steps_taken, pass_rate)  # heuristic bias update

    # ── Structural update (end of generation) ─────────────────────────────
    if EditorPolicy.step(generation):
        mutation = EditorPolicy.propose_mutation(graph, reward_history)
        graph    = EditorPolicy.apply_mutation(graph, mutation)

    # ── Population selection ───────────────────────────────────────────────
    Population.evolve()     # top-k survival + random edge mutation
```

---

## 4. Training scheme — mathematical description

### 4.1 Reward signal

At the end of each episode *e*:

$$
R_e = \alpha \cdot \rho_e \;-\; \beta \cdot \frac{c_e}{c_{\max}} \;-\; \gamma \cdot \delta_e
$$

| Symbol | Meaning | Default |
|--------|---------|---------|
| $\rho_e \in [0,1]$ | Pass rate (fraction of tests passing) | — |
| $c_e$ | Tokens consumed in episode *e* | — |
| $c_{\max}$ | Token budget ceiling | 4 000 |
| $\delta_e \in [0,1]$ | Mean pairwise redundancy of atom outputs | 0 (v1) |
| $\alpha$ | Task weight | 1.0 |
| $\beta$ | Cost weight | 0.0001 |
| $\gamma$ | Redundancy weight | 0.1 |

### 4.2 Router — LinUCB bandit

The router maintains per-edge statistics $(\hat{\mu}_i,\, n_i)$ for each candidate edge $i \in \mathcal{E}$.

At step $t$ of episode $e$, given last-active node $u$:

$$
a^* = \arg\max_{i \,:\, e_i = (u,\cdot)} \;\underbrace{\hat{\mu}_i}_{\text{exploitation}} +
     \underbrace{\alpha \sqrt{\frac{\ln(N+1)}{n_i}}}_{\text{UCB bonus}}
$$

where $N = \sum_i n_i$ is the total number of arm pulls so far, and $\alpha = 0.2$ is the exploration coefficient.

After the episode ends, for each edge activated:

$$
n_i \;\mathrel{+}= 1, \qquad \hat{\mu}_i \;\mathrel{+}= \frac{R_e - \hat{\mu}_i}{n_i}
$$

*(online mean update — equivalent to running average)*

### 4.3 Scheduler — heuristic with learned bias (v1)

The v1 scheduler uses a fixed role-priority ordering $\pi$ over nodes
(SpecCompressor ≻ Retriever ≻ Planner ≻ Coder ≻ Critic) and selects the highest-priority node with a non-empty inbox.

Early stop is triggered when $\rho \geq \theta_{\text{stop}}$, where the threshold adapts slowly:

$$
\theta_{\text{stop}} \;\leftarrow\; \theta_{\text{stop}} + \Delta, \quad
\Delta = \begin{cases}
  -0.01 & \text{if } R > 0 \text{ and } t < 0.5 \cdot T_{\max} \\
  +0.01 & \text{if } R < 0 \\
  0 & \text{otherwise}
\end{cases}
$$

**Planned v2** replaces this with a 2-layer MLP trained with REINFORCE:

$$
\pi_\phi(\text{stop} \mid s_t) = \sigma\bigl(w_\phi^\top \phi(s_t)\bigr)
$$

where $s_t$ encodes graph stats, telemetry, and task progress.

### 4.4 Editor — structural bandit (slow timescale)

The editor proposes one of three mutations $m \in \{\texttt{add\_edge}, \texttt{remove\_edge}, \texttt{noop}\}$ every $K = 50$ episodes.  

In v1 the mutation is sampled uniformly (biased toward `add_edge` when the 3-episode reward trend is negative). The planned upgrade is a Thompson-sampling structural bandit:

$$
\Pr[\text{select } m_i] \propto \text{Beta}\!\left(1 + W_i,\; 1 + F_i\right)
$$

where $W_i, F_i$ are the count of episodes where mutation type $i$ produced above/below-median reward.

### 4.5 Population evolution

A population of $P$ graphs $\{G_1, \ldots, G_P\}$ evolves by:

1. **Evaluate** each graph over $E_{\text{eval}}$ episodes → mean reward $\bar{R}_k$
2. **Select** top-$k$ graphs: $\mathcal{S} = \text{top-}k(\{G_k, \bar{R}_k\})$
3. **Mutate** each survivor with EditorPolicy to produce $P - k$ offspring
4. **Replace** the full population with $\mathcal{S} \cup \text{offspring}$

---

## 5. Key design choices (for the paper)

1. **No weight updates** — every atom's weights are frozen; generalisation comes from routing alone. This is the central testable hypothesis.
2. **Bandit router, not a full RL policy** — LinUCB converges in $O(\sqrt{T \log T})$ regret, tractable without a replay buffer or neural policy in v1.
3. **Modular timescales** — Router updates per episode; Scheduler bias updates per episode; Editor mutates every 50 episodes; Population evolves every generation. This avoids destructive interference between fast and slow learning signals.
4. **Assertion-based reward** — pass_rate is a deterministic, interpretable proxy for task quality that does not require human evaluation.
5. **Variable-topology DAG** — unlike fixed-architecture ensemble methods, HAN can discover that the Retriever is unhelpful on a given task class and prune its edges.

---

## 6. Open theoretical questions (for future work)

- **Convergence**: Does the LinUCB router converge to the optimal edge set for a given task distribution?
- **Depth scaling**: Does pass@1 improve monotonically with `max_steps`, or is there a sweet spot where more steps hurt (redundancy)?
- **Transfer**: Do motifs (recurring subgraphs) learned on simple tasks (e.g. `add_two`) transfer zero-shot to harder tasks?
- **Emergent specialisation**: Does the redundancy penalty cause atoms to develop distinct roles without explicit role labels?
