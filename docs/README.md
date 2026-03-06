# HAN: Hierarchical Agentic Network
📅 *Last modified: `Wednesday, November 26, 2025`*

---

## 🗂️ **Repository Layout**

```
han/
│
├── README.md
├── pyproject.toml          # package setup, deps
├── requirements.txt        # (optional) pip freeze
├── Makefile                # run / clean / dev helpers
│
├── han/                    # main Python package
│   ├── __init__.py         # exports HANOrganism, Controller
│   ├── atoms/              # frozen LLM/tool wrappers
│   │   ├── base.py
│   │   ├── planner.py
│   │   ├── coder.py
│   │   ├── critic.py
│   │   ├── retriever.py
│   │   └── tester.py
│   │
│   ├── policies/           # learnable components
│   │   ├── controller.py   # ← Controller: bundles router + scheduler
│   │   ├── router.py
│   │   ├── scheduler.py
│   │   └── editor.py
│   │
│   ├── core/               # "physics": execution engine
│   │   ├── organism.py     # ← HANOrganism: top-level agent handle
│   │   ├── messages.py
│   │   ├── graph.py
│   │   ├── episode.py
│   │   ├── reward.py
│   │   ├── telemetry.py
│   │   └── config.py
│   │
│   ├── tools/              # static analyzers, embeddings, etc.
│   │   ├── embedder.py
│   │   ├── linter.py
│   │   └── utils.py
│   │
│   └── evolution/          # long-term selection + experiments
│       ├── population.py
│       ├── selection.py
│       └── mutations.py
│
├── configs/                # clean YAML configs
│   ├── atoms.yaml
│   ├── policies.yaml
│   ├── env.yaml
│   └── tasks.yaml
│
├── tasks/                  # dataset: specs + unit tests
│   ├── examples/
│   └── generators/
│
├── experiments/            # notebooks & scripts
│   ├── demo-minimal.ipynb
│   └── run_experiment.py
│
├── logs/                   # telemetry, traces, routing graphs
│   └── *.ndjson
│
├── artifacts/              # generated solutions, diffs, diagrams
│
└── docs/                   # diagrams, writeups
    ├── architecture.md
    └── han_layers.svg
```

---

## 📌 **What Each Folder Means (at a glance)**

### **`han/`**

The actual Python package.

### `atoms/`

Frozen LLM wrappers.
Each file = one capability, totally stateless except prompt + model call.

### `policies/`

The **only learnable** modules: router, scheduler, editor.

* `controller.py`: Bundles `RouterPolicy` + `SchedulerPolicy` into a single `Controller` — the agent’s “brainstem” (who sees what, who acts when).

### `core/`

The “physics engine”:

* episode loop
* message passing
* graph structure
* reward shaping
* telemetry capture
* `organism.py`: `HANOrganism` — top-level agent handle; wraps atoms, graph, and controller; exposes `run_episode(task, mode)` and `snapshot()`.

Stable logic; should rarely change.

### `tools/`

Static analyzers (linter, code metrics), embeddings, helpers.
These feed the reward model (if you choose to add one).

### `evolution/`

Optional: run multiple HAN instances, keep best ones (like population-based training).

---

## 📦 **`configs/` — clean and declarative**

* `atoms.yaml`: model names, prompts, temperature, max tokens.
* `policies.yaml`: router & scheduler hyperparameters.
* `env.yaml`: budgets, reward weights, energy rules.
* `tasks.yaml`: which tasks to run, # episodes, curriculum settings.

This keeps the code uncluttered: you change experiments by editing configs.

---

## 🧪 **`tasks/`**

Your self-verifying program synthesis tasks (spec + unit tests).

* `examples/`: curated hand-written tasks.
* `generators/`: scripts to generate noisy descriptions & tests.

---

## 📊 **`logs/`**

Everything goes into NDJSON:

* per-step telemetry
* routing decisions
* scheduler decisions
* reward breakdown
* message counts
* structural mutations

Perfect for later visualization.

---

## 📁 **`artifacts/`**

* saved candidate solutions
* diffs between revisions
* final integration outputs
* archived best-in-class motifs
* snapshots of routing graphs

---

## 📚 **`docs/`**

Human-friendly resources:

* [`docs/README.md`](README.md) — repository layout & setup guide (this file)
* [`docs/progress.md`](progress.md) — ✅ done checklist + 🔧 TO-DO milestones
* [`docs/theory.md`](theory.md) — architecture description, pseudocode, and mathematical training scheme (for paper drafting)
* [`docs/models.md`](models.md) — which base models to use per atom, how to configure them, cost guide
* [`docs/dev_guide.md`](dev_guide.md) — dev strategy: DOs/DON'Ts, reusable workflows, LLM-dev pitfalls
* `docs/han_layers.svg` — architecture diagram (placeholder; update when topology stabilises)

---

## 🧭 **Step-by-step Setup Instructions**

### 1️⃣ Clone repo

```
git clone https://github.com/<you>/han.git
cd han
```

### 2️⃣ Set up environment

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3️⃣ Add API keys (if using OpenAI/Anthropic)

```
export OPENAI_API_KEY=...
```

### 4️⃣ Run a minimal demo

```
python experiments/run_experiment.py --config configs/env.yaml
```

### 5️⃣ View logs and trajectories

```
# Pretty step-by-step trace for all files in logs/
make show-logs

# One line per episode (compact)
make show-logs-compact

# Or stream a specific NDJSON file as it grows
tail -f logs/latest.ndjson
```

### 6️⃣ Add diagrams for collaborators

* drop them into `/docs/`
* link them in `README.md`

---

<!-- ## 🧱 **Initial Code Stubs (auto-generation option)**

If you want, I can generate:

* `router.py` skeleton
* `scheduler.py` skeleton
* `episode.py` skeleton
* message schema
* config loader
* demo Jupyter notebook (`demo-minimal.ipynb`)
* a starter diagram in SVG

Just say: **“Generate code stubs.”**

---

## 🎉 That’s the whole repo setup

It’s clean, reproducible, scalable, and entirely aligned with the HAN architecture you’ve defined.

If you want, I can also:

* propose **branch naming conventions**,
* design **GitHub Actions CI**,
* generate a **starter roadmap** for the project,
* or produce a **full initial commit** with all folders and files pre-filled but empty.

Would you like that? -->
