# GPU Rental Guide for HAN Separation Benchmark

> **Archived after accepted #31 (2026-12-26):** This April guidance is historical, not a current provider recommendation or authorization to rent compute. No research launch is active. Old example commands now fail closed; see [current scope](../README.md#current-scope-and-engineering-use) and [explicit archival controls](../scripts/README.md). Do not rent or scale the invalid unmatched protocol.

**Last updated:** April 2026

This guide covers how to rent cloud GPUs to run the HAN benchmark suite
(72+ configurations of small PyTorch transformer training jobs). On CPU this
takes ~2 hours; on a single modern GPU it should complete in minutes.

---

## Table of Contents

1. [Quick Recommendation (TL;DR)](#quick-recommendation)
2. [Provider Comparison Table](#provider-comparison-table)
3. [Detailed Provider Profiles](#detailed-provider-profiles)
4. [Connecting a Rented GPU to This Repo](#connecting-a-rented-gpu-to-this-repo)
5. [Cost Estimates for This Project](#cost-estimates-for-this-project)

---

## Quick Recommendation

**For this project, use RunPod or Vast.ai.**

Why:

- Our models are tiny (~300K params, d_model=64, 2 layers). We do **not**
  need an A100 or H100. An **RTX 4090**, **RTX 3090**, **L4**, or even a
  **T4** will obliterate the CPU runtime for these workloads.
- We need the GPU for a few hours at a time, not continuously.
- We want minimal setup friction: SSH in, clone the repo, pip install, run.

| If you value...        | Use this        | Why                                        |
|------------------------|-----------------|--------------------------------------------|
| Lowest cost            | **Vast.ai**     | Marketplace pricing, A100 from ~$0.74/hr, RTX 4090 from ~$0.29/hr |
| Best developer UX      | **RunPod**      | Clean UI, one-click templates, VS Code SSH guide, per-second billing |
| Zero infra (code-only) | **Modal**       | Python decorator, no SSH, pay-per-second, $30/mo free credits |
| Already have credits   | **Google Colab Pro** | $9.99/mo, T4/A100 access, notebook UI      |

**Budget pick for this exact workload:** Rent a single RTX 4090 on RunPod
Community Cloud (~$0.34-0.59/hr) or Vast.ai (~$0.29-0.40/hr). Total cost
for a full benchmark run: **well under $1**.

---

## Provider Comparison Table

Prices are approximate on-demand rates as of April 2026. GPU cloud pricing
changes frequently.

### GPU-Specialized Providers (Recommended)

| Provider       | A100 80GB $/hr | H100 $/hr | RTX 4090 $/hr | Min Rental | Free Credits | SSH | Notebooks | Startup Ease |
|----------------|---------------|-----------|---------------|------------|-------------|-----|-----------|-------------|
| **RunPod**     | $1.19-1.39    | $2.69     | $0.34-0.59    | Per-second | $5-500 bonus after first $10 spend | Yes | Yes (Jupyter) | Very easy |
| **Vast.ai**    | $0.74-1.20    | $1.49-2.50| $0.29-0.50    | Per-second | None        | Yes | Yes (Jupyter) | Easy |
| **Lambda Labs**| $2.49         | $2.99     | N/A           | Per-hour   | None (research grants up to $5K) | Yes | Yes (Jupyter) | Easy |
| **Modal**      | $2.10-2.50    | $3.95     | N/A           | Per-second | $30/mo free | No (Python SDK) | No | Very easy (code-only) |
| **TensorDock** | ~$1.00        | ~$2.00    | $0.37         | Per-second | None        | Yes | No        | Easy |

### Hyperscalers (Overkill for this project)

| Provider   | A100 $/hr    | H100 $/hr    | Min Rental | Free Credits        | SSH | Startup Ease |
|------------|-------------|-------------|------------|---------------------|-----|-------------|
| **AWS**    | ~$4.10/GPU  | ~$3.90/GPU  | Per-second | $300 (new accounts) | Yes | Complex     |
| **GCP**    | $3.67       | ~$10.60     | Per-minute | $300 (new accounts) | Yes | Complex     |
| **Azure**  | $3.67       | $6.98       | Per-minute | $200 (new accounts) | Yes | Complex     |

### Notebook Services

| Provider           | GPU Access      | Cost         | SSH  | Notes                              |
|--------------------|----------------|-------------|------|------------------------------------|
| **Google Colab**   | T4 (free), A100 (Pro+) | Free / $9.99-49.99/mo | No | Notebook only, session limits, compute units |
| **Kaggle**         | T4, P100       | Free         | No   | 30 hrs/week GPU quota, notebook only |

---

## Detailed Provider Profiles

### RunPod -- Recommended for Most Users

**Website:** https://www.runpod.io

**Pricing (on-demand):**
- RTX 4090 24GB: $0.59/hr (Secure Cloud) / ~$0.34/hr (Community Cloud)
- RTX 3090 24GB: ~$0.22/hr (Community Cloud)
- A100 80GB SXM: $1.39/hr
- A100 80GB PCIe: $1.19/hr
- H100 SXM: $2.69/hr

**Key features:**
- Per-second billing (no wasted money)
- No egress fees
- Pre-built PyTorch Docker templates
- One-click Jupyter Lab
- Full SSH access
- Excellent VS Code Remote SSH documentation
- Persistent volumes for data

**Free credits:** Sign up, spend $10, receive a random bonus of $5-$500.

**Getting started:**
1. Create account at runpod.io
2. Add payment method (minimum $10 deposit)
3. Go to Pods > Deploy > pick a GPU + PyTorch template
4. Connect via SSH or web terminal

**Best for:** Developers who want a real Linux box with SSH and VS Code.

---

### Vast.ai -- Cheapest Option

**Website:** https://vast.ai

**Pricing (marketplace, varies):**
- RTX 4090 24GB: from ~$0.29/hr
- RTX 3090 24GB: from ~$0.15/hr
- A100 80GB SXM: from ~$0.74/hr
- H100 SXM: from ~$1.49/hr

**Key features:**
- Marketplace model: hosts set prices, you pick the best deal
- Usually 30-70% cheaper than fixed-price providers
- Docker-based instances with SSH
- PyTorch templates available
- `vastai` CLI tool for scripting

**Tradeoffs:**
- Variable reliability (depends on host)
- Interruptible instances are cheapest but can be reclaimed
- Slightly rougher UX than RunPod

**Free credits:** None for general users.

**Getting started:**
1. Create account at cloud.vast.ai
2. Add SSH public key in Account settings
3. Add payment (credit card or crypto)
4. Search for a GPU, pick a PyTorch template, launch
5. SSH in using the provided connection string

**Best for:** Budget-conscious researchers comfortable with some variability.

---

### Modal -- Best for "No Infrastructure" Approach

**Website:** https://modal.com

**Pricing (per-second):**
- T4: ~$0.27/hr
- A10G: ~$0.36/hr
- A100 40GB: ~$2.10/hr
- A100 80GB: ~$2.50/hr
- H100: ~$3.95/hr

**Key features:**
- No SSH, no VMs, no Docker management
- Python-native: decorate a function with `@app.function(gpu="T4")`
- Per-second billing, zero charge when idle
- Built-in volume mounts for data persistence
- Ideal for hyperparameter sweeps

**Free credits:** $30/month for every account.

**Tradeoffs:**
- Requires restructuring code to use Modal's decorator pattern
- No interactive SSH sessions
- Less flexibility for debugging

**Getting started:**
```bash
pip install modal
modal setup          # authenticates via browser
modal run script.py  # runs your function on remote GPU
```

**Best for:** Users who want to avoid all infrastructure management and
are comfortable wrapping training code in Modal functions.

---

### Lambda Labs -- Premium Managed Option

**Website:** https://lambda.ai

**Pricing:**
- A100 80GB: $2.49/hr
- H100 80GB: $2.99/hr
- B200: $4.99/hr

**Key features:**
- Clean, simple cloud UI
- Pre-installed ML stack (PyTorch, CUDA, cuDNN)
- SSH and Jupyter access
- No egress fees
- Strong reliability and uptime

**Tradeoffs:**
- More expensive than marketplace providers
- No RTX 4090 / consumer GPU options
- No free credits (research grants available for academics, up to $5K)
- Availability can be limited for popular GPU types

**Best for:** Users who want a premium, hassle-free experience and don't
mind paying a small premium.

---

### Google Colab -- Easiest Starting Point

**Website:** https://colab.research.google.com

**Pricing:**
- Free tier: T4 GPU with limits (12-hour sessions, may disconnect)
- Colab Pro ($9.99/mo): Better GPU availability, longer sessions
- Colab Pro+ ($49.99/mo): Priority A100 access, background execution
- Pay-as-you-go: $9.99 for 100 compute units (~57 hours on T4, ~7 hours on A100)

**Tradeoffs:**
- Notebook interface only (no SSH)
- Session time limits and disconnects
- Cannot easily run CLI scripts like `run_full_benchmark.py`
- Environment resets between sessions (must reinstall packages)

**Best for:** Quick experiments and prototyping. Not ideal for running the
full benchmark suite unattended.

---

### Hyperscalers: AWS, GCP, Azure

These are included for completeness but are **not recommended** for this
project. They are designed for production workloads and involve significant
setup overhead (IAM roles, VPC configuration, quota requests, etc.).

**AWS EC2:**
- p3.2xlarge (1x V100): ~$3.06/hr
- p4d.24xlarge (8x A100): $32.77/hr (minimum 8 GPUs)
- p5.48xlarge (8x H100): $98.32/hr
- Spot instances save 50-70% but can be interrupted
- Free tier: $300 for new accounts (but GPU instances often excluded)

**Google Cloud:**
- a2-highgpu-1g (1x A100 40GB): $3.67/hr
- a3-highgpu-8g (8x H100): ~$88.49/hr
- Free tier: $300 credits for new accounts (valid 90 days, GPU eligible)
- Spot VMs available at ~60-70% discount

**Azure:**
- NC24ads A100 v4 (1x A100): $3.67/hr
- NC40ads H100 v5 (1x H100): $6.98/hr
- Free tier: $200 credits for new accounts
- Spot VMs available at significant discount

**If you already have cloud credits** on one of these platforms (e.g., from
a university or startup program), they work fine. Otherwise, the setup
overhead is not worth it for this project.

---

## Connecting a Rented GPU to This Repo

### Option A: SSH + Git Clone (Recommended)

This works with RunPod, Vast.ai, Lambda Labs, and the hyperscalers.

**1. Launch an instance** with a PyTorch template (most providers offer one).

**2. SSH into the instance:**
```bash
# RunPod example (get the command from the pod's Connect menu)
ssh root@<IP> -p <PORT> -i ~/.ssh/id_ed25519

# Vast.ai example
ssh -p <PORT> root@<HOST> -i ~/.ssh/id_ed25519
```

**3. Clone and install:**
```bash
git clone https://github.com/<your-username>/HAN.git
cd HAN
pip install -e .
# Or if no editable install needed:
pip install -r requirements.txt
```

**4. Verify GPU access:**
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

**5. Run the benchmark:**
```bash
# The scripts auto-detect GPU. Just run:
python scripts/run_full_benchmark.py

# Or the configurable version:
python scripts/run_experiments.py --scale medium
```

**6. Copy results back:**
```bash
# From your LOCAL machine:
scp -P <PORT> root@<HOST>:~/HAN/reports/results/latest.json ./results/
scp -P <PORT> -r root@<HOST>:~/HAN/reports/plots/ ./plots/
```

---

### Option B: VS Code Remote SSH

This gives you a full IDE experience on the remote GPU machine.

**1. Prerequisites:**
- VS Code installed locally
- "Remote - SSH" extension installed (`ms-vscode-remote.vscode-remote-extensionpack`)

**2. Add SSH host:**
- Open Command Palette (Ctrl+Shift+P / Cmd+Shift+P)
- Select "Remote-SSH: Add New SSH Host"
- Paste the SSH command from your provider's dashboard
- Select your SSH config file to update

**3. Connect:**
- Command Palette > "Remote-SSH: Connect to Host"
- Select the host you just added
- Wait for VS Code Server to install on the remote machine
- Open the cloned repo folder

**4. Work normally:**
- Edit files, run terminals, debug -- all on the remote GPU
- The integrated terminal runs on the remote machine
- Extensions like Python, Pylance work remotely

**RunPod-specific shortcut:** RunPod also supports VS Code Server via
device-code authentication (no SSH keys needed). Check the container logs
for the registration code, then visit https://github.com/login/device.

---

### Option C: Modal (Code-Only, No SSH)

Modal requires wrapping your training function in their decorator pattern.
Here is a minimal example for this project:

```python
# modal_benchmark.py
import modal

app = modal.App("han-benchmark")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "numpy", "pyyaml", "tqdm", "jsonlines", "dataclasses-json",
    "matplotlib", "seaborn", "scipy"
)

@app.function(gpu="T4", image=image, timeout=3600)
def run_benchmark():
    import subprocess
    # Clone repo inside the container
    subprocess.run(["git", "clone", "https://github.com/<user>/HAN.git"], check=True)
    subprocess.run(["pip", "install", "-e", "."], cwd="HAN", check=True)
    subprocess.run(["python", "scripts/run_full_benchmark.py"], cwd="HAN", check=True)

    # Read and return results
    import json
    with open("HAN/reports/results/latest.json") as f:
        return json.load(f)

@app.local_entrypoint()
def main():
    results = run_benchmark.remote()
    import json
    with open("results_from_modal.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Done! Results saved to results_from_modal.json")
```

A cleaner approach uses `image.add_local_dir()` to bake the repo into the
container image:

```python
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pyyaml", "tqdm", "jsonlines",
                 "dataclasses-json", "matplotlib", "seaborn", "scipy")
    .add_local_dir(".", remote_path="/app/HAN")
)
```

Run with:
```bash
pip install modal && modal setup
modal run modal_benchmark.py
```

---

### Option D: Docker (For Reproducibility)

If you want a reproducible environment you can share:

```dockerfile
# Dockerfile
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN pip install -e .
CMD ["python", "scripts/run_full_benchmark.py"]
```

Build locally, push to Docker Hub, then use it as a custom template on
RunPod or Vast.ai:

```bash
docker build -t <user>/han-bench:latest .
docker push <user>/han-bench:latest
# Then on RunPod/Vast.ai, use this image as your template
```

---

### Option E: Google Colab (Quick and Dirty)

```python
# In a Colab notebook cell:
!git clone https://github.com/<user>/HAN.git
%cd HAN
!pip install -e . -q
!python scripts/run_full_benchmark.py
```

Download results from the Colab file browser or:
```python
from google.colab import files
files.download('reports/results/latest.json')
```

---

## Cost Estimates for This Project

The HAN benchmark runs 6 tasks x 4 models x 3 seeds = 72 configurations.
Each configuration trains a small transformer (~300K params) for 40 epochs
on 1000 training examples. On CPU this takes ~2 hours total.

On GPU, each individual training run should take seconds (data generation +
tiny model + small dataset). The full suite should complete in **5-15
minutes** on any modern GPU.

| GPU          | Provider     | Hourly Rate | Est. Time | Est. Cost |
|-------------|-------------|------------|-----------|-----------|
| RTX 3090     | Vast.ai      | $0.15/hr   | 15 min    | **$0.04** |
| RTX 4090     | Vast.ai      | $0.29/hr   | 10 min    | **$0.05** |
| RTX 4090     | RunPod       | $0.34/hr   | 10 min    | **$0.06** |
| T4           | Google Colab | Free       | 20 min    | **$0.00** |
| A100 80GB    | RunPod       | $1.19/hr   | 5 min     | **$0.10** |
| A100 80GB    | Vast.ai      | $0.74/hr   | 5 min     | **$0.06** |
| T4           | Modal        | ~$0.27/hr  | 20 min    | **$0.09** (covered by free credits) |

**Bottom line:** Even the most expensive option will cost under $1 for a
full benchmark run. The RTX 4090 on Vast.ai or RunPod Community Cloud is
the sweet spot of cost and performance for this workload.

---

## GPU Modification Needed in Code

The benchmark scripts currently hardcode `device = torch.device("cpu")`.
To use a GPU, the code should auto-detect CUDA. The relevant line in
`scripts/run_full_benchmark.py` (line 135) is:

```python
device = torch.device("cpu")
```

This should be changed to:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

The same change is needed in `src/training/train.py` and anywhere else
`device` is set. A quick grep for `torch.device("cpu")` across the
codebase will find all instances.

---

## Summary Checklist

1. [ ] Pick a provider (RunPod or Vast.ai recommended)
2. [ ] Create account + add SSH key
3. [ ] Launch instance with PyTorch template (RTX 4090 or similar)
4. [ ] SSH in or connect via VS Code Remote
5. [ ] `git clone` + `pip install -e .`
6. [ ] Grep for `torch.device("cpu")` and update to auto-detect CUDA
7. [ ] `python scripts/run_full_benchmark.py`
8. [ ] Copy results back to local machine
9. [ ] Terminate the instance (stop billing!)

---

## Sources

- [Lambda Labs Pricing](https://lambda.ai/pricing)
- [RunPod Pricing](https://www.runpod.io/pricing)
- [RunPod VS Code SSH Guide](https://docs.runpod.io/pods/configuration/connect-to-ide)
- [Vast.ai Pricing](https://vast.ai/pricing)
- [Vast.ai PyTorch Documentation](https://docs.vast.ai/pytorch)
- [Modal Pricing](https://modal.com/pricing)
- [Modal GPU Docs](https://modal.com/docs/guide/gpu)
- [Google Colab Pricing](https://colab.research.google.com/signup)
- [AWS EC2 GPU Pricing](https://aws.amazon.com/ec2/pricing/on-demand/)
- [GCP GPU Pricing](https://cloud.google.com/compute/gpus-pricing)
- [Azure GPU Pricing](https://gpucost.org/provider/azure)
- [H100 Cloud Pricing Comparison (2026)](https://getdeploying.com/gpus/nvidia-h100)
- [Cloud GPU Pricing Comparison 2026 (SynpixCloud)](https://www.synpixcloud.com/blog/cloud-gpu-pricing-comparison-2026)
- [Cloud GPU Pricing Comparison 2026 (Spheron)](https://www.spheron.network/blog/gpu-cloud-pricing-comparison-2026/)
- [Free GPU Cloud Trials in 2026 (GMI Cloud)](https://www.gmicloud.ai/en/blog/where-can-i-get-free-gpu-cloud-trials-in-2026-a-complete-guide)
- [Cheapest Cloud GPU Providers 2026 (Northflank)](https://northflank.com/blog/cheapest-cloud-gpu-providers)
