# An LLM Agent Optimizes Tensor Operators Using Hardware Feedback

*Experiments on the RTX 4090 and Kunlunxin P800*

Given a tensor equation and numerical tolerances, a language model can propose revisions to its own code. The agent tests each version on the target device and uses complete eager latency to choose which version to keep. This repository replays those decisions and measures progress against both the agent's initial implementation and each platform's reference library.

| Frozen study | Matched signatures | Geometric mean | Median |
|---|---:|---:|---:|
| RTX 4090, PyTorch CUDA / selected | 1,504 | 1.512× | 1.233× |
| Previously slow subset on CUDA | 126 | 0.809× | 0.877× |
| P800, XPyTorch / initial | 473 | 1.192× | 1.272× |
| P800, XPyTorch / selected | 473 | 1.806× | 1.425× |
| P800, initial / selected | 473 | 1.515× | 1.000× |
| CUDA host edits, retrieval off / on | 99 | 1.0105× | 1.0008× |

The two platforms use different signatures and protocols. These are conditional operator-level results. In the three-round P800 ablation both policies kept the same starting binaries. The revised policy generated six crossing schedules out of six and used 320,558 tokens. The baseline generated four and used 345,840.

## Reproduce the results

From the repository root, with **Python 3.10 or newer**, run

```sh
python3 reproduce.py
```

The script checks the input manifest, prints the main results and writes `results/`. No network, model account, accelerator or third-party Python packages are needed. Run with assertions enabled. The tests can also be run separately.

```sh
python3 -m unittest discover -v
python3 reproduce.py --out results
```

| Report item | Output |
|---|---|
| Table 1, coverage, retrieval and sensitivity analysis | `results/tables.json` under `groups`, `coverage` and `transitions` |
| Per-signature times and verdicts | `results/cases.csv`, one row per study and signature |
| Table 2, tokens, correctness, scheduling and selection | `results/tables.json` under `budget` and `reviews` |
| Table 3, two independent process measurements | `results/tables.json` under `final`, including `vs_start.per_process` |
| Screening, latency predictions and hardware counters | `results/screen.csv` and `results/schedules.csv` |
| All 12 scheduled kernel bodies | `results/generated/*.inc`, rebuilt and checked against archived body hashes |

```mermaid
flowchart LR
    A[Equation and tolerances] --> B[Indexed tensor graph]
    B --> C[Saved model proposal]
    C --> D[Infer dependencies and lifetimes]
    T[Saved TileLang plan] --> D
    D --> E[Search legal schedules]
    E --> F[Emit native kernel body]
    F --> G[Check source identity]
    G --> H[Replay measured candidates]
    H --> I[Confirm borderline candidates]
    I --> J[Freeze decision]
    J --> K[Evaluate two fresh processes]
```

### What the replay checks

1. Rebuild the logical graph using only the two task fields. Check unique ownership of every node. Recover data dependencies from the program, test buffer reuse and reconstruct the scheduled native loop from the saved compiler plan. Verify the resulting program text against the original hash.
2. Trace correct candidates through 30 recorded feedback links to the next model request. Check the common first request, separate trajectories, device-image identities, timing samples, and matched budgets. The raw model conversations are excluded.
3. Recompute all screen and confirmation decisions before reading final timings into the evaluator. Reject reused measurement processes, changed incumbents, inconsistent ratios and invalid trials. The final eight roles have balanced positions and predecessors. An archived S064 candidate lost promotion despite winning 84/96 confirmation blocks. It later won 46/48 blocks in the independent final measurement.
4. Recompute catalog speedups from matched process measurements. CUDA has 1,504 direct ATen cases among 2,245 entries. The P800 registry has 473 matched cases among 866 overloads. No missing entry receives a synthetic speedup.

See [the experiment protocol](PROTOCOL.md) for versions, dates, controls and interpretation, and [the data guide](data/README.md) for inputs and units.

### Optional plots

The main replay has no installation step. To recreate Figures 1–3 (the agent loop, P800 catalog outcomes and the S064 confirmation test), install [ReportLab](https://pypi.org/project/reportlab/) in a separate environment and supply the directory containing LiberationSans-Regular.ttf and LiberationSans-Bold.ttf. The default path is `/usr/share/fonts/truetype/liberation`.

```sh
python3 -m pip install -r requirements-figures.txt
python3 figures.py --results results --out results/figures
```

The three files are named `loop.pdf`, `catalog.pdf` and `selection.pdf`. The script also writes a supplementary distribution plot.

## Scope and attribution

The repository reproduces the numerical analysis, the native graph lowering and the selection logic from measured records. It does not issue new paid requests or execute arbitrary model code. The three files in [kernels/](kernels/) are source examples for the exact P800 layouts in [kernel_index.json](data/kernel_index.json). They reference a separately installed SDK. Full hardware repetition also needs the original captured tensors, device libraries, runtime dispatch extensions and hardware. Those dependencies, machine credentials, prompts and binaries are excluded.

The work originated in the Fall 2026 Natural Language Processing course at The Chinese University of Hong Kong, Shenzhen. DeepSeek Flash and GPT-6.2 Sol produced candidate implementations. OpenAI Codex assisted with engineering, analysis, documentation and figures. Measured results come from the benchmark harness. This repository is independent of the upstream operator libraries.
