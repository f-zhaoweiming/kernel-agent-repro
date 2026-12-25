# Experiment protocol

All dates refer to the project logs in China Standard Time (UTC+8). Model strings are the identifiers recorded by the project. They do not pin a hidden provider checkpoint.

| Study | Date in record | Environment and task |
|---|---|---|
| CUDA catalog | 2026-12-14 | NVIDIA RTX 4090, PyTorch 2.11.0+cu130, FlagTree 0.7.0+gitba25a955 with Triton API 3.6.0. Existing compiled implementations were timed without uniform recompilation. |
| CUDA retrieval | 2026-12-14 | Host-entry search with access to prior experience enabled or disabled. The catalog work used `deepseek-flash` with maximum reasoning. No new model calls occur during the catalog timing. |
| FP16 registry | 2026-12-18 snapshot | Kunlunxin P800, XPyTorch 2.9.0+cu129, native XTDK and XRE. The agent used `deepseek-flash` at maximum reasoning. An FP16 input or output qualifies, including mixed-type signatures. |
| P800 BMM, rounds 69–71 | 2026-12-25 | Kunlunxin P800, XPU3 target, XTDK 4.0.0 based on Clang 19.1.7, TileLang 0.1.16 plan, `gpt-6.2-sol` with maximum reasoning and standard speed. The final compiler is native XTDK. |
| Offline replay | Python 3.10+ | Standard library only. Tested with CPython 3.12 and 3.14. Figure generation uses ReportLab 4.4.9 with Liberation Sans. |

## Catalogs

A signature is an operator overload with its measured input specification. Full warm eager time includes framework entry, output semantics, address binding, submission, device execution and synchronization. Code generation, compilation, validation, warmup and profiler passes are separate. In-place and out operations and views retain their public contracts. The CUDA catalog includes metadata and storage operations. A direct ATen reference can run multiple kernels internally.

For each signature and side take the per-process median of block times. CUDA measurements use two warmup blocks and 11 timed blocks of 2–32 calls. Average the two process medians arithmetically before division. The P800 comparison uses 48 balanced timing blocks per process, with geometric averaging of its two process medians. Where the P800 incumbent is unchanged, the original study pooled the two labels and used a ratio of exactly one. Across signatures the primary summary is the equal-weight geometric mean of ratios. The `sum_ratio` field answers a different question, the ratio of the sums of per-signature times if each signature ran once.

The paper uses the same descriptive verdict on both devices. A win requires both within-process reference/agent ratios above 1.05. A loss requires both below 0.95. All others are mixed. Trimming drops floor(n/20) ratios from each tail. Do not equate these thresholds with a hypothesis test or with the BMM promotion rule.

- CUDA records 1,802 passing cases, including 298 composed references. Only direct references contribute to the headline. The prior-slow subset is the intersection of 187 historical cases with those direct references. Its timing comes from the catalog, never from the historical selection run.
- P800 records 779 paired reference measurements, of which 473 also have eligible agent implementations. The stricter 463 omit ten extra-input failures on the reference side. Unmatched rows stay visible in the scope files.
- The separate CUDA retrieval experiment started with 88 observations. It froze proposals before adding new experience. There are 120 attempts with retrieval available and 110 without. Two unambiguous wins came from one request. Access to retrieval does not imply every candidate used the tool.

## Graph and selection experiment

The two tasks use `Y[b,i,j] = sum_k A[b,i,k] B[b,k,j]` from an INSTRUCTOR-Large forward pass. The inputs have shapes [512,172,64] and [512,64,172]. FP16 has absolute/relative tolerances 0.0001/0.001 and FP32 uses 0.0001/0.0000013. The harness supplied shape, ABI and earlier measurements after constructing the equation graph. Correctness was checked on the captured input and two additional samples with seeds 42782 and 43853. Timings use the captured inputs. There is no unseen-shape test.

Both arms inherit the same round-68 state. Baseline `off` uses the original planner and masks confirmation results. Revised `on` jointly changes physical retiming and borderline confirmation. Each arm gets three model turns, a 240,000-byte limit per request, three counter banks and four candidate slots per signature per turn. One slot is reserved for the scheduled graph. Each request covers both signatures. Cached input and reasoning output are subsets of input and output respectively. Sum input plus output only. One trajectory per policy cannot isolate the causal effect of either change.

The parser assigns logical node numbers in topological order. The model proposes blocks, storage, dependencies, code, launch choices and schedule domains. A frozen TileLang plan supplies stage and order. The native searcher verifies lifetimes and distances and identifies the measured placement in the legal set. At period P, node j of iteration i issues at time t[j] + iP. A cross-iteration schedule requires max(t) − min(t) ≥ P, including simultaneous issue. Reported offsets must agree with the lowered code. The replay rebuilds these stages and checks exact specialized kernel body hashes. It uses the archived compiler plan and recorded selected point, so it does not rerank unmeasured proposals.

### Frozen split

| Phase | Processes | Measured calls after warmup | Role |
|---|---:|---|---|
| Screening | 2 per round | 18 or 20 blocks × 5 per role | Compare verified trials with the incumbent |
| Confirmation | 2 more per round | 48 blocks × 5 per role | Evaluate each eligible near miss once. Mask the control results |
| Final timing | 2 additional | 24 blocks × 11 per role | Evaluate frozen implementations with vendor reference |

Each block uses three warmup calls. Timed BMM calls synchronize individually. Take the median within blocks, then the median across blocks and the geometric mean across processes. Each promoted candidate must exceed the per-signature noise floor in both processes and separate the incumbent's inclusive 25th percentile from the candidate's inclusive 75th percentile. For borderline screening, require a majority of paired wins and faster medians in each process plus aggregated improvement above the floor. Up to one new nominee per task per round and the eligible archived round-68 nominee at the start enter confirmation. Control or unused slots carry no decision weight.

The frozen test includes the vendor, the shared starting implementation, both selected implementations, the best new trial per arm, a retained diagnostic trial and the revised graph candidate. Each role appears three times in each position and each ordered pair of different roles is adjacent three times per process. An earlier complete final batch failed a post-run isolation check and was excluded before the frozen plan ran again. The retained t4 result is diagnostic and never changes a training decision.

Hardware activity windows may overlap. The overlap fraction asks how often a matrix operation coincides with other activity. It does not measure how much transfer time occurs outside matrix execution. The recorded forecast bounds are model-generated hypotheses, separate from the planner's cost estimates. Comparing them with actual timings is a retrospective diagnostic.

## Repeating on hardware

The released data support offline reconstruction and analysis. For a new BMM workload, instrument `aten.bmm` during an INSTRUCTOR-Large forward pass and retain calls matching both layouts in `data/kernel_index.json`. Use a separate P800 environment with the matching SDK, framework and native stream bindings. Check new inputs against the framework and additional controls, then repeat each phase above with fresh process pairs on one isolated device. Capture input and binary identities before timing. Different inputs or toolchains constitute a new measurement. Kernel text alone cannot reproduce original host dispatch costs. Raw activations, full generation requests and the live model service are outside the release.
