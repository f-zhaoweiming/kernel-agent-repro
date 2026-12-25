# Measurement files

The replay uses only these local inputs. Times are microseconds unless indicated. JSON files ending in `.gz` contain gzip-compressed UTF-8. Process labels are pseudonyms. Digests bind records in the archive. They do not certify a new hardware run.

| Files | Contents |
|---|---|
| `cuda_scope.csv` | All 2,245 signatures, input descriptors, reference type, validation outcome, runtime path and historical subset flag |
| `cuda_blocks.json.gz` | 1,504 matched cases, two processes and 11 timed block averages per side. `calls` is the batch size |
| `p800_scope.csv` | 866 registry rows, input/output descriptors, two-process vendor availability and extra reference check status |
| `p800_pairs.csv` | 946 process rows for 473 signatures with inclusive quartiles and medians for the initial, selected and vendor times |
| `retrieval.csv` | Host-entry study, parent, control, on, off and PyTorch timings, tools and attempt counts |
| `protocol.json` | Equations, limits, noise floors, round-68 incumbents and prior trial summaries, frozen final roles and image hashes |
| `proposals.json`, `schedules.json` | Six generated graph proposals, twelve archived plans and placement records. `predicted_us` is the planner's estimate |
| `candidates.csv` | All 48 candidate identities, provenance and validation outcomes. Two accuracy failures have no timed samples |
| `bmm_blocks.json.gz` | Role order, individual eager samples and device image IDs for all 14 accepted processes. `test` is separated before training replay |
| `profiles.json.gz`, `feedback.csv` | Activity profiles for 46 correct trials and 30 links to the subsequent requests. `pmu` hashes the canonical step list |
| `calls.csv` | Model settings, request/response digests and token usage for six requests |
| `hypotheses.csv` | The graph proposals' performance predictions and their two stated bounds, transcribed in microseconds |
| `counters.csv` | Paired parent and scheduled trial counters. MAC is matrix activity, DMAI and DMAO are input and output transfers, DS is rearrangement. Activity is summarized across units |
| `kernel_index.json` | Launch grid, shape, stride, data type, original source and device image hashes for the three complete kernel examples |

In `results/cases.csv`, `ref1` and `agent1` are the two times in the first process, with analogous fields for the second. The numerator depends on the study. CUDA and P800 use the framework, evolution uses initial agent time, and retrieval_paired uses disabled retrieval. Use `prior_slow` or `extra_reference` to reconstruct the nested subsets. The `initial` rows compare the P800 vendor against the agent's initial implementation. `retrieval_control` compares parent and repeated parent.

The SHA256SUMS file covers the distributed bytes, including source examples whose trailing whitespace has been normalized. The original source digests in kernel_index.json refer to the unnormalized capture. Generated `.inc` bodies are compared byte-for-byte by SHA-256 before writing them. The script never compiles a device program.
