# Verified Semantic Counterfactual Explanations for Visual Recognition

**Budget-Aware Verification and Sequential Allocation for Semantic Counterfactual Explanations**

* **Authors:** Shikhar Srivastava & Ankit Agarwal
* **Supervisors:** Dr. Chloé Hiba Alqasir & Prof. Srinivasa K G
* **Scope:** Four-month research project on CUB-200-2011

This repository contains the experimental codebase for evaluating whether reserving diffusion generation calls for independent repeatability checks and matched preservation controls improves the held-out reliability of semantic counterfactual explanations under a fixed compute budget. Active development takes place on separate individual branches (`shikhar` and `ankit`) for review before merging milestones into `main`.

## Branches & Getting Started

* **[`shikhar`](https://github.com/shikharrsrivastava/verified-semantic-counterfactuals/tree/shikhar)** — Shikhar Srivastava's active branch (offline preliminary CUB-200-2011 reproduction, equal-budget & Bayesian sequential allocation policies, shared audit, GPU runners, and CPU test suite).
* **[`ankit`](https://github.com/shikharrsrivastava/verified-semantic-counterfactuals/tree/ankit)** — Ankit Agarwal's active development branch.
* **[`main`](https://github.com/shikharrsrivastava/verified-semantic-counterfactuals)** — Shared integration branch.

To clone and inspect the active implementation directly:

```bash
git clone -b shikhar https://github.com/shikharrsrivastava/verified-semantic-counterfactuals.git
cd verified-semantic-counterfactuals
```
