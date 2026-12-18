# Verified Semantic Counterfactual Explanations for Visual Recognition

**Budget-Aware Verification and Sequential Allocation for Semantic Counterfactual Explanations**

* **Authors:** Shikhar Srivastava & Ankit Agarwal
* **Supervisors:** Dr. Chloé Hiba Alqasir & Prof. Srinivasa K G
* **Scope:** Four-month research project on CUB-200-2011

Initial modular implementation of the proposed experimental framework. This repository provides offline CPU reproduction of the preliminary CUB-200-2011 checks, exact Bayesian posterior decision verification, equal-budget allocation policies, independent post-selection auditing, blinded human-review exports, and GPU execution scripts for the planned Month 1–3 experiments.

---

## 1. Research Motivation and Problem Statement

A visual classifier may flip its species prediction on a single diffusion-edited photograph. However, a single isolated edit does not establish whether the prediction change reflects a repeatable semantic intervention—such as changing a bird's solid yellow breast to solid red while preserving feather pattern, wings, pose, and background—or an incidental artefact of a lucky random seed or the editing process itself.

When diffusion generation calls are capped by a fixed compute budget per source image, an explanation system must decide how to allocate calls across searching for a compliant edit, testing whether that edit repeats across independent random seeds, running matched preservation controls, and abstaining when evidence is insufficient.

---

## 2. Research Objectives and Questions

**Primary Research Question:**
> *At the same image-generation budget and similar coverage, does reserving generation attempts for independent repeatability checks and matched preservation controls improve the held-out reliability of returned semantic counterfactual explanations?*

**Specific Questions:**
1. **Reliability:** How often does an edit meet the requested visual change? Among visually compliant edits, how often does the target species win top-1 prediction, and how often does it win after a matched preservation control edit?
2. **Selection:** As search expands across multiple attempts or instructions, do returned instructions continue to flip the classifier on fresh seeds, or does selection begin accepting requests whose flips rarely repeat?
3. **Allocation:** Under a fixed generation cap ($B = 12$ calls per source in the pilot protocol), when should the system search, repeat a candidate, run a control, or abstain?

---

## 3. Methodological Overview

Each request fixes the source photograph, original classifier prediction, target species, binary edit mask, and permitted edit recipes before generation, with every trial starting strictly from the standardized source image ($384 \times 384$ square frame; classifier crop $288 \times 288$).

### Equal-Budget Policies ($B = 12$ calls per source)
* **Base Editor (`base_editor`):** Direct edit prompt, spends all $B$ calls, ranks target hits by target logit (also tracks first-hit metadata).
* **Constrained Editor (`constrained_editor`):** Preservation-constrained prompt, spends all $B$ calls, ranks target hits by target logit.
* **Visual Selection (`visual_selection`):** Preservation-constrained prompt requiring an operational visual pass and target hit, with $0$ confirmation calls.
* **Fixed Allocation (`fixed_allocation`):** Reserves `4 search / 6 fresh repeats / 2 matched controls`, strictly excluding discovery samples from confirmation repeats.
* **Sequential Allocation (`sequential_allocation`):** Searches until a compliant hit is found (stopping search if fewer than 5 calls would remain—or 3 without controls), then alternates fresh repeats and matched controls until 2 valid controls exist, applying a $\text{Beta}(1,1)$ uniform prior posterior rule:
  $$\text{Posterior} = \text{Beta}(1 + s,\; 1 + v - s)$$
  where $v$ is the count of visually valid repeats and $s$ is the count of target top-1 flips among them. The pilot acceptance gate requires $v \ge 3$, $P(q > 0.50 \mid \text{data}) > 0.80$, and $0/2$ valid controls reaching the target, with early acceptance and futility stopping.

### Independent Post-Selection Audit
After all method decisions freeze, distinct selected `(source_id, recipe_id, prompt_mode)` pairs are evaluated on shared fresh audit seeds (`8 target + 4 control` trials per distinct decision) that cannot influence candidate selection. Reported metrics are:
* **Visual validity:** $V / N$
* **Repeatability:** $S / V$ (reported as undefined when $V = 0$, with best/worst-case bounds for `unclear` trials)
* **Verified success:** $S / N$ (with raw target hits reported separately)
* **Specificity gap:** $(S / V) - (S_{\text{ctrl}} / V_{\text{ctrl}})$ (undefined if either denominator is zero)

---

## 4. Repository Structure

```text
verified-semantic-counterfactuals/
├── .github/workflows/ci.yml        # Automated CPU tests and reproduction checks
├── artifacts/preliminary/          # Saved pilot images, mask, logits, and CUB table
├── configs/
│   └── example_manifest.json       # Single-bird example manifest (Image 605, NOT the 12-bird pilot)
├── notebooks/
│   └── preliminary_reproduction.ipynb
├── scripts/
│   ├── reproduce_preliminary.py    # Offline CPU reproduction of preliminary results
│   ├── verify_beta_rule.py         # Exact Beta posterior table + synthetic protocol dry-run
│   ├── run_month1_pilot.py         # Month 1 12-bird feasibility pilot runner (GPU)
│   └── run_benchmark.py            # Equal-budget comparison + shared held-out audit (GPU)
├── src/vscfe/
│   ├── __init__.py
│   ├── config.py                   # Pinned model revisions, SHA-256, budget & Beta settings
│   ├── cub.py                      # CUB metadata parser, mask loader, disjoint split, screening
│   ├── classifier.py               # Frozen 200-class ResNet-50 + fixed 384->288 preprocessing
│   ├── editor.py                   # Pinned SD v1.5 Inpainting wrapper + edit recipes
│   ├── verification.py             # Preliminary heuristic visual verifier + blind review export
│   ├── decision_rules.py           # Equal-budget fixed & sequential Bayesian allocation policies
│   └── evaluation.py               # Post-selection shared audit, metrics, bootstrap CIs
├── tests/
│   └── test_vscfe.py               # CPU unit and regression tests
├── CITATION.cff
├── LICENSE                         # MIT License (covers original code only; see Section 14)
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## 5. Preliminary Experimental Results

The preliminary results below are reproduced **offline** from saved artifacts in `artifacts/preliminary/` (`preliminary_arrays.npz` and PNG files), as distinct from fresh classifier inference (`--recheck-classifier`) or fresh diffusion image generation.

### CUB-200-2011 Image 605 Pilot (Yellow-headed Blackbird → Vermilion Flycatcher)
* **Source image ID:** 605 (2,501-pixel breast mask; 1.70% of $384 \times 384$ frame)
* **Successful classifier top-1 flips:** 0/3

| Image | Target rank | Target probability | Red pixels (mask) | Inside gray SSIM | Outside drift | Top-1 label |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Original | 4 | 0.41% | 0.00% | 1.000 | 0.00% | Yellow-headed Blackbird |
| Seed 11 | 3 | 1.72% | 0.44% | 0.106 | 1.74% | Yellow-headed Blackbird |
| Seed 22 | 2 | 1.29% | 0.08% | 0.280 | 1.61% | Yellow-headed Blackbird |
| Seed 33 | 3 | 0.98% | 0.12% | 0.100 | 1.77% | Yellow-headed Blackbird |

### CUB-200-2011 Training Annotation Summary and 73-Image Screen
* **Training photographs:** 5,994 (5,573 with visible breast point)
* **Certainty $\ge 3$:** **451** yellow + solid breast candidates; **136** red + solid breast candidates
* **Certainty $\ge 4$:** **326** yellow + solid breast candidates; **104** red + solid breast candidates
* **Fixed-preprocessing screen:** **73** screened source images (73/73 matched source top-1), yielding **3** potential runner-up pairs at max rank 2 (`8855`, `10920`, `605`) and **10** pairs at max rank 5. Visual label inspection of CUB Image 8855 (`artifacts/preliminary/image8855_label_check.jpg`, coded red=4, solid=4) highlights annotation noise requiring manual review.

---

## 6. Installation

Clone the `shikhar` branch (where active implementation resides prior to merging into `main`) and install CPU dependencies:

```bash
git clone -b shikhar https://github.com/shikharrsrivastava/verified-semantic-counterfactuals.git
cd verified-semantic-counterfactuals
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
```

For GPU inference and diffusion generation (e.g., Colab or Kaggle T4):

```bash
pip install -e ".[gpu]"
```

---

## 7. CPU-Only Reproduction Commands

All preliminary numbers and Bayesian decision checks run offline on CPU in a few seconds with no model downloads or GPU required:

```bash
# 1. Reproduce all preliminary Image 605 metrics, CUB counts, and 73-image screen
python scripts/reproduce_preliminary.py

# 2. Verify exact Beta(1,1) posterior probabilities (3/3 -> 93.75%, 2/3 -> 68.75%)
#    and run the synthetic equal-budget software verification dry-run
python scripts/verify_beta_rule.py
```

You can also run the interactive reproduction notebook:
`notebooks/preliminary_reproduction.ipynb`

> **Note on synthetic output:** The protocol table printed by `scripts/verify_beta_rule.py` is a **synthetic simulation** for software and logic verification only; it does not represent empirical CUB-200-2011 performance.

---

## 8. GPU Execution Instructions

> **Environment status:** GPU execution paths (`StableDiffusionInpaintEditor`, `scripts/run_month1_pilot.py`, `scripts/run_benchmark.py`, and `--recheck-classifier`) have not been executed in the local CPU-only environment where this repository was prepared.

1. **Optional verification against raw CUB-200-2011 and the pinned ResNet-50 checkpoint (92 MB download):**
   ```bash
   python scripts/reproduce_preliminary.py \
     --cub-root /path/to/CUB_200_2011 \
     --recheck-classifier
   ```

2. **Month 1 12-bird feasibility pilot (6 target edits + 2 controls per bird):**
   `configs/example_manifest.json` contains **only one example task** (Image 605) to illustrate the manifest schema. For the planned 12-bird Month 1 feasibility experiment, construct a 12-bird manifest exclusively from disjoint development sources before running:
   ```bash
   python scripts/run_month1_pilot.py \
     --manifest /path/to/month1_12bird_manifest.json \
     --output-dir runs/month1_pilot
   ```

3. **Months 2–3 equal-budget benchmark and independent held-out audit:**
   ```bash
   python scripts/run_benchmark.py \
     --manifest /path/to/eval_manifest.json \
     --output-dir runs/benchmark
   ```

---

## 9. Configuration and Dataset Preparation

* **Dataset:** Caltech-UCSD Birds-200-2011 (Wah et al., 2011) — 11,788 images, 200 bird species, 312 binary attributes, 15 part locations.
* **Disjoint splits:** Use `vscfe.cub.partition_dev_and_eval_sources` to partition evaluation source IDs into disjoint development (Month 1–2 calibration) and held-out evaluation (Month 3) sets, grouping all seeds by source ID.
* **Pinned Classifier:** `anonauthors/cub200-timm-resnet50` (revision `6909b5e9b835e1709809805a1a82382d746de404`, SHA-256 `10424e9ad9862de8f96c5e5020774e9b97f72aecdc084b26bd13c4dbee9234d3` verified at load time).
* **Pinned Editor:** `stable-diffusion-v1-5/stable-diffusion-inpainting` (revision `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb`, DDIM scheduler, 18 inference steps, guidance scale 7.5, $384 \times 384$).
* **Operational & Audit Budgets:** Configured in `src/vscfe/config.py` (`BudgetConfig`, `BetaDecisionConfig`, `AuditConfig`, `PilotConfig`).

---

## 10. Testing Instructions

Run the complete CPU-compatible unit and regression test suite:

```bash
pytest -v
```

Validate package imports and script entry points:

```bash
python -c "import vscfe; print(vscfe.__all__)"
python scripts/run_month1_pilot.py --help
python scripts/run_benchmark.py --help
```

---

## 11. Current Implementation Status

| Component | Status | Notes |
| --- | --- | --- |
| Preliminary Image 605 & CUB-200-2011 reproduction | **Completed (offline CPU)** | Verified against saved artifacts |
| Fixed 4/6/2 & sequential $\text{Beta}(1,1)$ allocation rules | **Implemented & unit-tested** | Verified on CPU and synthetic dry-run |
| Independent shared audit & bootstrap CIs | **Implemented & unit-tested** | Verified on synthetic dry-run |
| Blinded human-review CSV + private key export | **Implemented & unit-tested** | Excludes method, seed, control flag, logits |
| Preliminary operational visual check (`HeuristicVisualVerifier`) | **Preliminary baseline** | HSV band + grayscale SSIM + outside RGB drift |
| Frozen classifier & SD v1.5 inpainting wrappers | **Implemented (untested on GPU here)** | Requires model downloads and GPU for scale |
| Trained crop attribute classifiers & pattern verification | **Pending (future milestone)** | Not yet implemented |
| Masked LPIPS outside edit region | **Pending (future milestone)** | `outside_lpips` hook exists, no LPIPS backend |
| Independent frozen vision-language model (VLM) audit | **Pending (future milestone)** | Proposed for post-selection audit |
| Month 1 12-bird feasibility & Month 3 human review runs | **Pending (awaiting GPU run)** | Only 1-bird example manifest included |

---

## 12. Known Limitations

1. **Preliminary visual verifier:** `HeuristicVisualVerifier` uses uncalibrated coarse HSV colour thresholds, grayscale SSIM, and outside RGB drift. It is a preliminary operational check, not a validated semantic verifier or the proposed independent frozen VLM audit.
2. **Missing preservation & attribute modules:** Pattern-preservation verification (e.g., solid vs. striped feathers), trained crop attribute classifiers, and masked LPIPS (`outside_lpips`) are not yet implemented.
3. **Single-bird example manifest:** `configs/example_manifest.json` covers only Image 605; it is not the 12-bird Month 1 feasibility manifest.
4. **Classifier split provenance:** The training/validation split used to train `anonauthors/cub200-timm-resnet50` has not yet been confirmed against CUB-200-2011 official splits and must be audited before final held-out inference.
5. **Untested GPU paths locally:** Full diffusion generation and ResNet-50 weight download/inference were not run in the local CPU-only preparation environment.
6. **Synthetic protocol dry-run:** Synthetic simulations in `scripts/verify_beta_rule.py` validate software control flow only and provide zero empirical evidence about diffusion or classifier behaviour.

---

## 13. Research Roadmap

* **Month 1:** Run the baseline on 12 development birds (6 target edits + 2 controls per bird), inspect raw vs. valid flips, verifier errors, GPU latency, and repeat counts; trigger scope review if fewer than 3 birds yield a compliant hit.
* **Month 2:** Implement and calibrate crop attribute/pattern checks and masked LPIPS on development data, calibrate thresholds, compare fixed splits, and freeze splits, edit rules, thresholds, compute ceiling, and VLM audit plan.
* **Month 3:** Run held-out comparisons and ablations across equal budgets, run the independent frozen VLM audit, and conduct blinded human review (target 50 image pairs with inter-rater overlap).
* **Month 4:** Complete uncertainty, error, and cost analysis; deliver final reproducible protocol, tables, and report including negative results.

---

## 14. Reproducibility and Licensing Notice

* **Code License:** Original source code, scripts, notebooks, and configuration files in this repository are licensed under the [MIT License](LICENSE).
* **Dataset & Derivative Image Artifacts:** Images in `artifacts/preliminary/` (`image605_original.png`, `image8855_label_check.jpg`, and diffusion edits `image605_seed_*.png`) originate from **CUB-200-2011** (Wah et al., 2011). CUB-200-2011 images are distributed for non-commercial research and educational use and originate from third-party photographs (e.g., Flickr) whose redistribution terms are not covered by the MIT License. Although this repository is currently **public** for supervisor and team review, these dataset images remain subject to their original CUB-200-2011 non-commercial research terms rather than MIT; for archival public distribution, raw images and derivatives can be excluded and rebuilt locally from a user-supplied `--cub-root`.
* **Pretrained Models:** No model weights are bundled in Git. `stable-diffusion-v1-5/stable-diffusion-inpainting` is subject to the CreativeML Open RAIL-M license, and `anonauthors/cub200-timm-resnet50` remains subject to its upstream repository terms.

---

## 15. Academic References

1. Spanos et al. *V-CECE: Visual Counterfactual Explanations via Conceptual Edits.* NeurIPS 2025.
2. Guo et al. *MaskDiME: Adaptive Masked Diffusion for Precise and Efficient Visual Counterfactual Explanations.* CVPR 2026.
3. Wah et al. *The Caltech-UCSD Birds-200-2011 Dataset.* Caltech, 2011.
4. Masłowski et al. *Explanations or Attacks? Beyond Adversarial Edits in Visual Counterfactual Explanations.* Preprint, 2026.
5. Qu et al. *From Scale to Speed: Adaptive Test-Time Scaling for Image Editing.* CVPR 2026.
6. Böttger et al. *An Approach and Evaluation of Visual Counterfactual Explanations Using Semantic Parts Metadata.* Preprint, 2026.
7. Pilot classifier checkpoint: `anonauthors/cub200-timm-resnet50` (revision `6909b5e`).
8. Pilot inpainting editor: `stable-diffusion-v1-5/stable-diffusion-inpainting` (revision `8a4288a`, DDIM, 18 steps, guidance scale 7.5).
