# Phase 2: Validation and Diagnostics - Research

**Researched:** 2026-03-23
**Domain:** grouped multilabel validation, OOF persistence, diagnostics
**Confidence:** MEDIUM

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** Use strict grouping that keeps related recordings, location/site context, and soundscape session boundaries together when forming folds.
- **D-02:** Keep labeled soundscape windows from the same source file in the same fold.
- **D-03:** Freeze the validation split contract once generated so experiments compare against the same fold assignments.
- **D-04:** Add a hard-failing leakage audit that stops execution when overlap or grouping violations are detected.
- **D-05:** Match the competition macro ROC-AUC contract as closely as possible.
- **D-06:** Support thresholded metrics only as diagnostics, not as the primary optimization target.
- **D-07:** Treat scorer parity as a hard requirement; fail when the local contract diverges from the competition contract.
- **D-08:** Make the scorer reusable by later phases so baseline and refinement stages share one evaluation definition.
- **D-09:** Persist logits, probabilities, and labels for each experiment.
- **D-10:** Persist fold assignments alongside OOF outputs.
- **D-11:** Use a mixed artifact format: CSV for summaries and Parquet for dense outputs.
- **D-12:** Write experiment metadata alongside predictions, including manifest/config context needed to reproduce the run.
- **D-13:** Produce summary plus per-class, rare-species, taxon, and soundscape-slice diagnostics.
- **D-14:** Give rare-species behavior dedicated first-class emphasis in the reporting output.
- **D-15:** Emit diagnostics in a machine-readable form as well as a human-readable report.
- **D-16:** Produce repeatable report artifacts that later phases can consume directly.

### Claude's Discretion
- Exact file naming for fold artifacts, OOF outputs, and diagnostic reports.
- Exact table layout and rendering style for the human-readable diagnostics.
- Any threshold selection helpers or plotting details that do not change the locked scorer contract.

### Deferred Ideas (OUT OF SCOPE)
- None - discussion stayed within the Phase 2 validation and diagnostics boundary.

</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| EVAL-01 | User can build grouped cross-validation splits that prevent leakage across related recordings, sites, or soundscape windows. | Use a frozen group-aware split contract, with leakage audits and deterministic fold assignment. |
| EVAL-02 | User can score out-of-fold predictions with a local metric that matches the competition's macro ROC-AUC contract as closely as possible. | Use `sklearn.metrics.roc_auc_score(..., average="macro")` on canonical label order and validate class support before scoring. |
| EVAL-03 | User can persist out-of-fold logits and labels for every experiment so model selection is based on repeatable offline evidence. | Persist fold assignments, logits, probabilities, labels, and run metadata with CSV summaries plus Parquet dense outputs. |
| EVAL-04 | User can inspect per-class, rare-species, taxon, and soundscape-slice diagnostics to find where performance collapses. | Build machine-readable and human-readable diagnostics from the same OOF bundle, with dedicated rare-species reporting. |

</phase_requirements>

## Summary

Phase 2 should not depend on a generic off-the-shelf split helper alone. The BirdCLEF task is multilabel, but the built-in scikit-learn stratified group splitter is documented for binary and multiclass class labels, while `iterative-stratification` only provides multilabel splitters without group constraints. The safest planning assumption is therefore a custom, deterministic, group-aware fold contract that is audited against the Phase 1 manifest semantics before any model evaluation runs.

The scoring and artifact contract is straightforward: use the canonical submission label order from Phase 1, compute macro ROC-AUC with scikit-learn, persist OOF logits/probabilities/labels plus fold IDs and run metadata, and publish diagnostics in both human-readable and machine-readable forms. The key planning choice is not the metric library, but the split policy and the artifact contract around it.

**Primary recommendation:** add `scikit-learn` to the environment, keep `pandas`/`pyarrow`/`numpy` as the table and storage stack, and implement a frozen group-aware multilabel split contract with explicit leakage checks rather than relying on a single stock cross-validator.

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `numpy` | `2.4.3` | Array math and dense score handling | Already installed in the repo venv; stable numerical base. |
| `pandas` | `3.0.1` | Tabular fold specs, OOF summaries, diagnostics tables | Already installed; the natural table layer for CSV-first artifacts. |
| `pyarrow` | `23.0.1` | Parquet read/write for dense OOF artifacts | Already installed; robust columnar storage for large prediction matrices. |
| `scikit-learn` | `1.8.0` | ROC-AUC scoring, group split scaffolding, diagnostic metrics | Current official docs; required for the evaluation contract, but not installed in the local venv. |
| `pytest` | `9.0.2` | Phase 2 regression tests | Already installed; existing project test runner. |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `iterative-stratification` | `0.1.9` | Multilabel stratification helpers | Use only if the planner wants a multilabel balance heuristic; it does not solve group leakage by itself. |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| Custom group-aware fold contract | `StratifiedGroupKFold` | Preserves groups, but the official docs frame it for class labels, not raw multilabel BirdCLEF targets. |
| Custom group-aware fold contract | `MultilabelStratifiedKFold` from `iterative-stratification` | Handles multilabel balance, but loses group integrity and leakage protection. |
| CSV + Parquet mix | CSV only | Easier to inspect, but dense OOF matrices become expensive to reload and harder to verify. |
| `roc_auc_score` | Custom metric implementation | Reinvents a well-tested scorer and increases parity risk. |

**Installation:**
```bash
./venv/bin/pip install scikit-learn==1.8.0 iterative-stratification==0.1.9
```

**Version verification:** The current venv already contains `numpy 2.4.3`, `pandas 3.0.1`, `pyarrow 23.0.1`, and `pytest 9.0.2`. `scikit-learn` and `iterative-stratification` are not installed locally, so the planner should treat them as explicit Phase 2 dependencies. Official docs confirm current scikit-learn 1.8.0 and the latest iterative-stratification release 0.1.9.

## Architecture Patterns

### Recommended Project Structure
```text
src/
├── birdclef/
│   ├── validation/        # fold contract, leakage audit, scorer, OOF persistence
│   ├── diagnostics/       # per-class, taxon, and soundscape-slice reports
│   └── artifacts/         # shared table schemas and file layout helpers
└── ...
```

### Pattern 1: Frozen split contract
**What:** Generate a deterministic fold map once, persist it, and reuse it for every experiment.
**When to use:** Always in Phase 2, because the user explicitly asked for a frozen validation split.
**Example:**
```python
fold_spec = build_fold_spec(manifest, group_key="group_id", n_splits=5, seed=SEED)
validate_no_leakage(fold_spec, manifest)
```

### Pattern 2: Two-stage evaluation pipeline
**What:** First audit the split and OOF alignment, then compute metrics from the persisted artifacts.
**When to use:** Any time metrics are used for model selection.
**Example:**
```python
oof_bundle = write_oof_bundle(preds, labels, fold_ids, meta)
score = score_macro_roc_auc(oof_bundle)
```

### Pattern 3: Diagnostics-as-artifacts
**What:** Emit both a human-readable summary and a machine-readable table bundle from the same OOF source.
**When to use:** When later phases need to compare classes, taxa, or rare-species failures without rerunning inference.
**Example:**
```python
build_diagnostics_report(oof_bundle, output_dir=report_dir)
```

### Anti-Patterns to Avoid
- **Using `StratifiedGroupKFold` as if it were multilabel-aware:** the docs and examples target class labels, so raw BirdCLEF targets still need a custom contract or a very deliberate proxy.
- **Deriving folds from sample order or file names alone:** this will leak related recordings and break the user's explicit grouping constraint.
- **Computing OOF metrics without first checking fold support:** class-level support gaps must be visible before scoring, not after a failed run.
- **Saving dense OOF predictions as a single JSON blob:** it is hard to validate, slow to reload, and awkward for downstream diagnostics.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| ROC-AUC scoring | A custom metric implementation | `sklearn.metrics.roc_auc_score` | The official implementation already matches the required multilabel/macro interface. |
| Parquet serialization | A bespoke binary format | `pandas` / `pyarrow` Parquet writers | Standard, schema-aware, and easy to reload in later phases. |
| OOF artifact layout | Ad hoc per-experiment JSON | CSV summaries plus Parquet dense outputs | Easier to inspect, diff, and reuse. |
| Label order normalization | Frequency-based or directory-based ordering | Phase 1 canonical registry | The label contract must match submission order exactly. |

**Key insight:** the only custom logic that appears justified is a group-aware multilabel split policy. Everything else should sit on top of sklearn, pandas, and pyarrow.

## Common Pitfalls

### Pitfall 1: Leakage hidden by mixed recording sources
**What goes wrong:** clips from the same recording, location, or soundscape session end up on both sides of a fold boundary.
**Why it happens:** group keys are too coarse, or fold assignment is derived after window expansion.
**How to avoid:** assign folds before window expansion, persist the group key, and fail hard on overlap.
**Warning signs:** unusually high OOF scores, repeated labels in adjacent folds, or fold-level support imbalances that do not make sense.

### Pitfall 2: Treating multilabel BirdCLEF like a standard stratified classification problem
**What goes wrong:** a splitter preserves one class distribution but destroys either group integrity or multilabel coverage.
**Why it happens:** `StratifiedGroupKFold` is easy to over-apply because it sounds like the right answer.
**How to avoid:** treat it as a class-label tool, not a raw multilabel solution; use a dedicated contract instead.
**Warning signs:** folds with vanishing rare species, or a splitter that seems balanced on only one label dimension.

### Pitfall 3: Scoring folds with missing class support
**What goes wrong:** per-class metrics become undefined or uninformative when a fold has no positive examples for a label.
**Why it happens:** the scorer is called before support is audited.
**How to avoid:** compute class counts first, flag unsupported labels, and only then compute macro metrics.
**Warning signs:** runtime metric warnings, unstable per-class scores, or surprising fold-to-fold variance.

### Pitfall 4: Losing canonical order between evaluation and diagnostics
**What goes wrong:** OOF predictions, diagnostics, and submission columns refer to the same labels in different orders.
**Why it happens:** the registry is not the single source of truth.
**How to avoid:** bind every artifact to the Phase 1 registry order and persist that mapping with the run metadata.
**Warning signs:** mismatched class columns, swapped per-class reports, or impossible comparisons across runs.

## Code Examples

Verified patterns from official sources:

### Macro ROC-AUC for multilabel scores
```python
from sklearn.metrics import roc_auc_score

score = roc_auc_score(y_true, y_score, average="macro")
```
Source: scikit-learn `roc_auc_score` documentation.

### Group-safe cross-validation scaffold
```python
from sklearn.model_selection import GroupKFold

cv = GroupKFold(n_splits=5)
for train_idx, valid_idx in cv.split(X, y, groups=group_ids):
    ...
```
Source: scikit-learn cross-validation docs and examples.

### Diagnostic table generation
```python
diagnostics = (
    oof_frame.groupby("primary_label")
    .agg(n_samples=("row_id", "count"), mean_score=("pred", "mean"))
    .reset_index()
)
```
Source: pandas table operations and parquet support.

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| `StratifiedKFold` on raw samples | Group-aware fold contracts | scikit-learn added `StratifiedGroupKFold`, but it still addresses class labels, not raw BirdCLEF multilabel targets | Leakage control improved, but multilabel balance still needs a plan. |
| Multilabel-only split helpers | Group-aware multilabel split contract | `iterative-stratification` ships multilabel splitters only | Good for label balance, insufficient alone for leakage safety. |
| CSV-only OOF dumps | CSV summaries plus Parquet dense outputs | Columnar storage is standard in current pandas / pyarrow stacks | Faster reloads and cleaner downstream analysis. |
| Ad hoc score scripts | Contract-based scorer module | Required by Phase 2 parity goals | Reduces metric drift across phases. |

**Deprecated or outdated for this phase:**
- Plain `StratifiedKFold` on BirdCLEF multilabel targets. It does not respect group leakage.
- `StratifiedGroupKFold` used as a drop-in multilabel solution. That is an inference mismatch, not a documented guarantee.
- Sample-order-based validation. It is not a contract.

## Open Questions

1. **What should the exact fold count be?**
   - What we know: 5 folds is the safest default for a large multilabel dataset and keeps experiments comparable.
   - What is unclear: whether the team wants more folds for variance reduction or fewer folds for faster iteration.
   - Recommendation: start with 5 frozen folds and only revisit if support imbalance proves unacceptable.

2. **How should the group key be encoded?**
   - What we know: group boundaries must preserve recording, location/site, and soundscape session integrity.
   - What is unclear: the exact stable string or tuple encoding the planner should standardize on.
   - Recommendation: define one canonical `group_id` in the fold artifact and reuse it everywhere.

3. **Should label-balance heuristics be used inside the custom splitter?**
   - What we know: multilabel balance matters for rare species and per-class diagnostics.
   - What is unclear: whether the planner should use a greedy label-residual heuristic or a simpler group order.
   - Recommendation: use a deterministic greedy heuristic if support imbalance appears in initial split checks; otherwise keep the split contract minimal.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest 9.0.2 |
| Config file | none - no pytest config or source test files exist in the current snapshot |
| Quick run command | `./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q` |
| Full suite command | `./venv/bin/python -m pytest tests/phase2 -q` |

### Phase Requirements -> Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| EVAL-01 | Grouped fold assignment prevents leakage across related recordings, sites, and soundscape windows | unit | `./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q` | ❌ Wave 0 |
| EVAL-02 | OOF scoring matches macro ROC-AUC contract | unit | `./venv/bin/python -m pytest tests/phase2/test_scorer_contract.py -q` | ❌ Wave 0 |
| EVAL-03 | OOF logits, probabilities, labels, and fold IDs persist cleanly | unit | `./venv/bin/python -m pytest tests/phase2/test_oof_artifacts.py -q` | ❌ Wave 0 |
| EVAL-04 | Per-class, rare-species, taxon, and soundscape-slice diagnostics are generated | unit | `./venv/bin/python -m pytest tests/phase2/test_diagnostics.py -q` | ❌ Wave 0 |

### Sampling Rate
- After every task commit: run the targeted test file for that task.
- After every plan wave: run `./venv/bin/python -m pytest tests/phase2 -q`.
- Before `$gsd-verify-work`: the full Phase 2 suite must be green.
- Max feedback latency: 30 seconds.

### Wave 0 Gaps
- `tests/phase2/test_split_contract.py` - leakage checks and frozen fold contract.
- `tests/phase2/test_scorer_contract.py` - macro ROC-AUC parity and support checks.
- `tests/phase2/test_oof_artifacts.py` - OOF persistence and metadata bundle checks.
- `tests/phase2/test_diagnostics.py` - per-class and rare-species diagnostics checks.
- `tests/conftest.py` or equivalent fixture module - shared dataset and artifact helpers.
- Dependency addition for `scikit-learn==1.8.0` - required to run the scorer and split APIs locally.

## Sources

### Primary (HIGH confidence)
- [scikit-learn roc_auc_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) - multilabel ROC-AUC contract and macro averaging.
- [scikit-learn cross-validation behavior](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html) - GroupKFold and StratifiedGroupKFold behavior.
- [pandas 3.0.0 release notes](https://pandas.pydata.org/docs/dev/whatsnew/v3.0.0.html) - current pandas direction and Arrow-backed defaults.
- [pyarrow write_table](https://arrow.apache.org/docs/19.0/python/generated/pyarrow.parquet.write_table.html) - Parquet persistence behavior.
- [iterative-stratification PyPI](https://pypi.org/project/iterative-stratification/) - multilabel-only splitter package and latest release.

### Secondary (MEDIUM confidence)
- Local venv inspection: `./venv/bin/pip list`, `./venv/bin/python` imports for `numpy`, `pandas`, `pyarrow`, and `pytest`.
- Local repo inspection: `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md`, `.planning/STATE.md`, and Phase 1 context docs.

## Metadata

**Confidence breakdown:**
- Standard stack: MEDIUM - versions were verified locally for the installed packages, while `scikit-learn` and `iterative-stratification` were verified from official upstream sources rather than from the local venv.
- Architecture: MEDIUM - the group-aware multilabel split recommendation is an inference from official docs and the absence of a built-in equivalent, not a single canonical upstream recipe.
- Pitfalls: HIGH - the leakage and metric pitfalls are directly supported by the phase constraints and official library behavior.

**Research date:** 2026-03-23
**Valid until:** 2026-04-22

