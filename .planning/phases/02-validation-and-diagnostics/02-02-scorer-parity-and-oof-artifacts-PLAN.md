---
phase: 02
plan: 02-02
slug: scorer-parity-and-oof-artifacts
status: drafted
wave: 2
depends_on:
  - 02-01
files_modified:
  - src/birdclef/validation/scoring.py
  - src/birdclef/validation/oof_store.py
  - tests/phase2/test_scorer_contract.py
  - tests/phase2/test_oof_artifacts.py
  - data/phase2/oof_summary.csv
  - data/phase2/oof_logits.parquet
  - data/phase2/oof_probabilities.parquet
  - data/phase2/oof_labels.parquet
  - data/phase2/oof_metadata.json
autonomous: true
requirements:
  - EVAL-02
  - EVAL-03
validation_commands:
  - ./venv/bin/python -m pytest tests/phase2/test_scorer_contract.py tests/phase2/test_oof_artifacts.py -q
source_docs:
  - .planning/phases/02-validation-and-diagnostics/02-CONTEXT.md
  - .planning/phases/02-validation-and-diagnostics/02-RESEARCH.md
  - .planning/phases/02-validation-and-diagnostics/02-VALIDATION.md
  - .planning/phases/02-validation-and-diagnostics/02-01-split-contract-and-leakage-audit-PLAN.md
---

# Macro ROC-AUC Scorer and OOF Artifact Bundle Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build the Phase 2 scorer and OOF artifact bundle so every experiment produces repeatable offline evidence that is aligned to the canonical label order and the frozen split contract.

**Architecture:** Score multilabel OOF predictions with scikit-learn using the Phase 1 label registry order, persist logits/probabilities/labels plus fold metadata in a mixed CSV + Parquet bundle, and make the scorer fail hard when class support is missing or the label contract is out of sync.

**Tech Stack:** Python 3.10, `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `pytest`.

---

<plan>
  <must_haves>
    <item>The scorer must use the Phase 1 canonical label order and must not infer class order from model output columns or frequency counts.</item>
    <item>The scorer must compute macro ROC-AUC using the official scikit-learn implementation and must fail when class support is insufficient for a valid comparison.</item>
    <item>Every OOF bundle must persist logits, probabilities, labels, fold IDs, and run metadata so the experiment can be reproduced without rerunning inference.</item>
    <item>The artifact bundle must use CSV for summaries and Parquet for dense matrices, with deterministic file names under `data/phase2/`.</item>
    <item>Artifact helpers must be reusable by later phases without requiring any phase-specific notebook state.</item>
  </must_haves>

  <tasks>
    <task id="02-02-01" requirement="EVAL-02">
      <name>Implement the macro ROC-AUC scorer contract</name>
      <read_first>
        - `.planning/phases/02-validation-and-diagnostics/02-CONTEXT.md`
        - `.planning/phases/02-validation-and-diagnostics/02-RESEARCH.md`
        - `.planning/phases/02-validation-and-diagnostics/02-VALIDATION.md`
        - `.planning/phases/01-contracts-and-manifests/01-CONTEXT.md`
        - `sample_submission.csv`
      </read_first>
      <action>
        Create `src/birdclef/validation/scoring.py` with a `score_macro_roc_auc(...)` function that accepts `y_true`, `y_score`, and `class_order`, then calls `sklearn.metrics.roc_auc_score(..., average="macro")` after checking the canonical column order. Add a support audit that counts per-class positives and negatives before scoring and raises `ValueError` if a class cannot be scored reliably. Keep the scorer pure and side-effect free.
      </action>
      <acceptance_criteria>
        - `src/birdclef/validation/scoring.py` contains `average="macro"`.
        - `src/birdclef/validation/scoring.py` contains `class_order`.
        - `src/birdclef/validation/scoring.py` contains `ValueError`.
        - `tests/phase2/test_scorer_contract.py` verifies canonical order enforcement.
        - `./venv/bin/python -m pytest tests/phase2/test_scorer_contract.py -q` exits 0.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_scorer_contract.py -q</command>
        <expected>PASS when the scorer matches the contract and rejects unsupported label configurations.</expected>
      </verification>
    </task>

    <task id="02-02-02" requirement="EVAL-03">
      <name>Build the persisted OOF bundle</name>
      <read_first>
        - `src/birdclef/validation/scoring.py`
        - `.planning/phases/02-validation-and-diagnostics/02-CONTEXT.md`
        - `.planning/phases/02-validation-and-diagnostics/02-RESEARCH.md`
        - `.planning/phases/02-validation-and-diagnostics/02-VALIDATION.md`
        - `.planning/phases/02-validation-and-diagnostics/02-01-split-contract-and-leakage-audit-PLAN.md`
      </read_first>
      <action>
        Create `src/birdclef/validation/oof_store.py` with `write_oof_bundle(...)` and `load_oof_bundle(...)`. Persist the bundle to `data/phase2/` using these exact file names: `oof_summary.csv`, `oof_logits.parquet`, `oof_probabilities.parquet`, `oof_labels.parquet`, and `oof_metadata.json`. Include `fold_id`, `group_id`, `row_id`, `primary_label`, and `experiment_id` in the metadata path or summary path so later phases can reconstruct the run without guessing.
      </action>
      <acceptance_criteria>
        - `src/birdclef/validation/oof_store.py` contains `def write_oof_bundle(`.
        - `src/birdclef/validation/oof_store.py` contains `def load_oof_bundle(`.
        - `data/phase2/oof_summary.csv` exists and includes `fold_id` and `row_id`.
        - `data/phase2/oof_logits.parquet`, `data/phase2/oof_probabilities.parquet`, and `data/phase2/oof_labels.parquet` exist.
        - `data/phase2/oof_metadata.json` contains `experiment_id`, `class_order_source`, and `split_contract_id`.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_oof_artifacts.py -q</command>
        <expected>PASS when the OOF bundle round-trips and all required artifacts are written with deterministic names.</expected>
      </verification>
    </task>

    <task id="02-02-03" requirement="EVAL-02">
      <name>Add scorer and OOF bundle regression tests</name>
      <read_first>
        - `tests/conftest.py`
        - `tests/phase2/test_scorer_contract.py`
        - `tests/phase2/test_oof_artifacts.py`
        - `src/birdclef/validation/scoring.py`
        - `src/birdclef/validation/oof_store.py`
      </read_first>
      <action>
        Add regression tests that prove the scorer rejects class-order drift, that the OOF bundle preserves logits and probabilities without column reordering, and that the metadata file carries the split contract version. Use tiny synthetic matrices and the canonical label order from Phase 1 so the tests remain fast and deterministic.
      </action>
      <acceptance_criteria>
        - `tests/phase2/test_scorer_contract.py` contains a canonical-order regression test.
        - `tests/phase2/test_oof_artifacts.py` contains a Parquet round-trip test.
        - `./venv/bin/python -m pytest tests/phase2/test_scorer_contract.py tests/phase2/test_oof_artifacts.py -q` exits 0.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_scorer_contract.py tests/phase2/test_oof_artifacts.py -q</command>
        <expected>PASS when the scorer and bundle artifacts are covered by regression tests.</expected>
      </verification>
    </task>
  </tasks>
</plan>

