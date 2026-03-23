---
phase: 02
plan: 02-01
slug: split-contract-and-leakage-audit
status: drafted
wave: 1
depends_on: []
files_modified:
  - src/birdclef/validation/split_contract.py
  - src/birdclef/validation/leakage_audit.py
  - tests/conftest.py
  - tests/phase2/test_split_contract.py
  - data/phase2/fold_assignments.csv
  - data/phase2/fold_contract.json
autonomous: true
requirements:
  - EVAL-01
validation_commands:
  - ./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q
source_docs:
  - .planning/phases/02-validation-and-diagnostics/02-CONTEXT.md
  - .planning/phases/02-validation-and-diagnostics/02-RESEARCH.md
  - .planning/phases/02-validation-and-diagnostics/02-VALIDATION.md
---

# Grouped Cross-Validation Contract and Leakage Audit Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build one frozen grouped split contract for Phase 2 that prevents leakage across related recordings, location/site context, and soundscape session boundaries, then persist the fold assignment so every later experiment reuses the same validation boundary.

**Architecture:** Derive one canonical `group_id` from the Phase 1 manifest identity fields, allocate a deterministic 5-fold split once, persist the resulting fold map and contract metadata, and fail hard on any overlap between related records. The split policy is the source of truth; model code must not invent its own grouping logic.

**Tech Stack:** Python 3.10, `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `pytest`.

---

<plan>
  <must_haves>
    <item>The fold contract must be deterministic, frozen, and versioned so later experiments reuse the same fold assignment instead of re-splitting.</item>
    <item>The group key must prevent leakage across related recordings, location/site context, and labeled soundscape session boundaries.</item>
    <item>The leakage audit must fail hard when the same group appears in more than one fold or when any overlap rule is violated.</item>
    <item>The plan must persist fold assignments and contract metadata to disk in a machine-readable artifact that later phases can load directly.</item>
    <item>The split implementation must default to 5 folds unless the contract file explicitly changes the number.</item>
  </must_haves>

  <tasks>
    <task id="02-01-01" requirement="EVAL-01">
      <name>Define the frozen group-aware split contract</name>
      <read_first>
        - `.planning/phases/02-validation-and-diagnostics/02-CONTEXT.md`
        - `.planning/phases/02-validation-and-diagnostics/02-RESEARCH.md`
        - `.planning/phases/02-validation-and-diagnostics/02-VALIDATION.md`
        - `.planning/phases/01-contracts-and-manifests/01-CONTEXT.md`
        - `sample_submission.csv`
        - `train_soundscapes_labels.csv`
      </read_first>
      <action>
        Create `src/birdclef/validation/split_contract.py` with a `SplitContract` data structure, a `build_group_id(...)` helper, and a `build_frozen_folds(...)` function that defaults to `n_splits=5` and `seed=20260323`. The contract must encode the canonical group key, the fold count, the fold seed, and the canonical label order reference from Phase 1. Write `data/phase2/fold_contract.json` and `data/phase2/fold_assignments.csv` from the same code path so the splitter and the persisted artifact never diverge.
      </action>
      <acceptance_criteria>
        - `src/birdclef/validation/split_contract.py` contains `def build_group_id(`.
        - `src/birdclef/validation/split_contract.py` contains `def build_frozen_folds(`.
        - `src/birdclef/validation/split_contract.py` contains `n_splits=5`.
        - `data/phase2/fold_contract.json` contains the keys `group_key`, `n_splits`, `seed`, and `label_order_source`.
        - `data/phase2/fold_assignments.csv` contains `group_id` and `fold_id`.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q</command>
        <expected>PASS when the frozen split contract is deterministic and the fold artifact is written exactly once per build.</expected>
      </verification>
    </task>

    <task id="02-01-02" requirement="EVAL-01">
      <name>Add the hard-failing leakage audit</name>
      <read_first>
        - `src/birdclef/validation/split_contract.py`
        - `.planning/phases/02-validation-and-diagnostics/02-CONTEXT.md`
        - `.planning/phases/02-validation-and-diagnostics/02-RESEARCH.md`
        - `.planning/phases/02-validation-and-diagnostics/02-VALIDATION.md`
        - `.planning/phases/01-contracts-and-manifests/01-03-deterministic-manifests.md`
      </read_first>
      <action>
        Create `src/birdclef/validation/leakage_audit.py` with `assert_no_group_overlap(...)`, `assert_soundscape_session_isolated(...)`, and `write_leakage_audit_json(...)`. The audit must inspect the persisted fold assignment, fail with `ValueError` on overlap, and write a JSON summary with `status`, `total_groups`, `total_folds`, and `violations` fields. The audit summary path must be `data/phase2/leakage_audit.json`.
      </action>
      <acceptance_criteria>
        - `src/birdclef/validation/leakage_audit.py` contains `def assert_no_group_overlap(`.
        - `src/birdclef/validation/leakage_audit.py` contains `def assert_soundscape_session_isolated(`.
        - `src/birdclef/validation/leakage_audit.py` contains `ValueError`.
        - `data/phase2/leakage_audit.json` contains `status` and `violations`.
        - Running the split tests fails when a synthetic overlapping group is injected.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q</command>
        <expected>PASS when the overlap audit rejects duplicated groups and isolated sessions remain intact.</expected>
      </verification>
    </task>

    <task id="02-01-03" requirement="EVAL-01">
      <name>Create the Phase 2 split regression tests and shared fixtures</name>
      <read_first>
        - `tests/conftest.py`
        - `tests/phase2/test_split_contract.py`
        - `src/birdclef/validation/split_contract.py`
        - `src/birdclef/validation/leakage_audit.py`
      </read_first>
      <action>
        Add `tests/conftest.py` with fixtures for the repo-root dataset, canonical class order, and synthetic grouped rows. Add `tests/phase2/test_split_contract.py` with tests that prove a 5-fold frozen split is deterministic, that group IDs never cross folds, and that the leakage audit raises on overlap. Keep the fixtures tiny and synthetic so the suite stays under the 30-second feedback target.
      </action>
      <acceptance_criteria>
        - `tests/conftest.py` exists and defines reusable fixtures for the Phase 2 split tests.
        - `tests/phase2/test_split_contract.py` contains tests named for deterministic folds and leakage rejection.
        - `./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q` exits 0.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q</command>
        <expected>PASS when the split contract and leakage audit are both covered by regression tests.</expected>
      </verification>
    </task>
  </tasks>
</plan>

