---
phase: 02
plan: 02-03
slug: diagnostics-and-reporting
status: drafted
wave: 3
depends_on:
  - 02-02
files_modified:
  - src/birdclef/diagnostics/reporting.py
  - tests/phase2/test_diagnostics.py
  - data/phase2/diagnostics/diagnostics.md
  - data/phase2/diagnostics/class_metrics.csv
  - data/phase2/diagnostics/rare_species_metrics.csv
  - data/phase2/diagnostics/taxon_metrics.csv
  - data/phase2/diagnostics/soundscape_slice_metrics.csv
  - data/phase2/diagnostics/diagnostics_bundle.json
autonomous: true
requirements:
  - EVAL-04
validation_commands:
  - ./venv/bin/python -m pytest tests/phase2/test_diagnostics.py -q
source_docs:
  - .planning/phases/02-validation-and-diagnostics/02-CONTEXT.md
  - .planning/phases/02-validation-and-diagnostics/02-RESEARCH.md
  - .planning/phases/02-validation-and-diagnostics/02-VALIDATION.md
  - .planning/phases/02-validation-and-diagnostics/02-02-scorer-parity-and-oof-artifacts-PLAN.md
---

# Diagnostics and Reporting Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Transform the persisted Phase 2 OOF bundle into repeatable diagnostics that explain where performance collapses, with dedicated emphasis on rare species, taxon groupings, and soundscape slices.

**Architecture:** Read the frozen OOF bundle and Phase 1 label registry, derive per-class and slice-level summaries from the same source of truth, then write both a human-readable markdown report and machine-readable tables under `data/phase2/diagnostics/`.

**Tech Stack:** Python 3.10, `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `pytest`.

---

<plan>
  <must_haves>
    <item>The diagnostics must consume the persisted OOF bundle rather than recomputing predictions or re-reading model code.</item>
    <item>The report must include per-class, rare-species, taxon, and soundscape-slice views in both machine-readable and human-readable form.</item>
    <item>Rare-species emphasis must be deterministic; use the Phase 1 label registry and a fixed low-support rule rather than an ad hoc manual list.</item>
    <item>The diagnostics artifact bundle must have stable file names so later phases can load it without path discovery logic.</item>
    <item>The report must remain compact enough to inspect in a terminal while still being detailed enough to explain failure modes.</item>
  </must_haves>

  <tasks>
    <task id="02-03-01" requirement="EVAL-04">
      <name>Build the diagnostics aggregation layer</name>
      <read_first>
        - `.planning/phases/02-validation-and-diagnostics/02-CONTEXT.md`
        - `.planning/phases/02-validation-and-diagnostics/02-RESEARCH.md`
        - `.planning/phases/02-validation-and-diagnostics/02-VALIDATION.md`
        - `.planning/phases/02-validation-and-diagnostics/02-02-scorer-parity-and-oof-artifacts-PLAN.md`
        - `.planning/phases/01-contracts-and-manifests/01-CONTEXT.md`
        - `.planning/phases/01-contracts-and-manifests/01-RESEARCH.md`
        - `taxonomy.csv`
        - `train_soundscapes_labels.csv`
      </read_first>
      <action>
        Create `src/birdclef/diagnostics/reporting.py` with `build_diagnostics_bundle(...)` that reads the Phase 2 OOF bundle, joins the canonical label registry, and emits `class_metrics.csv`, `rare_species_metrics.csv`, `taxon_metrics.csv`, and `soundscape_slice_metrics.csv`. Define rare species as labels with training support `<= 10` positives in the Phase 1 registry or manifest-derived counts, and make that threshold a named constant in the module.
      </action>
      <acceptance_criteria>
        - `src/birdclef/diagnostics/reporting.py` contains `def build_diagnostics_bundle(`.
        - `src/birdclef/diagnostics/reporting.py` contains the constant `RARE_SPECIES_MAX_POSITIVES = 10`.
        - `data/phase2/diagnostics/class_metrics.csv` exists and includes `primary_label`, `roc_auc`, and `support`.
        - `data/phase2/diagnostics/rare_species_metrics.csv` exists and only contains labels at or below the rare-species threshold.
        - `data/phase2/diagnostics/taxon_metrics.csv` and `data/phase2/diagnostics/soundscape_slice_metrics.csv` exist.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_diagnostics.py -q</command>
        <expected>PASS when the diagnostics tables are generated from the OOF bundle and the rare-species slice is deterministic.</expected>
      </verification>
    </task>

    <task id="02-03-02" requirement="EVAL-04">
      <name>Render the human-readable diagnostics report</name>
      <read_first>
        - `src/birdclef/diagnostics/reporting.py`
        - `.planning/phases/02-validation-and-diagnostics/02-CONTEXT.md`
        - `.planning/phases/02-validation-and-diagnostics/02-RESEARCH.md`
        - `.planning/phases/02-validation-and-diagnostics/02-VALIDATION.md`
        - `.planning/phases/02-validation-and-diagnostics/02-02-scorer-parity-and-oof-artifacts-PLAN.md`
      </read_first>
      <action>
        Add a markdown renderer in `src/birdclef/diagnostics/reporting.py` that writes `data/phase2/diagnostics/diagnostics.md` with these exact sections: `Overview`, `Per-Class`, `Rare Species`, `Taxon`, `Soundscape Slices`, `Blockers`, and `Next Checks`. The report must summarize the same tables written to CSV and include the frozen fold contract identifier plus the OOF bundle identifier at the top.
      </action>
      <acceptance_criteria>
        - `data/phase2/diagnostics/diagnostics.md` exists.
        - `diagnostics.md` contains the headings `Per-Class`, `Rare Species`, `Taxon`, and `Soundscape Slices`.
        - `diagnostics.md` contains `fold_contract_id` and `oof_bundle_id`.
        - The markdown report is derived from the same tables written to CSV, not from duplicated calculations.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_diagnostics.py -q</command>
        <expected>PASS when the human-readable report matches the machine-readable diagnostics bundle.</expected>
      </verification>
    </task>

    <task id="02-03-03" requirement="EVAL-04">
      <name>Add diagnostics regression tests and bundle manifest</name>
      <read_first>
        - `tests/conftest.py`
        - `tests/phase2/test_diagnostics.py`
        - `src/birdclef/diagnostics/reporting.py`
        - `src/birdclef/validation/oof_store.py`
      </read_first>
      <action>
        Create `tests/phase2/test_diagnostics.py` with regression tests that confirm the markdown headings exist, that the rare-species table is a strict subset of the class metrics table, and that the bundle manifest lists every diagnostics file with a stable path. Write `data/phase2/diagnostics/diagnostics_bundle.json` to enumerate the generated report and table paths.
      </action>
      <acceptance_criteria>
        - `tests/phase2/test_diagnostics.py` contains tests for report headings and rare-species subset behavior.
        - `data/phase2/diagnostics/diagnostics_bundle.json` exists and lists all diagnostics artifacts.
        - `./venv/bin/python -m pytest tests/phase2/test_diagnostics.py -q` exits 0.
      </acceptance_criteria>
      <verification>
        <command>./venv/bin/python -m pytest tests/phase2/test_diagnostics.py -q</command>
        <expected>PASS when the diagnostics bundle is complete and the report structure is stable.</expected>
      </verification>
    </task>
  </tasks>
</plan>

