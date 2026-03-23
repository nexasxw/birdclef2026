---
phase: 02
slug: validation-and-diagnostics
status: drafted
nyquist_compliant: true
wave_0_complete: false
created: 2026-03-23
---

# Phase 2 - Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 9.0.2 |
| **Config file** | `none - no pytest config or source test files exist in the current snapshot` |
| **Quick run command** | `./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q` |
| **Full suite command** | `./venv/bin/python -m pytest tests/phase2 -q` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- After every task commit: run the targeted test file for that task.
- After every plan wave: run `./venv/bin/python -m pytest tests/phase2 -q`.
- Before `$gsd-verify-work`: full suite must be green.
- Max feedback latency: 30 seconds.

---

## Phase Requirements -> Test Map

| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|--------------|
| EVAL-01 | Grouped fold assignment prevents leakage across related recordings, sites, and soundscape windows | unit | `./venv/bin/python -m pytest tests/phase2/test_split_contract.py -q` | ❌ W0 |
| EVAL-02 | OOF scoring matches macro ROC-AUC contract | unit | `./venv/bin/python -m pytest tests/phase2/test_scorer_contract.py -q` | ❌ W0 |
| EVAL-03 | OOF logits, probabilities, labels, fold IDs, and metadata persist cleanly | unit | `./venv/bin/python -m pytest tests/phase2/test_oof_artifacts.py -q` | ❌ W0 |
| EVAL-04 | Per-class, rare-species, taxon, and soundscape-slice diagnostics are generated | unit | `./venv/bin/python -m pytest tests/phase2/test_diagnostics.py -q` | ❌ W0 |

---

## Wave 0 Gaps

- `tests/phase2/test_split_contract.py` - leakage checks and frozen fold contract.
- `tests/phase2/test_scorer_contract.py` - macro ROC-AUC parity and support checks.
- `tests/phase2/test_oof_artifacts.py` - OOF persistence and metadata bundle checks.
- `tests/phase2/test_diagnostics.py` - per-class and rare-species diagnostics checks.
- `tests/conftest.py` or equivalent fixture module - shared dataset and artifact helpers.
- Dependency addition for `scikit-learn==1.8.0` - required for splitter and scorer APIs.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| None | - | All Phase 2 behaviors can be covered by deterministic file, schema, and metric checks | - |

---

## Validation Sign-Off

- [ ] All tasks have automated verify commands or Wave 0 dependencies.
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify.
- [ ] Wave 0 covers all missing references.
- [ ] No watch-mode flags.
- [ ] Feedback latency < 30s.
- [ ] `nyquist_compliant: true` set in frontmatter.

**Approval:** pending

