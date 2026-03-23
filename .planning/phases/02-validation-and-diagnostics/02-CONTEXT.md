# Phase 2: Validation and Diagnostics - Context

**Gathered:** 2026-03-23
**Status:** Ready for planning

<domain>
## Phase Boundary

Create the offline evaluation system that prevents leakage and makes model comparisons trustworthy.

</domain>

<decisions>
## Implementation Decisions

### Split strategy and leakage guards
- **D-01:** Use strict grouping that keeps related recordings, location/site context, and soundscape session boundaries together when forming folds.
- **D-02:** Keep labeled soundscape windows from the same source file in the same fold.
- **D-03:** Freeze the validation split contract once generated so experiments compare against the same fold assignments.
- **D-04:** Add a hard-failing leakage audit that stops execution when overlap or grouping violations are detected.

### Scoring contract
- **D-05:** Match the competition macro ROC-AUC contract as closely as possible.
- **D-06:** Support thresholded metrics only as diagnostics, not as the primary optimization target.
- **D-07:** Treat scorer parity as a hard requirement; fail when the local contract diverges from the competition contract.
- **D-08:** Make the scorer reusable by later phases so baseline and refinement stages share one evaluation definition.

### OOF artifact shape
- **D-09:** Persist logits, probabilities, and labels for each experiment.
- **D-10:** Persist fold assignments alongside OOF outputs.
- **D-11:** Use a mixed artifact format: CSV for summaries and Parquet for dense outputs.
- **D-12:** Write experiment metadata alongside predictions, including manifest/config context needed to reproduce the run.

### Diagnostics depth
- **D-13:** Produce summary plus per-class, rare-species, taxon, and soundscape-slice diagnostics.
- **D-14:** Give rare-species behavior dedicated first-class emphasis in the reporting output.
- **D-15:** Emit diagnostics in a machine-readable form as well as a human-readable report.
- **D-16:** Produce repeatable report artifacts that later phases can consume directly.

### the agent's Discretion
- Exact file naming for fold artifacts, OOF outputs, and diagnostic reports.
- Exact table layout and rendering style for the human-readable diagnostics.
- Any threshold selection helpers or plotting details that do not change the locked scorer contract.

</decisions>

<specifics>
## Specific Ideas

- Freeze the split contract so Phase 3 and Phase 4 can reuse the same validation discipline without re-deciding grouping behavior.
- Keep diagnostics rich enough to explain rare-species failure modes without turning Phase 2 into a modeling phase.

</specifics>

<canonical_refs>
## Canonical References

### Requirements and roadmap
- `.planning/REQUIREMENTS.md` — Defines EVAL-01 through EVAL-04, which Phase 2 must satisfy.
- `.planning/ROADMAP.md` — Locks the Phase 2 boundary and the milestone ordering.

### Phase 1 context and artifacts
- `.planning/phases/01-contracts-and-manifests/01-CONTEXT.md` — Locks canonical label order, metadata joins, and deterministic 5-second window semantics.
- `.planning/phases/01-contracts-and-manifests/01-RESEARCH.md` — Background on the data-contract decisions that Phase 2 must respect.
- `.planning/phases/01-contracts-and-manifests/01-VALIDATION.md` — Phase 1 validation expectations and failure behavior.
- `.planning/phases/01-contracts-and-manifests/01-VERIFICATION.md` — What was actually validated in Phase 1 and what downstream phases inherit.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `sample_submission.csv`: canonical class order and competition row shape for evaluation alignment.
- `train_soundscapes_labels.csv`: labeled soundscape window semantics that should influence grouping and leakage checks.
- `.planning/phases/01-contracts-and-manifests/01-01-normalized-ingest-registry.md`: existing normalized metadata and label registry decisions that Phase 2 should consume.
- `.planning/phases/01-contracts-and-manifests/01-03-deterministic-manifests.md`: deterministic 5-second manifest rules that Phase 2 split logic must respect.

### Established Patterns
- Phase 1 established a fail-fast contract style for schema and label mismatches; Phase 2 should mirror that posture for leakage and scorer parity.
- The repository currently exposes planning artifacts and dataset files, but no readable Python source under `src/birdclef/` is available in the workspace snapshot; Phase 2 planning should assume new evaluation modules will be created or restored.

### Integration Points
- Fold assignment will consume the canonical metadata and manifest semantics defined in Phase 1.
- OOF persistence will feed Phase 3 baseline training and Phase 4 refinement analysis.
- Diagnostics output should remain compatible with later model-selection and packaging phases.

</code_context>

<deferred>
## Deferred Ideas

None — discussion stayed within the Phase 2 validation and diagnostics boundary.

</deferred>

---

*Phase: 02-validation-and-diagnostics*
*Context gathered: 2026-03-23*
