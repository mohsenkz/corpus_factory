# ACF — Implementation Status (Round 1)

This package implements the Agentic Corpus Factory and the Section-5 harness for
"From Design Choice to Stability Proof." It is written to the **corrected**
theory (constant-step projected SGD, gradient-mapping convergence, hinge Lyapunov
term with `R*_eff`, randomized sigmoid gates, per-agent noise decomposition).

## What is implemented in this round

Core (`acf/core/`)
- `rng.py` — seeded, named RNG streams + **CRN** support for FD replay.
- `paper_info.py` — 14-field `PaperInfo` (extends the repo's 13) + `to_plain_dict`.
- `provenance.py` — append-only JSONL store + `ReplayReader` (Tier-3 substrate).
- `bloom.py` — persistent bloom registry `B_t` for the dedup gate G4.

Gates (`acf/gates/`)
- `base_gate.py` — Definition 3.2 sigmoid gate with **randomized Bernoulli** draw.
- `gates.py` — G1–G3, G5–G7 (Table 2), correct `J_theta={1,2,6,7}`, G6/G7 threshold
  in `tau_j` (Issue-A8), G4 handled in the corpus factory.

Optimization (`acf/optim/`)
- `theta.py` — parameter vector; simplex×box geometry; **λ excluded** (Issue-14).
- `projection.py` — Duchi simplex projection + box clip (Issue-13).
- `finite_diff.py` — FD gradient (eq. 18), `h*`, bias/variance bounds, analytic L (eq. 16).
- `mapek.py` — constant-step projected SGD + gradient mapping (Def. 4.6).
- `lyapunov.py` — E/R/D, hinge `V`, `R*_eff` (Issues 5/6/19), predicted `2b/κ`.

Pipeline (`acf/pipeline/`)
- `corpus_factory.py` — **Algorithm 1** (dedup → randomized gate chain w/ CRN →
  reviewer → audit/quarantine → starvation widening).
- `controller.py` — two-timescale loop, stopping criteria (§3.4), Lyapunov logging.

Agents (`acf/agents/`)
- `scorer_agent.py` — T1–T4 pure + T5 LLM; writes `component_scores`.
- `reviewer_agent.py` — final acceptance **and** G5/G6/G7 judgments (Issue-16).

Backends (`acf/backends/`)
- `llm_backends.py` — DIP Strategy: `LiteLLMBackend` (o3-mini/Llama/Mistral) +
  `MockBackend` (deterministic, injectable `eps_r`/noise for validating Tier-3).
- `embeddings.py` — `HashEmbedder` (offline) + `SentenceTransformerEmbedder`.

Deterministic (`acf/deterministic/`)
- `c4_vector_db.py` — centroid (eq. 1), NN distance for MMR, redundancy matrix.

Evaluation (`acf/eval/`)
- `calibration.py` — `eps_r` + `q_min` with bootstrap CIs + calibration gate.
- `tier3_stability.py` — measure L, σ_g², ε_b (+Δ isolation), c_E, c_R by replay.
- `tier1_metrics/causal_f1.py` — edge-level Causal F1 (eqs. 54–55).

Experiments / tests
- `experiments/run_smoke.py` — full offline end-to-end run on the mock backend,
  emitting a replayable provenance log.
- `tests/test_math_oracle.py` — validates corrected Theorem 4.10 (O(1/T) to a
  bias/variance floor) + projection non-expansiveness.
- `tests/test_purity.py` — RNG reproducibility, CRN replay, gate freq ≈ prob.

## Reuses from the original repo (to be wired in the discovery phase)
`normalized_metadata_tool` (Adapter/C5), `find_pdf_urls_tool` + `download_pdf_tool`
(C2), `pdf_to_text_tool` (C3), `search_paper_tool` (C5), `persistent_priority_queue`
(C1), `scimagojr_2024.db` (journal scores for T4), the CrewAI agents/tasks as
discovery references. The scoring formulas in `score_calculator_tool` are mirrored
in `scorer_agent.py`.

## Not yet built (next rounds, in priority order)
1. **Discovery layer wiring**: real C1/C2/C3/C5 adapters around the repo tools +
   a cached-corpus mode (download once, replay thereafter).
2. **Tier-3 drivers**: B0–B3 failure-mode runners, δ_min sweep, `predicted_equilibrium`
   assembly, Figures 3–4 generators.
3. **Tier-1**: perplexity/QA/hypothesis-score/data-efficiency + 3 baselines +
   Holm-corrected paired bootstrap (Tables 5–6).
4. **Tier-2**: monolithic variant, 12 change scenarios, fault + semantic-fault
   injectors, MD5-replay/live-Jaccard reproducibility (Tables 7–8, 11–12).
5. **Recursive variant** (§5.4.10) and **paper backfill** (`paper/tables.py`,
   `figures.py`, `fill_placeholders.py`).

## How to run (once dependencies are installed)
```
pip install -e .            # numpy/scipy/pydantic/faiss/sentence-transformers/litellm/...
python -m acf.experiments.run_smoke      # offline; writes results/smoke_seed0.jsonl
pytest -q                    # math-oracle + purity tests
```
The smoke run needs **no network and no API keys** (mock backend + hash embedder).
Swapping to a real backbone is one line: `MockBackend(...)` → `LiteLLMBackend("o3-mini")`
and `HashEmbedder()` → `SentenceTransformerEmbedder("BAAI/bge-m3")`.

## Note on results
All Section-5 numbers remain placeholders until real runs execute. The mock
backend produces *internally consistent* numbers (known injected `eps_r`, Δ, σ_g)
so the Tier-3 estimators can be validated against ground truth before real runs.

---

## Round 2 additions (discovery layer + Tier-3 drivers + paper backfill)

**Discovery layer (real 𝒞₁–𝒞₃, 𝒞₅ ported from the repo, wrapped pure):**
- `acf/deterministic/c5_article_collection.py` — Semantic Scholar discovery +
  NormalizeMetadata Adapter (ported from repo `search_paper_tool` +
  `normalized_metedata_tool`), with a deterministic disk `ApiCache` and an
  `offline` mode that enforces the replay regime (cache miss → raise).
- `acf/deterministic/c2_downloader.py` — `LinkFinder` (Unpaywall/DOI.org/PMC,
  ported from `find_pdf_urls_tool`) + `Downloader` (streaming fetch with
  content-type check, ported from `download_pdf_tool`), content-addressed PDF
  cache, and the human-operator fallback (`manual_dir`).
- `acf/deterministic/c3_pdf_parser.py` — PyMuPDF extraction (ported from
  `pdf_to_text_tool`) + section/caption/reference-section structure extraction.
- `acf/deterministic/c1_priority_queue.py` — SQLite queue with the repo's
  schema/status semantics **plus the Rebalancer** (`rebalance`) the repo
  lacked: pure rescoring under θ_t from cached component scores, retraction
  removal.
- `acf/pipeline/discovery.py` — composes 𝒞₅→(𝒞₂→𝒞₃)→𝒞₁ with the T_R schedule,
  reference expansion (d_max), lazy full-text materialization for
  gate-survivors, and the `next_candidate()` / `widen()` callables the
  `Controller` / `Interfaces` already expect.

**Tier-3 drivers (Section 5.4), fully offline on MockBackend:**
- `acf/experiments/run_tier3.py`
  - `run_variant` — one parametrized pipeline run (B0 control; B1 δ_min=0;
    B2 unbounded Θ via projection disable; B3 ε_r=0.55; recursive variant).
  - `run_failure_modes` → **Table 10** (boundedness vs the predicted 2b/κ+0.1).
  - `run_sweep` → **Fig. 4 data**, corrected-theory version: observed
    redundancy R_∞ vs predicted `R*_eff(θ_δ)` (≥10 δ_min points, Issue 22),
    with bootstrap-CI Pearson r and MAE.
  - `measure_constants_from_run` → **Table 9** (L̂, ε̂_r, q̂_min, σ̂_g², ε̂_b with
    Δ_scorer/Δ_MAPEK split, ĉ_E/ĉ_R, predicted 2b/κ), via the existing
    `tier3_stability` + `calibration` estimators.
  - `run_recursive_comparison` → **§5.4.10** Welch t-test.

**Paper backfill:**
- `acf/paper/tables.py` — emits LaTeX for Table 9, Table 10, and the 5.4.10
  sentence from the driver JSON (replaces the `[fill]` cells).
- `acf/paper/figures.py` — Fig. 3 (V(x_t) mean+95% band + predicted line) and
  Fig. 4 (R_∞ vs R*_eff panel + V_∞ panel), read only from logs/JSON.

**Reviewer:** added `accept_full_text` for the real-data two-stage ingestion
(abstract-stage cached decision superseded by the full-text decision).

### How to run (once you have the deps)
```
pip install --break-system-packages -e .        # or: pip install -r requirements
python -m acf.experiments.run_smoke              # end-to-end mock pipeline -> results/smoke_seed0.jsonl
python -m acf.experiments.run_tier3 all          # Tables 9/10, Fig 3/4 data, recursive
python -c "from acf.paper.figures import fig3_lyapunov, fig4_sensitivity; print(fig3_lyapunov()); print(fig4_sensitivity())"
python -c "from acf.paper.tables import table9_constants, table10_failure_modes; print(table9_constants()); print(table10_failure_modes())"
```

### NOT yet built (next rounds)
- Tier 1: perplexity/QA/hypothesis-score/data-efficiency + 3 baselines + Holm
  paired bootstrap (Tables 5–6). `causal_f1.py` exists; the rest of Tier 1 does not.
- Tier 2: monolithic variant, 12 change scenarios, fault + SF1–SF3 injectors,
  MD5-replay/live-Jaccard (Tables 7–8, 11–12).
- `experiments/run_all.py` one-command reproduction and `paper/fill_placeholders.py`
  that writes computed values back into the `.tex`.
- Real-backbone (o3-mini / Llama / Mistral) config + LoRA fine-tune for perplexity.

### Status
All Round-2 modules compile and import against the Round-1 package (verified
import-only; pipeline not executed here, per your instruction). The two open
scope items that still need your call: real corpus snapshot vs mock for the
headline numbers, and whether Tier-2 timing columns are scripted or run by
human developers.
