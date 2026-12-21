# Changelog

All notable changes to `views-pipeline-core`.

This file did not exist before 3.0.0. It exists now because 3.0.0 is a major release and
without it the only record of what broke would have been a commit log.

`git log 2.3.0..development --no-merges` counts **185 commits**, of which **16 carry the
conventional-commit `!` breaking marker**. This changelog lists **13** consumer-facing
breaking entries: two of the sixteen are not consumer-visible (adopting views-evaluation
0.5.0, superseded days later by the `^1.0.0` floor; and a documentation-only ADR
amendment), and one entry below covers two commits. Precedent and rationale: `views-evaluation/CHANGELOG.md`, created
for the same reason after their 0.4.0 shipped breaking changes unannounced.

Format follows [Keep a Changelog](https://keepachangelog.com/); this project uses
[semantic versioning](https://semver.org/).

> **Baseline note.** The previous published release is **2.3.0** (PyPI, 2026-05-18).
> **There is no 2.3.1.** A 2.3.1 tag and GitHub Release were created the same day, and the
> publish workflow *did* run — it failed its own version guard, because `pyproject.toml` at
> that commit still read `2.3.0`. The Release was reverted to a draft and the tag has now
> been deleted. Nothing was ever uploaded to PyPI under that number.

---

## [3.7.0] — 2026-12-21

### Added
- **Two file categories for the FAO death tables** (#657): `FileMetadata` accepts
  `historical_country` and `historical_admin1` beside `forecast` and `historical`. The four
  live in one closed tuple, `FILE_CATEGORIES`, in `modules/datastore/datastore.py`. Any other
  value is still refused before the upload, and the message lists the four. Written by
  views-postprocessing (its #384), read by views-faoapi (its #812). ADR-046 §6 records the
  table of categories.

### Removed
- **Three unused pieces** (#633): the `DataFetchStrategy` protocol in `types.py`, which was
  declared and never wired in, and the file helpers `save_arrow_parquet` and
  `generate_evaluation_report_name`. No caller in the organisation; not in the
  public-surface snapshot.
- **Eight wandb helper functions that nothing called** (#632), from
  `views_pipeline_core.modules.wandb`: `add_wandb_metrics`, `wandb_alert`,
  `timestamp_to_date`, `format_evaluation_dict`, `format_metadata_dict`, `get_latest_run`,
  `get_run_by_timestamp` and the private `_fetch_qualifying_runs`. `WandBModule` has its own
  alert and metric methods; the run lookups were for a report path that now reads the saved
  evaluation frame. `log_wandb_log_dict` and the four functions it uses stay: the evaluation
  step calls them. Not in the public-surface snapshot; no caller in the organisation.
- **Nine Appwrite and datastore methods that nothing on the platform called** (#635), and the
  unused Appwrite `Users` service handle. On `AppWriteFileModule`: `upload_file_from_bytes`,
  `upload_file_from_bytes_with_metadata`, `list_buckets`, `debug_collection_attributes`,
  `get_user_preferences`. On `DatastoreModule`: `upload_predictions` (deprecated; use
  `upload_data`, same arguments), `update_prediction_metadata`, `delete_prediction`,
  `list_all_predictions`. Checked against every repository in the organisation; views-faoapi
  and views-crafdapi confirmed they use their own copies.
  With them went code only they used: `_build_metadata_document` (closing #587: one
  metadata document builder remains) and the `file_bytes` argument of the private hash
  helper. **Not a major:** none of these names is in the public-surface snapshot, and no
  caller exists in any repository of the organisation; same reasoning as the 3.3.0 removal
  (#512). Removed without a deprecation cycle, on the maintainer's decision (2026-11-27).

## [3.6.0] — 2026-11-25

The delivery moves to Appwrite's TablesDB API (epic #599). Needed for the CRAF'd launch: a key
created in a per-audience Appwrite project after the TablesDB rename holds only `rows.*` /
`tables.*` scopes, and the old `databases.*` API refuses it.

### Changed
- **The delivery's metadata calls use TablesDB** (#604): the metadata search, the hash
  lookup, the metadata update and write, the orphan deletes, the upload preflight and the
  debug listing (`list_rows`, `create_row`, `update_row`, `delete_row`, `list_tables`,
  `list_columns`). **The written row is unchanged** (the same 13 columns), and so is
  `DatastoreModule`'s `data={"documents", "total"}` envelope. Readers on the old API, such
  as views-faoapi, read the same rows.
- **A failed database call carries a classified code** (#603, ADR-071): HTTP 401/403 →
  `UNAUTHORIZED`; a missing database, collection or table → `CONTAINER_NOT_FOUND`; anything
  else → the server's own type. `NOT_FOUND` now means only "the listing matched nothing", so
  a refused key can no longer read as "no duplicate" and upload a second copy. The log names
  the database, collection, HTTP status and server type.
- **The run name uses the highest `X.Y.Z` release tag**, compared as numbers (#612,
  ADR-070). Before, a string sort picked views-models' `backup/...` tag.

### Not in this release
- The provisioner, the audit package and the FAO wipe tool still call `databases.*`
  (#605, #606). **Creating or repairing a table with a post-rename key still needs them.**
- The column-check preflight (#480) was left out; design notes are on #620.

## [3.5.0] — 2026-11-12

Appwrite bring-up for a per-audience project. þing-04 S17 (#480, PR #586).

### Added

- **The provisioner declares the whole delivery document's schema.**
  `DELIVERY_METADATA_ATTRIBUTES` adds the six fields `FileMetadata.to_dict()` contributes
  — `loa`, `name`, `type`, `targets`, `category`, `description` — to the seven fixed ones,
  and `ensure_attributes` creates the declared set whatever payload it is given. Before
  this, `ensure-collection` against an **empty** project produced a collection carrying
  seven attributes while every delivery document carries thirteen, so a new project's first
  delivery uploaded its file and then failed `Unknown attribute: loa` on the document,
  leaving an orphan in the bucket. On the shared production collection it never showed,
  because the other six were created years ago by write-time inference that #331 removed.
- **`DECLARED_INDEXES`** — key indexes on `fileId` and `file_hash`, which the delivery
  queries by equality, plus a compound index on `(category, type, name)` from
  views-crafdapi's measured serving queries. Nothing in this repository had ever created an
  Appwrite index, while the platform key has carried `indexes.read`/`indexes.write` all
  along. The column order is load-bearing: the consumer also queries `{category, type}`
  without `name`, which can only use the index if those two are its leftmost prefix. Its
  `lengths` are a ceiling rather than tuning — three `string(255)` columns are 3060 bytes
  of key against InnoDB's limit, which is 3072 at a 16K page size and 1536 at 8K.
- **`ensure_attributes` waits for the attributes to become usable.** Appwrite creates them
  asynchronously and rejects a document referencing one still building. This module used to
  report success as soon as the creates were accepted — harmless while every collection's
  attributes predated every delivery by years, and a straight reintroduction of
  `Unknown attribute: loa` now that they are created seconds before the first delivery. A
  missing `status` field is treated as available, so the wait cannot invent a failure.

### Changed

- **`FileMetadata` refuses a `description` over 255 characters**, raising `ValueError` at
  construction. The collection's attribute was already 255, so an over-long description
  previously failed the document write **after** the file had been uploaded — the same
  orphaned-file shape, from a different field. The refusal now happens before the upload.
  **This is the only consumer-visible behaviour change in this release**: a caller passing
  a longer description used to get a late `PARTIAL_SUCCESS`, and now gets an early
  `ValueError`. views-models confirmed zero exposure (no `FileMetadata` construction, no
  `upload_data` call sites).
- `ensure_bucket` returns a failure when its metadata database cannot be created, instead
  of reporting `OK (CREATED)` with no database behind the bucket.

### Fixed

- **C-238** — `ensure_bucket` passed `(bucket_name, database_id)` into a signature reading
  `(database_id, database_name)`, so it ensured a database whose id was the *bucket's
  name*. Invisible against the shared project where the real database already exists;
  against an empty one it creates a junk database beside the real one.
- **The endpoint in every example was wrong** — nineteen occurrences of
  `https://cloud.appwrite.io/v1` where the platform coordinate registry says
  `https://fra.cloud.appwrite.io/v1`. None was a code default. ADR-061 additionally cited a
  docstring example as "our default" in a security argument; there is no default, the
  endpoint is required from the environment.
- **Documented `filters=` examples named attributes that do not exist.** Several used
  `"model"`, which is not an attribute of the metadata collection — the field is `name` —
  and `get_predictions_by_metadata` passes a filter key straight into `Query.equal`, so a
  consumer copying the example queried a column that does not exist. Also removed `loa`
  from filter examples: a real attribute, but absent from the platform seam contract's
  filterable set, carrying no index, and queried by no consumer.

### Notes for consumers

- **No API was removed and no signature changed.** A caller that provisions with the
  sanctioned CLI gets a usable collection where it previously got a half-built one; a
  caller that does nothing is unaffected.
- The new indexes and the readiness wait take effect only when `ensure-collection` is run.
  Existing collections are not altered by installing this version.

## [3.4.0] — 2026-11-02

### Changed

- **`views-frames` is floored at 3.0.0** (`views-frames = ">=3.0.0,<4.0.0"`; #580, their
  ADR-030). 3.0.0 fixes reconciliation **silently dropping a country's fatalities when its
  grid is all zeros in a draw**. On the first real `chrome_box` run that was **4.023% /
  7.321% / 2.943%** of cm fatality mass across the three targets (views-frames#283;
  investigated here in #579, which found the cause was theirs and that this package neither
  creates nor conceals it). Empty draws now borrow a donor draw's spatial pattern from the
  same `(time, country)`.

  **A floor, not a widened ceiling, and the distinction is the point.** This package runs
  the reconciliation, so a permissive `>=1.10.2,<4` would resolve to 1.x in exactly the
  environments that matter and return the mass loss with no signal — register **C-346**.
  Refusing to install beats installing silently unfixed.

  **For operators — ordering is load-bearing.** views-baseline must be on PyPI admitting
  `views-frames<4` *before* this is installed anywhere. Measured 2026-11-02: `pip install
  views-baseline 'views-frames>=3.0.0'` is `ResolutionImpossible` against baseline 1.0.2's
  `<2`, so in a mixed environment pip does not error — it **backtracks to pipeline-core
  3.3.5**, which still admits `views-frames<3`, and the environment looks healthy while
  running the unfixed reconciliation. The same backtrack exists one level up: views-models'
  ensembles declare `views-pipeline-core>=3.3.5,<4.0.0`, which admits either, so flooring
  them at `>=3.4.0` is what makes the adoption loud there (views-models#659).

  Measured, not read: the full suite on 3.0.0 in a fresh 3.11 venv —
  **2908 passed, 43 skipped, 9 xfailed** on a clean checkout with no siblings — and no code
  or test change was required beyond the log field below.
  Neither `test_point_and_versions_sum_to_country_totals` nor `test_zeros_preserved` moved,
  for the reason #579 documented: no fixture here can build an all-zero draw.

- **`reconcile_frames` logs `filled_draws`** — the number of draws that needed a donor
  pattern — on the line it already emits. Summed across the per-time chunks, because
  `reconcile_result` reports per call and this function makes one call per time step; a
  per-chunk count reported as-is would understate the fill by the length of the horizon.
  Read as a plain attribute with no `getattr` default, so a views-frames below 3.0.0 raises
  instead of reporting a zero indistinguishable from "nothing needed filling". #579 found
  that nothing anywhere reported this; this is the cheapest place it becomes visible.

### Note

- **A new `ValueError` can now surface from a forecast run**, raised inside views-frames
  when a `(time, country)` group has a positive country value and no draw has any grid mass
  at all, so there is no donor to borrow from. It names the time and the country, and it is
  deliberately **not** caught here. `_execute_model_forecasting` re-raises it as a
  `PipelineException` carrying the full traceback, as it does every exception — so the
  message survives, the type does not. It did not occur on the 2026-10-30 archive, where
  every empty draw had at least ten donors.

## [3.3.5] — 2026-10-29

### Fixed

- **A country partner's PredictionFrame forecast is no longer reported as missing** (#562).
  `cm_forecast_loader.load_cm_frame` located the forecast with the DataFrame-tier finder only,
  while its sole production caller is `PredictionFrameEnsembleManager` — so the wrong tier sat
  at the one seam where only the PredictionFrame tier can arrive. **One defect, two symptoms:**
  a PF *ensemble* partner writes `predictions_{run_type}_{ts}/{target}/` directories and no
  parquet, so the census came back empty and reconciliation refused with "no local forecast
  found" about a forecast that was on disk and readable; a PF *model* partner writes per-target
  parquets, so the unfiltered `paths[0]` returned the alphabetically-last target's file and
  reconciliation refused with "no `pred_X` column". Both were reproduced locally before the fix.

  The loader now searches both layouts, prefers the PredictionFrame directory when present
  (the only selection correct for both partner shapes), accepts a target with or without the
  `pred_` prefix on either branch, logs the artefact and tier it actually read, and refuses by
  naming the directory searched and both patterns rather than only its conclusion. When the
  located run does not carry the requested target it lists the targets that run does carry and
  refuses, rather than reaching back to an older run that happens to have it.

  Standing rule recorded as **ADR-069** — *locating a foreign model's artefact must span every
  layout that could have written it* — with the number collision flagged: #562's body cites
  "ADR-025" meaning **views-models'** ADR-025, not this repo's (Input Drift Detection Logging).
  Two CIC claims that asserted the invariant the code violated are corrected.

  **Known limits, stated rather than implied.** Cross-tier recency is not handled: a partner
  flipped from `prediction_frame` to `dataframe` and re-run will have its stale PF directory
  preferred, mitigated only by the new INFO line naming the artefact read. The spatial level is
  still supplied as the literal `"cm"` on both branches, because the on-disk layout does not
  persist one — unchanged from before, and not verified.

## [3.3.4] — 2026-09-29

### Fixed

- **An Appwrite upload no longer reports success having written nothing**
  (`modules/appwrite/file.py`; #551). Deduplication keyed on **content hash alone** and
  never compared the **filename**, while every consumer of that store — views-faoapi's
  resolver, views-postprocessing, and the manifests this repo writes — resolves an
  artefact **by name**. On a hash hit the uploader returned `success=True` with the
  *pre-existing* file's id, and the file the caller named was never written.

  **It broke the first `rusty_bucket` FAO delivery** on 2026-09-29. The gid→GAUL sidecar
  is run-independent by construction, so its bytes matched run-0's from August; the
  upload was skipped, the log said
  `uploaded rusty_bucket_forecasting_20260929_172325__sidecar.parquet`, and storage still
  held only `..._20260727_095355__sidecar.parquet` — `createdAt == updatedAt` to the
  millisecond. The manifest then named a file that did not exist and views-faoapi refused
  the run, correctly. **Permanent, not a one-off:** that file's hash matches the previous
  run's on every delivery, including the production run.

  Both dedup sites now require the stored name to equal the requested one.
  A hash match under a different name is a different artefact that happens to have
  identical bytes; the other artefact's record is left untouched, since updating it moves
  its provenance onto this run and deleting it makes it unfindable. A record with **no**
  stored name is not treated as a match either — on a partner-visible store the safe
  reading of "cannot tell" is to upload, because a redundant copy is recoverable and a
  manifest naming a file that does not exist is not. That also covers every metadata
  document written before this change.

  Register **C-94**'s shape, new instance: *manifest-last protects against a run that
  stops early; it does not protect against an upload that returns success having written
  nothing.* A guard asking "did I get a file id back?" passes here.

  **The lookup had to change too, and review found that — not the comparison.**
  `check_file_exists_by_hash` asked for `Query.limit(1)` with no ordering, which was sound
  while it only answered *does a duplicate exist* (`total` reports over the whole match).
  Comparing names made it false: **a hash is not unique in this collection by
  construction**, since a run-independent artefact has identical bytes every delivery, so
  after N runs N documents share one hash under N names and one came back arbitrarily. A
  correct comparison against the wrong document still gives the wrong answer — dedup would
  have stayed dead for exactly the artefact that caused #551, silently, while the reported
  symptom looked fixed. The lookup now reads a page of hash matches and selects by name,
  filtered in Python because no index is declared on `filename` (views-faoapi and
  views-postprocessing independently landed on the same approach). A truncated page logs
  rather than asserting absence. The new `filename` parameter is **last** in the
  signature: all three call sites pass the container arguments positionally.

  **Mutation-checked, and two rounds of guards were insufficient.** A substring comparison
  in place of equality passed all 40 tests, because the fixtures used names too dissimilar
  to tell apart — while the real names share `rusty_bucket_forecasting_` and differ only in
  a timestamp. Then, with the lookup fixed, *removing the wiring between the two layers*
  passed all 45: the name comparison masks a regression in the query, leaving behaviour
  safe and dedup dead. Both gaps now have a test — one at the production name shape, one
  end-to-end with several documents on one hash.

  **This fixes the defect in THIS repo, not on the platform.** views-faoapi carries its
  own `check_file_exists_by_hash` (`managers/appwrite/metadata.py`) with the same
  hash-only lookup and no name comparison — the two copies share an ancestor, down to the
  same `# <-- CHANGED from "FOUND" to "FOUND_BY_HASH"` comment, and have drifted since.
  Verified: `filename` appears there only as a schema attribute, never in a comparison.
  It is behind on a second fix too — its lookup still calls
  `create_metadata_collection_if_not_exists` before searching, the read-with-a-write's
  side effect this repo removed in register C-233. Whether its upload paths are live, and
  whether they can ever write an artefact whose bytes match an existing one under another
  name, is theirs to judge. **Recorded so that nobody reads "uploads can no longer report
  success having written nothing" as a statement about the platform** — that sentence is
  true here and false one repository over, and assuming otherwise is the same mistake the
  old `limit(1)` comment made: correct when written, silently falsified later.

  **Deliberately not decided here:** ADR-013 §4.2 requires one sidecar *per run* for a
  file that cannot vary by run, so this fix stores one copy per distinct name — obeying
  the contract. Whether the contract should instead be a single sidecar versioned by GAUL
  edition spans four repositories and is not this change's to settle.

## [3.3.3] — 2026-09-29

**Identical in content to 3.3.2. Released only because 3.3.2 could not be completed on PyPI.**

Publishing 3.3.2 on 2026-09-29 failed part-way: PyPI returned `Error connecting to
repository` after both artefacts had reached 100%. The sdist committed; **the wheel did
not**, leaving 3.3.2 on the index as a source-only release. A PyPI filename can never be
reused, so the missing wheel cannot be added to 3.3.2 — and the publish workflow's version
guard (`assert new > latest`) correctly refuses to republish a version the index already
reports. 3.3.2 is therefore permanent and incomplete.

**Install 3.3.3, not 3.3.2.** 3.3.2 will install — pip builds it from source — but any
environment that installs with `--only-binary` or without build tooling cannot use it.
Everything below under **[3.3.2]** is what this release contains.

Two things changed in the pipeline as a result, so the next flake costs nothing:

- `publish_package.yml` now publishes with `--skip-existing`, so a re-run uploads exactly
  what is missing instead of dying on the file that already uploaded.
- That flag does not help when the *version guard* has already seen the partial version on
  the index, which is what happened here. Recovering a partial upload without burning a
  version number needs the guard to distinguish "this version is fully published" from
  "this version exists" — recorded as **#548**.

## [3.3.2] — 2026-09-29 (INCOMPLETE ON PyPI — sdist only; use 3.3.3)

### Fixed

- **The sampled-forecast publish no longer offers the partner-visible store a target the
  wire cannot name** (`managers/ensemble/prediction_frame_ensemble.py::_forecast_ensemble`;
  #536). Since PR #422 (register C-132) `ctx.targets` has been `combined_targets()` —
  regression **and** classification — so a `rusty_bucket` forecast with
  `--prediction_store` published three `(run, target)` legs and then raised
  `ValueError: No wire-name mapping for internal target 'by_sb_best'`, **with those three
  already committed and nothing rolled back** (ADR-013 §3.2 is manifest-last, not
  two-phase). Reproduced before the fix against the in-memory datastore: three shards and
  three manifests committed, then the raise. Every target is still pooled, saved locally
  and returned; only publishing is filtered, and the withheld set is named at INFO.

  **Why the filter is on names and not on count.** views-faoapi resolves a served name by
  tokenising (`series_of`), so `pred_lr_ged_sb` and `pred_cls_ged_sb` both resolve to the
  stem `sb` and **neither raises**. A positional `[:3]` would be correct only by luck of
  ordering, and one upstream reorder would publish classification values to the UN under
  the fatality column names, silently. The publishable set is therefore **derived** from
  `INTERNAL_TO_WIRE_TARGET`, which is §7a's declared vocabulary — not restated as a
  prefix or a copied list. A `startswith("lr_")` filter passed every other test in the
  publisher suite, so `test_a_target_outside_the_wire_vocabulary_is_never_offered_to_the_store`
  now carries an `lr_`-prefixed unmapped target as the discriminator.

  **This does not narrow what FAO receives.** ADR-025's served schema is 6 identity +
  3 series × 10 columns, with no column a probability channel could occupy, and
  `views-models/deliveries/un_fao.py` independently declares the same three. Adding a
  target to the wire remains §7a's deliberate procedure — one mapping entry plus
  views-postprocessing's expected-target-set — not a config edit.

  **Withholding some targets is the point; withholding all of them is refused.** The
  wire vocabulary is keyed on *internal* target names, and those are not fixed forever —
  views-datafactory serves `ged_sb_best` / `ged_ns_best` / `ged_os_best`, with no `lr_`
  prefix. A roster that moves to those names while the mapping still reads `lr_*_best`
  would match nothing, and the first draft of this fix let such a run **complete green
  having delivered nothing to the UN** — views-models#320's shape, reintroduced by the
  remedy. Publishing zero targets under `--prediction_store` now raises, naming the
  targets found, the vocabulary known, and §7a's extension procedure. Renaming remains a
  mapping edit and no code change: the publishable set is derived, so a mapped
  non-`lr_` target publishes and an unmapped `lr_`-shaped one does not. Both directions
  are pinned by tests.

  **Reviewed, and two of the guards written for it were found decorative.** The
  six-target test was ordered regression-first, so the positional `[:3]` mutant its own
  docstring ruled out kept it green; and the vocabulary test asserted on substrings
  `wire_target` can never produce, so under its own mutation it failed on an unexpected
  exception with a shard already committed. Both now assert the committed set **by name**.
  A mutant that dropped the local save for withheld targets had survived all 2935 tests
  because the harness stubbed `save_pf`; the stub is gone. Wire-name injectivity is pinned
  too — a set comparison could not see a colliding fourth entry. Standing rules recorded
  in **ADR-068**; register **C-334**.

  **The test gap that let it ship:** every test in
  `tests/test_managers/test_sampled_forecast_publisher.py` published ONE `(run, target)`;
  the loop over `ctx.targets` was covered nowhere.

## [3.3.1] — 2026-09-29

### Fixed

- **Evaluation no longer discards its workers' exceptions — a refusal that fires is no
  longer thrown away** (`managers/model/model.py`, `_execute_model_evaluation`; #529).
  The per-sequence validate-and-save step runs in a `ThreadPoolExecutor`, and the pool
  was drained with `concurrent.futures.wait(futures)`. `wait()` returns when futures are
  *done*, and **done includes raised**: nothing read `.result()` or `.exception()`, so
  every exception inside a worker — the `CorePredictionSniffer` refusal and the
  `save_predictions` failure alike — stayed in its Future and was dropped. Control then
  fell through to `send_alert("Evaluation Predictions Saved", ...)` and the run exited 0.
  The futures are now read, so **a worker failure re-raises** where the method's own
  handler turns it into a `ModelEvaluationException` carrying that worker's traceback, and
  the success alert is unreachable **when a worker raises**. *(Corrected in 3.3.2: this
  entry originally said "the first worker failure". Which failure surfaces is not
  determined — the drain yields on completion order, not sequence index. Deferred as
  #543.)*

  Two limits of that sentence, stated because the first draft of this entry overstated
  both (#537). *First*, only the first failure is reported: the `as_completed` loop is
  abandoned on the first raise, so a run in which two sequences fail for different reasons
  surfaces whichever thread finished first and discards the other — a narrower version of
  the same discard. *Second*, "a save did not happen" is broader than what is guarded: a
  run with **zero** sequences still reaches both success alerts, because
  `_assert_predictions_in_step_window` returns early on an empty list and skips the
  sequence-count check that would otherwise refuse it. That hole is on the PredictionFrame
  path too, so it is not bounded by the scope note below.

  **Measured, not inferred** (views-models `b2cd4a07`, fimbulthul 2026-09-22): `dark_river`
  had all thirteen evaluation sequences refused —
  `MultiIndex names ('month_id', 'country_id') do not match expected layout for level='pgm'`
  — logged the thirteen "Validating…" lines within **11 ms**, wrote **zero** prediction
  files, and was recorded `PASS` by the integration runner. Days of GPU produced metric
  frames and no predictions.

  **The severity is not "predictions are lost".** It is that this disabled every guard
  downstream of it on the evaluation path: the sniffer's refusal was correct and was
  discarded. A guard whose refusal is thrown away is worse than no guard, because its
  existence is what makes an operator trust the run. Register C-333.

  **Scope.** `prediction_format: "dataframe"` only — 80 of the 117 views-models models
  (42 views-r2darts2, 38 views-stepshifter). The `prediction_frame` path writes on the
  main thread and always raised; a disk-full `OSError` there failed a run loudly on
  2026-09-20, which is the control case. The pool sits inside `_execute_model_evaluation`,
  so **forecasting is untouched** — `-f` never reached it.

  **Correction to this entry's first draft, which claimed this was the only such site on
  the platform.** It is not, and the claim was reached by hand-listing repositories to
  grep rather than deriving the set — this register's most-repeated lesson, committed
  inside the entry that cites it. What is actually true, re-checked:
  **`views-impact/views_impact/manager/model.py` carries a verbatim copy of the same
  `validate_and_save` + `ThreadPoolExecutor` block ending in `concurrent.futures.wait(futures)`,
  falling through to a success alert — the same defect, still unfixed.** It pins
  `views-pipeline-core >=2.2.0,<3.0.0`, so it is its own fork of the pre-3.0 method and is
  not reached by this release; fixing it is theirs, and is not filed here. Separately,
  **views-hydranet declares no executor at all**, so naming it as verified asserted
  something about code that does not exist. views-stepshifter and views-r2darts2 were
  checked and do call `.result()`.

  **For operators: expect runs that were green to go red.** Anything that has been failing
  silently on this path now says so. That is the fix working.

  **Not fixed here, and filed rather than described** — this release deliberately carries
  one fix, so that if anything moves after it lands the cause is unambiguous:
  **#532** (an Appwrite upload failure is logged and swallowed, so a `--prediction_store`
  run can still fail to publish and report success — this change removed only the outer
  layer), **#533** (nothing refuses a constituent whose `prediction_format` its ensemble
  manager cannot read), **#534** (ADR-064 and C-323 are stale about views-r2darts2's
  shipped entity fix; 0.2.3 is the only installable floor), and **#535** (make
  `reference_entities` structurally hard to omit — the same defect class as this one).
  **#537** (the two limits named above — only the first failure is reported, and a
  zero-sequence run still alerts success). Note also that this change catches only
  failures that *raise*; a save writing nothing without raising would still pass.

## [3.3.0] — 2026-09-19

> **Measured after publishing (2026-09-19).** A fresh `pip install views-pipeline-core==3.3.0`
> resolves **views-evaluation 2.0.0 and views-frames 2.0.0 together** — two majors in one
> install — plus wandb 0.30.0. That pair passed this suite, views-models' full suite (7257),
> and one real ensemble run there (`synthetic_chant`, calibration, `-e --saved`: three
> constituents read from disk, aggregated, scored, logged offline). Two things that run did
> not reach: `--report` raises this package's own "installed views-reporting lacks the
> MetricFrame consumer" refusal, because views-reporting on PyPI is still 0.3.3 (predates
> `MetricFrameFileSource`; its sdist does not build beside 3.3.0) — so the comparison-row fix
> below (C-328) is verified at the source boundary only until views-reporting releases; and
> a sweep or forecasting run. Separately, **views-r2darts2 0.2.3 is on PyPI and resolves
> beside 3.3.0 and viewser**: they pinned `darts==0.40.0` (pandas `<2`) rather than lifting
> pandas, so the pandas wall ADR-063 describes closed from their side, and with the wandb
> widening below the two packages share an environment again. Their sweep override still
> sniffs without an entity reference (ADR-064, stated).

### Added

- **A forecast may not cover entities absent from the last observed month of its input**
  (ADR-064; #509). `CorePredictionSniffer` now refuses, by name, a prediction for a
  dissolved state — the reference entity set is read from the model's raw cache at the same
  origin the step mappings use (`month_last` for forecasting, `test[0] - 1` otherwise) and
  reaches the sniffer on the evaluation, sweep and forecasting paths; no raw cache means the
  check is skipped with an INFO line, not silently. The rule was already implemented by
  stepshifter, baseline and pipeline-core's own dataset, and written nowhere; views-r2darts2's
  zarr rewrite (≥0.2.0, 2026-08-11) broke it — projected from the calibration cache, it
  forecasts 22 country ids absent at the last observed month (the USSR, Yugoslavia and their
  kin) on all-zero inputs. **What this catches that nothing did before, traced through the
  code rather than observed:** an all-darts ensemble on 0.2.x would pool those phantoms with
  no guard, evaluation would drop them uncounted, the store upload would publish them, and the
  choropleth would draw the dead Sudan/Indonesia/Serbia/Tanzania over the living one. No
  ensemble combines "all-darts" with "≥0.2.0" on any branch today; it is the next release of
  either that would. r2darts2 ≥0.2.0 models on the DataFrame prediction path are refused here
  (the PredictionFrame path is not sniffed — ADR-042 — and r2darts2's own sweep override calls
  the sniffer without a reference; both stated in ADR-064) until r2darts2 forecasts the
  entities present at the last observed month (its unmerged `entity_fix` branch looks like
  that fix). Register C-323 (the reach), C-324 (the refusals that printed counts).

### Changed

- **Pooled ensemble draws are joint across entities and targets** (`AggregationModule`,
  method `concat`; ADR-064 "The pooling contract"; #63 / PR #270 by Sonja). One
  `(model, sample)` pick per output column, drawn once with the model weights and reused for
  every row and every target — so a constituent's sample column, which is one scenario across
  all countries, stays one scenario in the pool. Until now the pick was made per
  `(row, column)` cell and re-drawn per target: every pooled column was a patchwork with no
  cross-country or cross-target dependence left, on the DataFrame path every monthly ensemble
  uses (C-325; the fix sat approved and unmerged since July). The accepted trade-off: for
  an engine that samples independently per entity, sharing the sample index across
  entities changes nothing, but sharing the *model* choice does — every entity in a column
  comes from the same constituent, so where constituents differ in level the pool gains a
  cross-entity dependence through that shared choice. The fixed seed is unchanged; pooled values differ from earlier
  runs because the draw pattern does.
- **The two ensemble row-set refusals name the rows** (`AggregationModule._check_index_consistency`,
  `_aggregate_prediction_frames`): which entities, over which months, in which model — capped
  at 25 — instead of "extra rows in new model: 792". The tables were already computed; only
  their sizes were printed (C-324).

- **pandas, pyarrow and tqdm are declared dependencies** (`pandas>=1.5.3,<3.0`,
  `pyarrow>=14,<17`, `tqdm>=4.66,<5`). All three were undeclared and arrived only through
  viewser's dependency chain (pandas also through ingester3, floor-only). Measured, not
  inferred, by resolving this manifest *without* viewser into a fresh venv and importing
  every module: `managers.prediction.savers` fails on pyarrow and `managers.ensemble` on
  tqdm; and with pandas reachable only through ingester3's `>1.2.3`, the post-#510 tree
  resolves to an untested pandas 3. The ranges intersect viewser's own caps, so nothing
  resolves differently today; the pyarrow `<17` ceiling now lives here as well as in
  views-storage, so #280 lifts both. ADR-063; register C-295.
- **A `test-without-viewser` CI job** resolves the manifest with viewser left out (the
  install set is derived from `pyproject.toml`, not listed), installs the package with
  `--no-deps`, and imports every module from the installed wheel. The module walk is
  derived from the filesystem because `pkgutil.walk_packages` does not descend into the
  namespace package `views_pipeline_core/modules/`.
- **Four Class Intent Contracts for classes that no longer exist here are Retired**
  (`AggregationManager`, `ReconciliationModule`, `PosteriorDistributionAnalyzer`,
  `ReportModule` — each file's header says where the class went); `AggregationModule`,
  which carries this release's pooling changes, has its contract; the CIC index lists every
  file on disk, and `validate_docs.sh` now refuses a contract that is on disk but not in
  the index (it had only checked the other direction) — #506.
- **The wandb ceiling is `<1.0`, not `<0.19`** (`wandb = ">=0.18.7,<1.0"`; #519, #508;
  register C-326). Poetry's caret on `^0.18.7` bounds a 0.x at the next minor, and every
  published pipeline-core since 2.3.0 carried that cap — so no environment could hold this
  package and views-r2darts2 0.2.x (`wandb>=0.28.2`) at once, and every views-* package
  that declares no wandb of its own (hydranet, baseline, stepshifter, models, reporting,
  postprocessing) inherited the ceiling. Widened on measurement: the full suite and an
  offline end-to-end `WandBModule` run (init, metrics, tables, save, image,
  `summary._as_dict`, alert, artifact, finish) pass on 0.18.7 and on 0.30.0 in a fresh
  venv; the project-not-found message `get_latest_run` matches on (C-179) is the same text
  at both ends (read from the SDK source, not a live call). Not measured, because it cannot
  run offline: a sweep (`wandb.sweep`/`wandb.agent`). New guard, ADR-067:
  `tests/test_wandb_names_exist_on_the_installed_wandb.py` derives from the source every
  `wandb.*` name the package evaluates and every call it makes on one, resolves each name on
  the installed wandb and binds each call against the installed signature — so the next
  wandb that moves a name or drops a keyword fails there, by chain and call site (the sweep
  path included). **For operators:** this removes one of the two walls between r2darts2
  0.2.x and this package; the pandas wall (darts 0.46.1 needs pandas ≥2.2; viewser holds
  pandas <2) stands — see ADR-063. r2darts2 0.2.2 shipped with `>=0.28.2` although its
  `development` has `>=0.18.7`; a 0.2.3 is theirs to cut.
- **The views-frames ceiling is `<3.0.0`, not `<2.0.0`** (`views-frames = ">=1.10.2,<3.0.0"`;
  #488; register C-327). 2.0.0 has been on PyPI since 2026-08-18 — its one breaking change
  is that a frame's `index` must be a `SpatioTemporalIndex` and `.values` is a read-only
  view (their ADR-028) — and views-postprocessing, which measured 2.0.0 as byte-identical
  for its wire contract, has been blocked behind this pin since. Measured here, not taken
  from them: the full suite on 1.10.2 and on 2.0.0 in a fresh venv; one test failed on
  2.0.0, an `is` identity assertion on `.values` (now `np.shares_memory`, which is the
  property it meant). Every frame this package builds is given a `SpatioTemporalIndex`
  (six sites, read) and nothing writes into a frame's buffer. Same shape as the wandb
  widening above (ADR-067); no surface guard this time — views-frames' 2.0.0 changes were
  behavioural, not renames, and the suite is the measurement for those. **For operators:**
  every engine repo that pins views-frames itself still says `<2` (baseline, hydranet,
  reporting, r2darts2, postprocessing), so for them nothing resolves differently until they
  widen their own line — postprocessing's stated intent; and views-evaluation's `[frames]`
  extra caps it `<2` too (see the views-evaluation entry below). The environments that
  will see 2.0.0 first are the views-models ensembles, which pin nothing, install no
  views-reporting, and run entirely on this package's manager path — the code the suite
  passed on 2.0.0.
- **views-evaluation floor raised to 2.0.0** (`views-evaluation = ">=2.0.0,<3.0.0"`; #515).
  2.0.0 (2026-09-18) removes `to_dataframe()` and the `dataframe` extra — the surface #512
  stopped using — and `import views_evaluation` no longer loads pandas or scikit-learn;
  `to_dict()`, `get_schema_results()` and `to_metric_frame()`, the three calls this package
  makes, are unchanged. Measured: the full suite on 2.0.0 in a fresh venv and in the dev env.
  The deliberate `to_dataframe` tripwire test from #512 went red on cue and is deleted, with
  the stale `to_dataframe.return_value` lines on six mock reports. Two 1.1.0 behaviour
  changes ride along: AP on a group with no positive truth is now `nan` (their ADR-015 R9;
  see Fixed below for what that did here), and AP/MTD refuse non-real and string dtypes and
  `power=True` — nothing this package sends: the adapter passes the source column's
  dtype through and their kernel accepts integer, boolean and float kinds alike; no
  views-models config requests MTD. **For operators:** an environment must move
  views-evaluation and this package together; views-reporting already admits `<3.0.0`.
  **And one more thing the views-frames entry above cannot deliver on its own:**
  views-evaluation 2.0.0's `[frames]` extra declares `views-frames<2.0.0`, and
  views-reporting requests that extra — so in any environment holding views-reporting,
  views-frames stays below 2.0.0 whatever this package's ceiling says, until
  views-evaluation lifts its extra's cap (asked of them; register C-330).

- **The three evaluation wandb tables (`evaluation_metrics_month|ts|step`) are still
  logged**, by `WandBModule.log_evaluation_tables()` from `report.to_dict()["schemas"]` —
  the replacement for the retired `to_dataframe` egress (#512; see Removed below). Same
  keys; columns are the union of metric names across groups. Skipped for sweeps, as before.
- **`EvaluationStage(wandb_module, io_manager, ...)` refuses a non-`None` `io_manager`.**
  The stage no longer reads it; it stays in the signature because the surface snapshot
  records it as required, and per ADR-062 a retired surface raises rather than ignores.
  The three internal constructors pass `None`. A test fails the build at major ≥ 4 naming
  the parameter and its three call sites.
- Table columns are now in first-seen order across groups rather than the legacy
  dataclass field order. Panels bind to column *names*, which are unchanged.
- Table-logging failures are logged, not raised — inherited from `WandBModule.log`,
  pre-existing and unchanged by this release; a `wandb.Table` construction error propagates.

### Fixed

- **One undefined group no longer turns a WandB mean metric into `nan`**
  (`calculate_mean_evaluation_metrics`; #515, register C-329). views-evaluation returns
  `nan` for a metric that is undefined on a group's data — Pearson on a constant series,
  MCR with nothing observed, and since 1.1.0 AP on a month with no positive truth (ADR-015
  R9) — and this package's step/month/time-series means skipped `None` but not `nan`, so
  the dashboard's `AP_mean` (or `pearson_mean`) became `nan` the moment one such group
  existed. Reproduced on 2.0.0: two steps, one with no positive truth → `AP_mean = nan`.
  The mean now leaves `nan` out the way `numpy.nanmean` does and views-evaluation's own
  `mean` row does; `inf` (MCR by contract) still averages as a number; a metric undefined
  in every group is omitted rather than reported as `nan`. The evaluation-of-record
  (`MetricFrame`) was never affected — only the WandB scalars.
- **Baseline and constituent rows are back in ensemble evaluation reports** (#485;
  register C-328, Tier 1). The reporting stage built one `MetricFrameFileSource` rooted at
  the *subject's* `data/generated`, but `EvaluationStage` writes every model's MetricFrame
  under *that model's own* `data/generated` — so every comparison model the template asked
  for by name was probed at `<subject>/data/generated/<other>/…`, a directory nothing
  writes, and reported absent. No error: the port's contract treats a missing directory as
  "no evaluation exists", and the report degrades-and-announces. No fixture on either side
  put a comparison model under a root different from the subject's — this repo's stage test
  mocked the file source outright, views-reporting's file-source test wrote a single model,
  and its template tests drove an in-memory source double with no root at all — so nothing
  that gates a run exercised the shape production has. Now `PerModelMetricFrameSource` (new,
  `managers/reporting/metric_frame_source.py`) implements views-reporting's
  `EvaluationSource` by composing one file source per model, each rooted at that model's
  own directory (`ModelPathManager(name, validate=False).data_generated`, the ensemble
  managers' own constituent lookup); the subject's root is supplied because an ensemble is
  not resolvable by name. The locked on-disk layout (C-202) is unchanged — only the root
  moved — and an absent frame is now logged with the root probed. **views-reporting:** your
  seam test pins the stage's `MetricFrameFileSource(root=…data_generated)` construction by
  AST; it now needs to find `PerModelMetricFrameSource` instead (your #287). Not confirmed
  against a re-rendered production report; verified at the source boundary with production's
  layout.
- **A config_queryset.py that fails to import now raises, with the install command when
  the missing module is a data-source client** — `viewser` (77 views-models sources) or
  `datafactory_query` (23; it ships in views-datafactory). `ModelPathManager.get_queryset`
  had swallowed every exception into `None`, so a missing client surfaced two calls later
  as `RuntimeError: Could not find queryset for <model>` — a message about absence for a
  file that exists (register C-321; the CIC had documented the pitfall since 2026-04). The
  sibling config loader had always re-raised. Two consequences, stated so nobody meets them
  cold: the first `get_queryset()` read in `_execute_data_fetching` runs *before* the wandb
  run opens (by design — config faults fail crisp, without a spurious fetch alert), so a
  missing client is now a clean `ImportError` with no wandb alert rather than a wandb-alerted
  `DataFetchException` with the wrong text; and views-models' catalogs job, which calls this
  for 94 of its 106 models (fixtures and baselines are skipped) with no per-model isolation
  and commits the result, will abort the whole run on the first broken queryset instead of
  writing "No description provided" — once it moves off its `views_pipeline_core==3.0.1`
  pin. Also fixes `import importlib` → `import importlib.util` in the same module, which
  only worked because another module imported it first.

### Deprecated

- **viewser becomes the `[viewser]` extra at 4.0** (ADR-063). Through 3.x it stays
  required and is *not* named in extras — poetry-core would mark it `; extra == "viewser"`
  in the wheel and stop installing it, which is the 4.0 change shipped early. A test fails
  the build at major ≥ 4 until the flip is done and names the two consumers that must move
  to `views-pipeline-core[viewser]` first (views-baseline; views-models' catalogs job).
  What the flip will and will not do, so nobody plans on the wrong thing: it frees
  hydranet, views-baseline's non-viewser models, postprocessing, reporting and the 13
  ensembles from `pandas<2`/`pyarrow<17`; it does **not** reach the 56 viewser models on
  pipeline-core 2.x (views-stepshifter, views-r2darts2 0.1.x), does **not** lift
  `numpy<2` (views-evaluation holds it), and does **not** let the 18 viewser-fetching
  darts models install darts 0.46 — those need datafactory querysets. Supersedes #511.

### Removed

- **`views-transformation-library` is no longer a dependency**, and `UpdateViewser` — the
  only thing that used it — is retired. It was ADR-037's emergency fallback for the
  February 2025 ingester outage. **The full account — what it was, when it was live, why it
  is gone — is ADR-037's closing note, and is not restated here.** The flag-gated path was
  dead from 2025-11-24 to retirement.

  What leaves the declared dependency closure: the library, `stepshift` and `xarray`. The
  package's undeclared runtime import of `views_forecasts` (C-216) still pulls the latter
  two on paths that use it, and the `pandas<2.0` lock does not move — `viewser` holds it
  (#308).

  **Nothing downstream depended on it arriving through this package.** Swept all 23 platform
  repos: the only other importer, views-impact, declares it itself.

  **Kept for one window, refusing (ADR-062):** `--update_viewser` still parses and is
  rejected at argument validation naming ADR-037, and
  `views_pipeline_core.modules.dataloaders.UpdateViewser` still resolves, with its recorded
  signature, and raises on construction. A test fails the build at major ≥ 4 naming what to
  delete. Refusing at the args boundary rather than in a stage method is what makes it reach
  the ensemble path (C-319).

  **views-models' README still documents the flag** (`README.md:417-424`) and its `.env`
  template still lists the three keys. Filed as views-models#472; until it lands, an
  operator following that README gets the refusal above, which names the ADR.

- **The pandas evaluation egress is gone (#512).** `EvaluationStage` no longer calls
  `report.to_dataframe(...)`, so the three `eval_{run_type}_{target}_{step|ts|month}_{timestamp}.parquet`
  files per target are no longer written to `data/generated/`, no longer `wandb.save()`d,
  and the "Outputs Saved" alert no longer fires. **No reader of those files or that alert
  exists anywhere on the platform**: the 18 other `views-*` checkouts were grepped for the
  filenames, the method names, the wandb table keys and the alert text, and views-reporting
  renders from the `MetricFrame` (`metricframe_<target>/`) and never read the parquets — its
  ADR-018 rejects them as a source of truth. The `MetricFrame` and the per-scalar wandb
  logging are the evaluation record, as they have been since #226.

  Deleted with it, all callerless: `PredictionIOManager.save_evaluations`,
  `ForecastingModelManager._save_evaluations`, `PredictionFileNamer.evaluation_name`,
  `views_pipeline_core.files.generate_evaluation_file_name`. None is in the public-surface
  snapshot (it records constructor shapes of exported names) and no sibling repo imports
  them. Not a major.

  One `to_dataframe` caller remained in this repo, deliberately, until the `>=2.0.0` pin
  landed: `tests/test_evaluation_integration.py` exercised views-evaluation's *own* surface
  as a regression guard, went red when views-evaluation 2.0.0 removed the method, and was
  deleted (#515; see Changed above).

  Why this now: this call site was the last caller of views-evaluation's `to_dataframe()`
  in this repo, and the reason views-evaluation could not retire it (their #63) — the
  pandas surface that retirement removes is one of the things holding `pandas<2` on every
  consumer (#308). Epic #300 named this egress as one of its two remaining pandas surfaces.

## [3.2.0] — 2026-09-08

**A minor release that unblocks views-models' vocabulary migration.** Nothing here breaks a
3.1.x consumer: the additions are new files, and the fixes make code work that previously
raised.

views-models ADR-017 renames a field on every source — `deployment_status` → `maturity`,
carried in `config_deployment.py` → `config_maturity.py`. They attempted the migration on
2026-09-07, found the migrated sources **unrunnable**, and reverted 14 files (their #444,
#456). This release is why they can try again. **They must upgrade to get it**: their CI
pins `views_pipeline_core==3.0.1`, and until they move, a migrated source still fails.

### Added

- **`templates/{model,ensemble}/template_config_maturity.py`** (#498, #499) — generators
  that emit `config_maturity.py` declaring `maturity: candidate`. Until now this package
  shipped a generator only for the retired vocabulary, so ADR-057's close condition —
  *"when views-models reports no configs on the legacy vocabulary"* — was unsatisfiable by
  construction: they could migrate every source and the count would return to one the next
  time anyone scaffolded a model.

  The emitted body is byte-identical to views-models' own reference file, which states
  "copy this shape exactly; do not invent variations".

  **`generate(script_path)` takes no maturity argument, deliberately.** A new source is a
  candidate — maturity is earned, not declared at birth — and `candidate` is the
  conservative end: it cannot join a graduate ensemble (ADR-058 R2 refuses), so a wrong
  value fails loudly rather than shipping an unvetted forecast. The parameter is also the
  mechanism that went wrong once already: views-models #444 wrote `maturity: graduate` onto
  thirteen models whose own configs said `shadow`, which its revert calls "a promotion" that
  "no guard would have caught".

- **`managers/configuration/script_config.load_maturity_config`** (#497) — resolves the
  maturity config under either filename *and* its matching entry point. The two files expose
  differently-named functions (`get_maturity_config` vs `get_deployment_config`), so
  resolving the filename alone loads nothing. All three managers now call it.

- **`modules/validation/core_config_sniffer.config_maturity(config)`** (#497) — reads a
  config's declared maturity under whichever key it carries. New key wins; the value is
  returned untranslated; a config declaring neither raises unless the caller passes an
  explicit `default`, which is keyword-only.

### Fixed

- **A migrated source could not complete a run** (#496, #497). Five call sites, not the two
  the issue named:

  | site | shape |
  |---|---|
  | `files/utils.py` — `create_log_file()` | `KeyError` on every run |
  | `modules/validation/ensemble/check.py` — `validate_ensemble_model()` | `KeyError` |
  | `managers/ensemble/context.py` — `from_config` | **silent wrong value**: a `graduate` ensemble read as `shadow` |
  | both ensemble managers | **loaded nothing, and sat upstream of the other three** |

  The last two are why this needed more than the issue asked for. Both ensemble managers
  requested `("config_deployment.py", "get_deployment_config")` by hand while `ModelManager`
  resolved either name — so a migrated *ensemble* loaded `None`, declared neither
  vocabulary, and was refused by the sniffer before the other sites were ever reached.

- **The sniffer's mandatory-key check closed the window it was meant to guard** (#495).
  `deployment_status` was listed in `MANDATORY_KEYS_UNIVERSAL`, and `_check_mandatory_keys()`
  runs first in `sniff_all()` — so a source that had *completed* the migration raised before
  the dual-vocabulary check was reached. Completing the migration made a source unrunnable.

- **A blank maturity made the whole run log unparseable, and blamed a different model**
  (#497). An empty value wrote `Deployment Status: ` into the log; `read_log_file` splits on
  `": "` and raised on the **whole file**; `validate_ensemble_model_deployment_status`
  caught that and returned `False`, so the next ensemble run reported the *member* as
  failing validation. The value is now refused before it reaches disk.

### Changed

- **Four documents stated contracts that were false**, rather than merely out of date, once
  either vocabulary became acceptable: ADR-009 and the contributor protocol template both
  declared a *migrated* source non-conformant by naming only `get_deployment_config()`;
  ADR-011 called `config_deployment.py` mandatory; the README's own Quick Start told users
  to edit it. All corrected to name both names during the transition window.

- **The legacy templates are kept, working, and silent.** views-models imports them by
  module name and their fleet cannot accept `maturity` yet — around nine of their test
  modules plus two CI tools require `config_deployment.py` in every source directory.
  Refusing or deleting here would break their CI to enforce a rename they cannot take. They
  carry no runtime deprecation warning on purpose: it would reach a human running an
  interactive scaffolder who cannot act on it.

- **Each config generator now refuses to write the other's filename.** The output path is
  chosen in views-models and the entry point here, so the two halves of the rename are
  decided in different repositories — one string literal away from a `config_maturity.py`
  that defines `get_deployment_config`, which loads as `None` and gets a run refused for
  the wrong reason.

### For operators and downstream repos

**views-models** — this is the release ADR-017 Phase 2 waits on. Order matters and the
reverse breaks your CI: migrate the configs *and* the test modules and CI tools that
hardcode `config_deployment.py` first; only then point the scaffold builders at
`template_config_maturity`.

**views-faoapi and views-crafdapi** carry vendored forks of `ModelManager` with the
hardcoded `("config_deployment.py", "get_deployment_config")` pair and declare no dependency
on this package, so they cannot inherit the resolver above — and their loader returns `None`
rather than raising, so a migrated source they consume fails **silently**. Sources consumed
by those two should not be in the first migration batch.

## [3.1.2] — 2026-08-26

**A security release. Two production collections were readable and writable by anyone on
the internet, and this is the fix at the root.**

On **2026-08-14** an unauthenticated request carrying only the Appwrite project ID — no
key, no session — returned **all 111 rows** of the FAO metadata collection and **all 461**
of the internal forecasts collection. Both were granted
`read/create/update/delete("any")` with `documentSecurity: false`. Both were closed the
same day. A follow-up on the 15th found the FAO collection untouched since creation and
eleven altered rows in the internal one, each subsequently cleared against its own
provenance.

The grants came from this package: `AppwriteProvisioner.ensure_collection` hardcoded them,
and until #331 the ordinary delivery path called it as a side effect of uploading a file.
The exposure window ran from 2025-10-22 to 2026-08-14.

**If you provision Appwrite containers with this package, check yours** — see *Operators*
below. Recorded as views-appwrite C-83 (Tier 1) and views-pipeline-core C-292.

### Changed

- **`ensure_collection` provisions least-privilege by default** (ADR-061, C-292). It
  hardcoded `Permission.{read,create,update,delete}(Role.any())` with
  `document_security=False`, so every metadata collection it created was readable,
  writable and **deletable** by anyone holding the project id — which is not a secret.
  `ensure_bucket`, in the same class, has always defaulted to `permissions=[]`; one tool
  had two postures and nobody chose it. The default is now `[]` and widening is an
  argument the caller passes. `Permission` and `Role` are no longer imported by the module.

  **This was not a CLI-only hazard.** Before #331 this creation path ran from
  `upload_file_with_metadata`, `upload_file_from_bytes_with_metadata` and
  `check_file_exists_by_hash`, so an ordinary delivery to a new partner created an open
  collection automatically. The grant dates to 2025-10-22.

  **Nothing already provisioned changes** — Appwrite applies grants at creation and the
  existing-collection path does not re-apply them, and now says so instead of returning
  OK: passing `permissions` for a collection that already exists is refused with
  `PERMISSIONS_NOT_APPLICABLE` rather than silently discarded.

  Safe to tighten because every consumer on the platform authenticates with a server API
  key, which bypasses container permissions. Buckets already run at `permissions=[]` and
  deliveries to them work.

### Added

- **`--permissions` on the audit CLI.** `python -m views_pipeline_core.modules.appwrite.audit
  --permissions` reports what a shelf's collection and bucket actually permit and flags
  anything granted to `any`. Nothing in this repo could read a permission before — the
  package whose job is auditing this seam never looked at one. Read-only, no `--fix`.
  Three outcomes: absent / read / **unreadable**, exiting 2 on the last, so a container
  the key may not read never renders as locked down.
- **A derived guard** (`tests/test_no_container_is_provisioned_open.py`) AST-walking every call in the package and `tools/` that passes a
  `permissions=` argument — by keyword, or at a positional index derived from the
  installed SDK's signatures rather than listed. A grant it cannot resolve
  statically is reported as unknown rather than passed over.

### Operators

If you provisioned a metadata collection or bucket with this package before 3.1.2,
**check it**. `--target` accepts only the two shelves this repo knows (`forecasts`,
`unfao`); for anything else give both halves of the coordinate pair:

```bash
python -m views_pipeline_core.modules.appwrite.audit --permissions --target unfao
python -m views_pipeline_core.modules.appwrite.audit --permissions \
    --bucket <bucket id> --collection <collection id>
```

Exit **0** nothing open · **1** something open · **2** could not determine — which is not
an all-clear.

The probe reads container permissions and, where per-item security is on, the permissions
of the individual files and documents too, because Appwrite unions the two. It cannot
change anything and has no `--fix`. Remediation is a deliberate console action.

---

## [3.1.1] — 2026-08-14

A patch release. It exists because the first CRAF'd delivery could not run.

### Fixed

- **A duplicate lookup that failed was treated as a duplicate lookup that found nothing.**
  `check_file_exists_by_hash` has three callers; only one checked whether the lookup had
  succeeded. `upload_file_with_metadata` and `upload_file_from_bytes_with_metadata` tested
  only for specific *success* codes, so a failed read fell through to an upload with
  duplicate-checking effectively disabled. C-232's pathology, at the two sites its original
  fix did not reach. All three callers now refuse to proceed on an undetermined result.
  (#473, C-290)
- **A call to a method that had moved.** The same lookup called
  `self._create_attribute_by_type`, which has lived on `AppwriteProvisioner` since #331 and
  never on the metadata handler — an Extract Class refactor took the method and left the
  caller. It raised `AttributeError` on the first delivery to any collection lacking
  `file_hash`, which is once per partner. Deleted rather than repaired: repairing it would
  reinstate create-on-read (ADR-046 §5) and would have created the attribute at `size=255`
  where the declared schema says 64. **The crash was the only thing preventing the silent
  upload above**, so the callers were fixed first. (#473)
- **`ensure-collection` reported OK while writing nothing.** On an existing collection it
  skipped attribute-ensuring entirely and returned `EXISTS` after two reads and zero writes,
  so a collection missing `file_hash` stayed missing it while the operator was told it was
  provisioned. It now ensures the declared schema on both paths. (#473, C-291)

### Added

- **`--collection` and `--collection-name` on the provisioning CLI.** It could previously
  target only `production_forecasts`, whatever the operator meant, because the collection
  coordinates come from `APPWRITE_PROD_FORECASTS_*`. Supplying half the pair is **refused** —
  the other half would still resolve from the environment, so a command meaning a partner's
  shelf could provision production. (#473)
- Two derived guards: no class may call a `self.X()` that resolves to nothing
  (`tests/test_no_orphaned_self_calls.py`), and a failed hash lookup may not become an
  upload (`tests/test_modules/test_hash_lookup_failure_is_not_absence.py`, using a real
  `AppwriteException` — no double had ever been asked to raise this error).

### Changed

- **A metadata collection is identified by its id, and its name must agree.** The match was
  `id == wanted_id or name == wanted_name`, so either half of the pair could select a
  collection alone and whichever appeared first in the listing won. A disagreement is now
  refused as `COORDINATE_MISMATCH`. Only observable if your id and name disagree, which was
  never safe. (#473)

---

## [3.1.0] — 2026-08-13

A minor release. **Nothing here breaks a 3.0.x consumer** — every addition is optional,
and the one new config key defaults to today's behaviour.

Built for **views-impact**, which subclasses `ForecastingModelManager`, overrides ten of
its methods, and had been unable to reach the API it needs since its PR (#328) went red in
July and lost its author. Epic #458.

### Added

- **`generate_model_file_name(..., targets_suffix="")`** and
  **`ModelPathManager.get_latest_model_artifact_path(..., targets_suffix="")`** — an
  optional target discriminator, for a model trained several times over different target
  sets whose artifacts would otherwise collide. **The empty-suffix case is byte-identical
  to 3.0.x**, so no existing artifact is renamed or stops being found. (#464)
- **`ModelPathManager.get_processed_data_file_paths(run_type, targets=None)`** — the
  sibling of `_get_raw_data_file_paths`, which had no processed counterpart. Public,
  because the caller is another repository. (#464)
- **`WandBModule.log_yearly_evaluation(evaluation_dict, target)`** — logs calendar-year
  metrics to the run summary. Raises if the `"year"` entry is absent rather than logging
  nothing, because a run that looks scored and is not is the failure worth avoiding. (#464)
- **`evaluation_sequencing`** config key, with `rolling_origin` (the default) and
  `horizon_chunks`. See *Changed* below and **ADR-060**. (#465)
- Conformance tests at the **views-impact** and **views-faoapi** boundaries, and a
  consumer scan that finds repositories depending on this package that it never names.
  (#454, #456, #457, #466)

### Changed

- **The evaluation contract now applies the scheme a config declares.**
  `CoreConfigSniffer` asserted `test_len == time_steps + MAX_SHIFT_COUNT` for every
  config. That is one scheme's contract applied to all, and it refused correct configs
  that sequence differently — views-impact consumes its test window in blocks of
  `output_chunk_length`, so its partition is not a function of `time_steps` at all.

  **Nothing changes for existing configs**: an absent `evaluation_sequencing` means
  `rolling_origin` and is checked exactly as before. `horizon_chunks` is exempt from the
  *length* rule and nothing else — the block size must be present, a positive integer, and
  no longer than the test window. (#465, ADR-060)
- **The model artifact name has one spelling.** `generate_model_file_name` wrote it and
  `ModelPathManager` matched it with a hand-built prefix; both now derive from
  `MODEL_ARTIFACT_TEMPLATE`. The artifact match is **anchored on both ends**, so a suffix
  of `sb` no longer matches an artifact written for `sb_best`. Only relevant if you passed
  a suffix, which nothing outside views-impact does. (#464)
- The model scaffold names every mandatory config key, commented and marked REQUIRED,
  rather than leaving two of them for the author to discover from a `KeyError`. (#467)

### Note on the version number

Minor rather than patch: 3.0.1 fixed a defect and added nothing, while this adds two public
methods, two optional keywords and a config key. Backwards compatible throughout.

`tests/test_public_surface_requires_a_major_bump.py` passes and does not force a bump —
correctly, since it tracks constructor signatures of exported classes and none changed.
That is the guard behaving as designed, not a reason to skip the reasoning.

---

## [3.0.1] — 2026-08-11

A patch release. **Nothing here breaks a 3.0.0 consumer**, and the one behaviour change
refuses loudly rather than degrading quietly — see the note on the version choice below.

### Fixed

- **Gated ensembles silently dropped their occurrence channel, understating AP.** Both
  ensemble managers derived their pooled target list as
  `c.get("targets", c.get("regression_targets", []))`, so an ensemble declaring
  `classification_targets` had its `by_*` gate channel dropped from the pool. The result
  was a wrong number with no error anywhere. Measured recovery in views-hydranet EXP-03 at
  h1: sb 0.316→0.456, ns 0.177→0.355, os 0.135→0.225, by re-pooling cached cubes. #380
  converted `ensemble.py` to `combined_targets` and missed these two sites. (#422, C-286)

  **What this means for you:** if an ensemble config declares `classification_targets`,
  the pooled context now carries them. If a config still sets the `targets` key retired in
  #380, `combined_targets` **raises** naming the key and its replacement, where the old
  code silently preferred it. No live config in views-models or views-hydranet carries it.

### Changed

- **`EnsembleContext` moved** from `managers/ensemble/dataframe_ensemble.py` to
  `managers/ensemble/context.py` and gained a `from_config()` factory holding the single
  shared `_build_context` body — previously written twice, differing in 2 of 18 arguments.
  Not a public symbol; `managers/ensemble/__init__.py` is unchanged. (#432)
- **`UpdateViewser` moved** from `modules/dataloaders/dataloaders.py` to
  `modules/dataloaders/update_viewser.py`. **The import path is unchanged** —
  `from views_pipeline_core.modules.dataloaders import UpdateViewser` still resolves; the
  package's lazy-export mapping was repointed, not the name. (#431)
- **`ModelManager.__load_config` is now `_load_config`**, delegating to
  `managers/configuration/script_config.load_config_from_script()`. Only relevant if you
  were reaching it through name mangling as `_ModelManager__load_config` — which
  `EnsembleManager` was, and no longer needs to. (#433)

### Added

- Conformance tests at the views-evaluation and views-models boundaries, and a meta-test
  that derives the neighbour list from source and fails when a boundary has neither a
  check nor a written reason it lacks one. (#429, #430)
- A guard rejecting name-mangled private access anywhere in the package. (#433)

### Note on the version number

This was argued as a **major**: `combined_targets` raises where the old code silently
preferred a retired key, and views-baseline, views-reporting, views-postprocessing and 13
views-models ensembles all pin an open `>=3.0.0,<4.0.0` range that absorbs a patch without
review — the shape of the #188 incident that `tests/test_public_surface_requires_a_major_bump.py`
exists to prevent.

It was checked rather than assumed. No live config in any downstream repo carries the
retired key (the only occurrence anywhere is a toy fixture in views-hydranet's tests,
unconnected to this code path), and if one did, the failure is a `ValueError` naming the
offending key, its replacement, and the issue. The #188 disaster was a *silent* break;
this one hands you the remedy in the traceback. Nothing in the 52-name public surface
snapshot changes.

Forcing 4.0.0 would have required pin bumps in 11 ensemble `requirements.txt` files and
three sibling repos to guard against a failure that cannot be silent. Recorded here rather
than in a closed issue, because a future contributor could reasonably reach the opposite
conclusion from the diff alone.

---

## [3.0.0] — 2026-08-03

A major release. Every item under *Removed* and *Changed — breaking* will break a 2.x
consumer that touches it. views-baseline and views-reporting pin `>=3.0.0,<4.0.0`.
views-hydranet pins it on `development`; its **default branch `main` still caps at
`<3.0.0`** and will not receive this release until that merges. (Found by review — the
claim originally read "already migrated", formed by reading a local checkout that happens
to sit on `development`. That is the editable-worktree blind spot C-206 names, committed
while describing the release that documents it.)

### Removed

- **The four ADR-054 re-export shims** — `modules/{statistics,visualizations,mapping,reports}`.
  These functions live in **views-reporting**; import them from there. An org-wide search
  found zero remaining consumers before removal. (#318)
- **Session authentication** for Appwrite — `SessionAuth` and **three** account/session
  operations. Nothing constructed it. (A fourth, `users.get_prefs`, was grouped with them
  in the issue title but is reached on the API-key path and survives — see
  `tests/test_modules/test_session_auth_is_gone.py`.) (#344 → #359)
- **`eval_type="long"`.** It requested 37 rolling-origin sequences while the enforced
  partition geometry supplies 13, so step-wise evaluation silently reported **12 of 36
  steps**. Use `"standard"`. (#379)
- **The synthesized `targets` config key.** pipeline-core manufactured it from
  `regression_targets + classification_targets` for every model; views-evaluation retired
  it and now raises on it, which broke every evaluation run. Read the split keys, or call
  `configuration.combined_targets(config)`. (#381)
- **The ambient `.env` load.** Credentials no longer arrive by omission;
  `AppwriteConfig` is frozen. (#346)
- **57 MB of shapefiles and header images** from the wheel — they moved to views-reporting
  under ADR-054 and were never deleted here. Download **7.3 MB → 0.4 MB**; unpacked
  **60.2 MB → 1.2 MB**. No *code* referenced them, but `README.md` did — an `<img>` tag
  pointing at a deleted file, which would have rendered broken on the PyPI page this
  release exists to populate. Removed here. (#389)
- **`pytest` as a runtime dependency.** Every consumer was installing a test framework it
  never imports. It is now in the dev group; `poetry install` still provides it.

### Changed — breaking

- **`PredictionFrame` is now the views-frames leaf class.** The constructor takes
  `PredictionFrame(y_pred, SpatioTemporalIndex(time, unit, level))`; the value accessor is
  **`.values`**, not `.y_pred`; `collapse()` moved to `views_frames_summarize.collapse`.
  This is the change that forced the major bump. (#188, #206)
- **`modules/appwrite/reconcile/` → `modules/appwrite/audit/`**, with `reconcile()` →
  `audit()` and `ReconciliationReport` → `AuditReport`. `reconcile` already meant CM↔PGM
  hierarchical alignment in this codebase; two live meanings for one identifier is a trap.
  The CLI is now `python -m views_pipeline_core.modules.appwrite.audit`. (#390)
- **The Appwrite SDK is an optional extra.** Install `views-pipeline-core[appwrite]` if you
  deliver to the FAO API. Three repos containing zero Appwrite references were installing
  the SDK transitively. (#345)
- **`views-evaluation` floor raised to `^1.0.0`.** The previous `^0.5.0` capped at `<0.6.0`
  — Poetry bounds a `0.x` caret at the next *minor* — so the suite had drifted to a version
  our own metadata forbade. Now guarded by a test. (#385)
- **Generated `run.sh` declares `#!/usr/bin/env bash`, not `#!/bin/zsh`.** zsh is absent on
  the Linux servers, containers and CI runners this platform runs on. The scripts were
  never really zsh — the body already called the *bash* conda hook. The macOS block also
  stops appending to `~/.zshrc`. (#384)
- **No `views-reporting` version floor is declared, deliberately.** views-reporting depends
  on *us*, so a floor would make the dependency cyclic and inherit their ceilings on their
  release schedule. Runtime capability probes fail loud instead. Recorded in ADR-054 and
  enforced by `tests/test_reporting_is_not_a_dependency.py`. (#375, #386)

### Added

- **FeatureFrame input path** — `get_feature_frame`, descriptor-declared dataframe-vs-frame
  dispatch at the fetch choke point, a leaf-owned directory cache with retire-swap writes,
  and `CoreFrameSniffer` for frame-native partition audit. (epic #285: #286–#290)
- **Frame-native evaluation actuals** — `from_actual_arrays`, so frame-fed models evaluate
  without pandas being touched. (#301, #302; epic #300 remains open)
- **The datafactory consumer contract** — vendored conformance fixture plus loud runtime
  validation. (#162)
- **Reconciliation decoupled from views-reporting** via a DIP port and injected adapter.
  (#195, #217)
- **Sampled-forecast publish leg (PFE)** — the Hop-A publish path, golden-fixture wire
  conformance, and a fail-loud `sample_count` guard. (#269, #160)
- **A pandas-free base-manager import graph** — lazy facades, preflight, and a permanent
  purity guard. (#320)
- **Network timeouts on every Appwrite call.** The hang path was drilled before a value
  was chosen: a transport that never returns was installed and every Appwrite path stayed
  blocked with no timeout, no error and no recovery. No delivery is on record as having
  hung — the drill establishes that one *could have*, indefinitely. (#347)
- **The Cluster J read-completeness guard** — a partial or failed read must not be usable
  as an answer, enforced by AST at authoring time. (#343)
- **A recorded-response fixture** captured from the live Appwrite service, replacing tests
  that could only agree with their own mocks. (#348)
- **PyPI metadata** — summary, licence and repository/homepage URLs, all of which were
  blank on every release up to and including 2.3.0 (`summary: None`, `license: None`,
  `project_urls: None`). Classifiers were **not** blank: Poetry has always derived them
  from `requires-python`. The `LICENSE` file (MIT) had been in the repository the whole
  time and was never declared, so the published artifact did not state its own licence.

### Fixed

- **`get_latest_file_id` returned the newest of the *oldest 25* matches.** The metadata
  search was unpaged, so a delivery could ship a **stale run rather than failing**. Affected
  set: this package, and views-postprocessing by inheritance — **not** views-faoapi, which
  keeps its own correctly-paged copy. Reachability depends on a matching-document count
  above 25 and was never confirmed against production.
  The search now pages, terminates on an empty page, and is certified against the total the
  service reports. A failed read raises instead of returning `[]`. *(Tier 1)* (#341)
- **A failed read was reported as absence** in the deduplication fallback walk, answering
  `NOT_FOUND` from an incomplete listing. *(Tier 1)* (#358)
- **The audit printed a conclusion above, and independent of, its own incompleteness
  warning** — including the sentence that licenses deleting a production bucket. Rendering
  now refuses to interpret while the read is known incomplete. *(Tier 1)* (#342)
- **Appwrite upload failures were reported in-band and discarded**, with both call sites
  logging unconditional success over a half-succeeded write. *(Tier 1, C-227)* (#330)
- **A failed bucket read was treated as proof of absence, and absence triggered a
  destructive metadata delete.** *(Tier 1, C-231)* (#329)
- **A failed duplicate lookup was reported as "no duplicate"**, turning a read fault into a
  duplicate write. *(Tier 1, C-232)* (#329)
- **A wrong or stale bucket coordinate silently provisioned new production storage.** The
  auto-create-and-retry is gone; a missing bucket now fails. Consumers relying on
  provisioning-by-accident will see a failure where they previously saw success.
  *(Tier 1, C-228)* (#331)
- **Production coordinates were reachable by omission** — a missing environment variable
  fell back to production defaults. (#324)
- **`priogrid_gid` → `priogrid_id`** normalised at a single seam.
- **Ensemble forecast cache** now regenerates when a constituent's sample count no longer
  matches its config, and fails loud when a constituent produces the wrong count. (The
  source cites register `C-85` in six places; that entry is about EnsembleManager test
  coverage and is the wrong ID. Left uncorrected here rather than guessed at.)

### Known limitations

- **Tested on Python 3.11 only.** The declared range is `>=3.11,<3.15` to match the
  platform envelope, but 3.12–3.14 installs *resolve* and then fail loudly at **build**
  time in the transitive chain (`ingester3 =2.1.1 → levenshtein 0.20.9` has no wheel past
  cp311; `pandas<2.0` likewise). The fix is upstream. Poetry derives
  `Programming Language :: Python :: 3.12/3.13/3.14` classifiers from that range
  automatically — treat `Requires-Python` as the binding statement, not the classifiers.
- **No enforcement that a breaking public-symbol change forces a major bump.** This release
  *is* that event, and the bump was reasoned by hand. Consciously accepted for this
  release; the guard is tracked in #374 and is not yet scheduled. (#374)

---

## [2.3.0] — 2026-05-18

Last release before the ADR-054 extraction and the views-frames leaf adoption. See the
GitHub release history for earlier versions; this file begins at 3.0.0.
