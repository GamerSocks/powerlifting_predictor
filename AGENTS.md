# AGENTS.md

This file provides guidance to agents when working with code in this repository.

## Project

Predict a lifter's future powerlifting total from OpenPowerlifting data (see README.md). MIT licensed.

**Status:** data pipeline, baselines and the first PyTorch model (summary features + MLP) are implemented and trained. The sequence model (GRU over past meets) is trained and is the best model so far (`nn_studentt_seq`). The ensemble of it with LightGBM (`ensemble.py`) is slightly better still when all inputs are known. Single-lift meets are part of the history (22% of examples gain extra history), and LightGBM, the sequence model and the ensemble are retrained on it. Attempt features are added and trained, with little effect (see below). `nn_normal`, `nn_studentt` and `nn_studentt_seq_big` results are still from before single-lift history. Attempt features are kept in both models (decision: returning lifters matter most, and they gain slightly; the small cost for new lifters is accepted). Calendar year, the age fallback, per-segment interval calibration, the same-day equipment rule and wide clipping for strength features are in and trained (see Results). The prediction command (`predict.py`, local snapshot, 50/80/95% ranges, live mode) is implemented, and so are the live-meet attempt models (`attempts.py`: next attempt weight incl. openers, and the chance to make it). A local website (`web.py`) with a weekly data refresh (`refresh.py`) and a page to create and rank a meet (`meet.py`) is implemented. Next: possibly hosting it (Google Cloud Run is the favoured option). Package code lives in `src/powerlifting_predictor/`, tests in `tests/`. Pipeline:

- `clean.py`: raw CSV → `data/processed/sbd_clean.parquet` (one row per lifter per full-power meet, sorted by `Name`, `Date`) and `data/processed/single_clean.parquet` (single-lift meets: bench-only, deadlift-only, bench+deadlift, …). Single-lift meets use the same scope filters, keep only lifters who also have full-power meets, require each lift of the event to be at least 20 kg, drop results on the same day as one of the lifter's full-power meets, and drop an entry that repeats part of another same-day entry (e.g. a bench-only result with the same bench as the lifter's bench+deadlift result). Also `data/processed/bombed_clean.parquet` (`clean_bombed`): in-scope full-power entries without a total where a lift has three recorded misses (bombed out), one per lifter-day, for the attempt models only (never part of histories); names dropped by `clean()` stay dropped, and rows on the day of a full-power result are skipped.
- `splits.py`: `assign_split(df)` labels each row (a prediction target) as `train`, `val` or `test`.
- `features.py`: writes `data/processed/history.parquet` (all full-power and single-lift meets, sorted by `Name`, `Date`; `TotalKg` NaN for single-lift meets) and `data/processed/examples.parquet`, one example per full-power meet: split, four targets (`TotalKg`, `Best3SquatKg`, `Best3BenchKg`, `Best3DeadliftKg`), target-meet inputs, and summary features of the lifter's *earlier* meets only (NaN when there are none), including previous, previous-same-equipment and best earlier value of each lift, plus `n_prev_single` and best earlier single-lift bench/deadlift. Target-meet inputs include `Year` (fractional calendar year) and `Age` with a fallback: if missing, the midpoint of `AgeClass` (else `BirthYearClass`; open-ended classes use lower bound + 2.5), flagged by `AgeApprox` = 1. This cuts missing ages from 21.6% to 15.9%. `n_prev` and the new/returning split count full-power meets only. Each example also has the pointers `hist_end`, `hist_len` (`HISTORY_POINTERS`; bookkeeping, never features): its earlier meets are history rows `hist_end - hist_len .. hist_end - 1`.
- `baselines.py`: fits on `train` and reports MAE and RMSE per target on `val` and `test`, overall and split into returning lifters (`n_prev > 0`) and new lifters. `lightgbm_sum` predicts the total as the sum of the three lift models, to compare with predicting it directly. Prints the table and saves it to `results/baselines.csv` (tracked in git, so changes show up in diffs), per-row LightGBM predictions for val/test to `data/predictions/lightgbm.parquet` (row labels = positions in `examples.parquet`), and the trained models to `checkpoints/lightgbm_<target>.txt` (reload with `lightgbm.Booster(model_file=...)`). `metrics()` there is shared by all models.
- `nn_data.py`: `Preprocessor` (fit on train) turns examples into tensors. Categories get vocabularies with index 0 = unknown; numeric inputs are clipped to train quantiles and standardised, with missing flags: strength features (lifts, totals, Dots, bodyweight; `WIDE_CLIP`) at 0.05–99.95%, wide enough for elite lifters (e.g. Dots ~650, which were cut at 0.5–99.5%), all others at 0.5–99.5%. `HIDEABLE_GROUPS` and `hide`/`random_hide`/`hide_groups` mark optional target-meet inputs as unknown. Hiding "equipment" also hides the `*_same_eq` history features; hiding "date" hides `Year` and the day-gap features; hiding "age" hides `Age` and `AgeApprox`. Train-quantile clipping clamps future years (val/test reach 2026) to the training range, so every val/test row and every future meet gets the same `Year` (about 2023.9): `Year` only helps to place past meets, not to extrapolate trends.
- `nn_model.py`: `LiftModel`, an MLP with category embeddings that outputs a joint distribution over squat, bench and deadlift in kg. The distribution is a multivariate normal, or a multivariate Student-t (from Pyro) with one learned degrees-of-freedom value. `nll()` is the loss; it falls back to the total for rows without a lift breakdown. `predict()` gives means and 80% intervals for the lifts and the total. `train.py` then calibrates the intervals: one width factor each for new and returning lifters, fitted on val as the 80% quantile of |total error| / half-width (`fit_calibration`, `calibrate`), stored in the checkpoint under `calibration` and applied in all reported coverage and in the ensemble.
- `sequences.py`: `MeetHistory` gathers each example's last `max_len` earlier meets (full-power and single-lift) from the history table via `hist_end`/`hist_len`, on the fly per batch. Each step has 24 features: standardised squat, bench, deadlift and total, a missing flag for each of those four, a `full_power` flag (single-lift results tend to run higher than the same lift within a full meet), bodyweight, tested, equipment one-hot, per lift the attempt features (made/3, scaled missed-above gap, attempts-known flag), and log-years before the *most recent history meet*. They are deliberately not relative to the target date, which may be hidden. Only the stats are pickled; call `prepare(history_df, examples_df)` after loading.
- `train.py`: trains with AdamW (weight decay 0.01 on weight matrices and embeddings only, not on biases or the Student-t df), random input hiding (15% per group), learning rate halved when val NLL doesn't improve for 1 epoch (`ReduceLROnPlateau`), and early stopping after 4 epochs without improvement, restoring the best weights. Max 30 epochs. `--resume` continues the saved checkpoint for `--epochs` more epochs: it reuses the saved preprocessing and architecture, starts at the last learning rate from the history CSV (the optimizer state restarts fresh), appends to the history CSV, and only replaces the saved weights if validation improves. Rows are addressed by position in the full examples frame, because val and test histories include train-period meets. `--history-len 16` adds a GRU (64 units) over the last 16 meets, whose final state joins the MLP input; the model is then named `nn_<dist>_seq`. Saves `checkpoints/nn_<dist>.pt` (weights, model arguments and preprocessor; gitignored), `results/nn_<dist>.csv` (MAE, RMSE and 80% interval coverage per target, split, segment and hidden-input scenario) and `results/nn_<dist>_history.csv` (train and val NLL per epoch).
- `ensemble.py`: combines a trained network (default `nn_studentt_seq`, reloaded from its checkpoint) with the saved LightGBM predictions. Per lift, it takes a weighted average of the two point predictions; the network weight is chosen on val from a 0–1 grid, separately for returning and new lifters. The total is the sum of the averaged lifts, and the ranges are the network's, shifted to the averaged centre. **Fallback:** LightGBM never saw equipment, federation, tested, bodyweight or the meet date missing in training, so if any of these (`NEEDED_BY_LIGHTGBM`) is unknown, the network alone is used; age and country may be missing. All four evaluation scenarios are reported (the three hidden-input ones are network-only). Writes `results/ensemble_<model>.csv` and `results/ensemble_<model>_weights.csv`.
- `nn_model.condition(dist, observed, values, level, factor)`: prediction given some lifts already known (live-meet use): the standard conditional multivariate normal/Student-t. Observed lifts get a zero-width range; `factor` applies interval calibration. `nn_model.conditional` returns the underlying location, scale and degrees of freedom (also used by the attempt models); `conditional_params` gives the full conditional covariance, and `sample_above` draws exactly from it with one lift restricted to at least a given weight (misses are not used as upper bounds: lifters miss below their max).
- `attempts.py`: live-meet attempt models (LightGBM), trained on the val split (2024 and held-out val lifters, where the network's predictions are honest, i.e. not on its own training rows) and evaluated on test; early stopping on 10% of those lifters. One row per recorded attempt of lifts with all three attempts recorded (each ≥ 20 kg) and the best lift equal to the heaviest made attempt, or all three missed. Bombed-out meets (`bombed_clean.parquet`) are included: without them the data never contained three misses of a lift, and the model gave about 100% for a 3rd attempt after two misses (real rate about 45–59%). Their examples are built by `bombed_examples` exactly like full-power ones (from the lifter's earlier full-power meets; bombed meets never enter histories). Yardstick per lift: the network's calibrated prediction `mu`/`scale`/`df`, conditioned on the actual earlier lifts of the meet that have a made attempt (bench on squat, deadlift on squat and bench; a bombed lift is not conditioned on, as in `predict.py`). Make model: classifier on lift, attempt number, weight relative to `mu` and to the last attempt, this lift's earlier attempts, misses in earlier lifts, previous-meet make record, context (sex, equipment, tested, federation, bodyweight, age, `n_prev`) and `p_dist` = P(best ≥ weight | best ≥ heaviest made so far) from the network; monotone constraints keep a heavier weight from being more likely. Weight models: quantile regression (10/50/90%) of the declared weight relative to `mu` (openers) or the previous attempt, rounded to 2.5 kg. Baselines: make rate per lift/attempt/last made, `p_dist`, and the median jump per lift/attempt/last made. The evaluation also reports attempts after a miss and 3rd attempts after two misses. Saves `checkpoints/attempt_make.txt`, `checkpoints/attempt_weight_q{10,50,90}.txt`, `results/attempts.csv` and `results/attempts_calibration.csv` (~10 min on CPU).
- `analysis.py`: analysis of the best network on test rows (all inputs, all lifts known). Writes `results/analysis_summary.csv` and `results/plots/analysis_*.png`: residual correlation between lifts, the good-day relation (one lift's surprise vs the others'), live-meet value (total MAE, range width and coverage before the meet / after squat / after squat+bench), and error vs number of earlier meets (~10 s).
- `predict.py`: the prediction command and its library core. `Predictor` loads the network (with calibration), the LightGBM models and the ensemble weights (no full dataset needed), takes a lifter's history from the local snapshot (`sbd_clean`/`single_clean`), builds that lifter's history and a target row with the normal feature pipeline, and returns centres plus 50/80/95% ranges (`Prediction`, JSON-friendly). Unknown target inputs are hidden as in training, and the ensemble falls back to the network as in `ensemble.py`. Known lifts (live mode) use `condition` (network only). A lift with three misses is bombed (`MeetState.bombed`, `Prediction.bombed`): it is not conditioned on and the output shows no total, while the other lifts are still predicted. `fill_from_last_meet` takes the last meet's age, else its age-class midpoint (then `TargetMeet.age_approx` sets `AgeApprox` = 1 as in training). `TargetMeet` holds the optional inputs, and `fill_from_last_meet` fills missing ones from the last meet (age grows with time; a missing date becomes today). The command line shows two predictions when inputs are missing: as given (unknown) and filled from the last meet. Names match case-insensitively including `#N` variants; several matches → list them, none → new-lifter mode needs `--sex`. Designed so a later web API (and live fetching of OpenPowerlifting lifter CSVs) can call `Predictor` directly. If the attempt models exist, it also predicts the next attempt (`Predictor.next_attempt`, `AttemptPrediction`): from `--squat-attempts 250 -262.5` etc. (negative = missed; `meet_state` finds the current lift; finished lifts with a make condition the lift predictions, and the heaviest made attempt of the lift in progress is a lower bound on today's best of it: `Predictor.predict(..., floors=...)` then summarises 100k exact draws from the conditional distribution restricted to that bound, `nn_model.sample_above`, so the other lifts and the total move with it), the likely declared weight with an 80% range and the chance to make the low/likely/high weight and an optional `--next-weight`. Before the meet this is the squat opener. Unknown inputs are passed to the attempt models as missing. A declared weight outside the 80% weight range gets a warning (`AttemptPrediction.warning`): the make chance is learned from weights lifters chose (often knowing they are in shape for them), so it is nearly flat in the weight (e.g. 93% at 235 kg vs 89% at 285 kg for a predicted best of about 269) and too optimistic for unusually heavy weights. Decision: warning only (option A), no blending with `p_dist`.
- `refresh.py`: downloads OpenPowerlifting's weekly bulk export (zip, about 165 MB, not kept), cleans it and writes `data/live/sbd_clean.parquet` and `single_clean.parquet`. `Predictor.snapshot` prefers these over `data/processed/` and reloads them when they change, so a running server needs no restart. **Never refresh `data/processed/`:** examples, saved predictions and models are aligned to it row by row. No retraining. **Decision: no per-lifter fetching** from `openpowerlifting.org/api/`: their robots.txt disallows it and they ask people to use the bulk export. For newer meets, users upload the CSV they downloaded from their lifter page.
- `web.py` + `static/` (plain HTML, CSS and JavaScript; no framework or build step): the local website. Keep it extremely simple (rpecalculator.com was the reference for simplicity only; the look must stay our own): dark header with the modes as tabs, inputs left and result right (stacked on phones; in live mode the next attempt comes right below the attempts), black and white plus one yellow accent, green/red only for made/missed, no submit button (every change updates). Three modes: Predict Meet, Live Meet and Create Meet (see `meet.py`), plus About. The footer on every page carries OpenPowerlifting's suggested attribution (from the data's `LICENSE.txt`) and a thank-you; keep both. About opens with a small table of the average error of the total (before the meet, after squat, after bench); the other pages only link to it ("Accuracy and limitations"). Its numbers are hard-coded in `index.html` (from `results/ensemble_*.csv` and the `live_meet` rows of `analysis_summary.csv`): update them after retraining. Wording on the site: plain statements, no slogans or rhetorical phrases. FastAPI endpoints: `/api/info`, `/api/lifters?q=` (case- and accent-insensitive name search), `/api/csv` (check an uploaded lifter CSV), `/api/predict` and `/api/entry` (one lifter of a created meet). The server is stateless: an uploaded CSV travels with every request and is never stored. Choosing a lifter prefills the meet inputs from the last meet; emptied ones count as unknown and give the two runs of the command line (unknown / filled). Age and country of a known lifter always come from the history. Live mode: an open attempt with a weight is the declared next attempt; a lift whose remaining attempts are passed counts by its best (`finished_early`), or as bombed. `Predictor.predict`/`next_attempt` take `history=` for uploaded meets, and are safe for overlapping requests (each copies `MeetHistory`). Choosing another lifter clears the attempts. Federations match case-insensitively; unknown ones are rejected. Hidden fieldsets are disabled, so they can't block validation. Show user data with `textContent` only, never as HTML.
- `meet.py`: one lifter of a created meet (`predict_entry`), for the website's Create Meet page, where the user adds lifters by name search (start lists are unstandardised PDFs, so there is no import). Weight classes are the IPF open classes. Bodyweight is the last known one, moved to the nearest value that fits the class; new lifters get the class limit, or unknown in the open class (then no Dots). Only meets before the meet's date are used, so past meets can be replayed; dates before 2025 overlap with training and tuning data, so those rankings look better than they should. `dots()` matches the `Dots` column of all 1.77M results. The page sends one request per lifter (about 50 ms), caches the answers, ranks in the browser and keeps the meet in `localStorage`. Check: Swiss championship 2026-10-17 (KDKS, 84 finishers): all 13 contested classes' winners and 58 of 83 places exactly right, total MAE 15.0 kg (best earlier raw total: 47 places, 15.8 kg).
- `plots.py`: reads the CSVs in `results/` and writes PNGs to `results/plots/`: learning curves, MAE by model, interval coverage, and MAE with inputs hidden. For each entry in `COMPARISONS` whose folders exist, it also writes `improvement_<name>.png`: the change in test MAE per retrained model, target and lifter segment. Each archived folder holds the results before one change: `before_single_lift/` (single-lift history), `before_attempts/` (attempt features), `before_year_age/` (year and age fallback), `before_clip_dedup/` (same-day rule and wide clipping) and `before_data_fixes/` (the reviewer's data fixes); each comparison runs from one folder to the next, the last to the current results. Plots whose inputs don't exist yet are skipped, so it also works with only the baseline results; PNGs are gitignored (regenerate them). Colours are the validated reference palette in fixed order (one colour per model or scenario), with value labels on the bars.

The README shows three images from `docs/`: copies of `results/plots/analysis_live_meet.png` and `analysis_experience.png`, and a screenshot of the live page. After retraining, copy the plots again and update the README's numbers.

## Setup and commands

The project uses [uv](https://docs.astral.sh/uv/) with Python 3.13 (`.python-version`). Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`; commit both.

```sh
uv sync --extra cpu      # CPU-only PyTorch (this dev machine has no GPU)
uv sync --extra cu132    # or: NVIDIA GPU, CUDA 13.2 build of PyTorch
uv run ruff check .      # lint
uv run ruff format .     # format
uv run pyright           # type check (config in pyproject.toml; Pylance in VS Code uses the same)
uv run pytest            # all tests
uv run pytest tests/test_x.py::test_name   # a single test
uv add <pkg>             # add a runtime dependency (uv add --dev for tooling)
uv run python -m powerlifting_predictor.clean      # raw CSV -> sbd_clean + single_clean parquet (~12 s)
uv run python -m powerlifting_predictor.features   # -> history + examples parquet (~6 s)
uv run python -m powerlifting_predictor.baselines  # fit and evaluate baselines (4 LightGBM models; several minutes on CPU)
uv run python -m powerlifting_predictor.train --dist studentt   # or --dist normal; ~11 s/epoch on CPU, max 30 epochs
uv run python -m powerlifting_predictor.train --dist studentt --history-len 16   # sequence model; ~16 s/epoch
uv run python -m powerlifting_predictor.train --dist studentt --history-len 16 --hidden 512 --layers 4 --history-dim 128 --name-suffix _big   # bigger variant
uv run python -m powerlifting_predictor.train --dist studentt --history-len 16 --resume --epochs 20   # continue a saved model (same flags as the original run)
uv run python -m powerlifting_predictor.train --train-rows 20000 --epochs 1   # quick end-to-end check
uv run python -m powerlifting_predictor.ensemble   # after baselines + train: ensemble NN with LightGBM (~30 s)
uv run python -m powerlifting_predictor.plots      # PNGs from results/*.csv into results/plots/
uv run python -m powerlifting_predictor.analysis   # joint-lift analysis plots of the best network (~10 s)
uv run python -m powerlifting_predictor.attempts   # after train: attempt models (next weight, chance to make; ~10 min)
uv run python -m powerlifting_predictor.predict --name "Janne Dvorak" --date 2027-05-29 --bodyweight 105   # predict a lifter
uv run python -m powerlifting_predictor.predict --name "..." ... --squat 280          # live mode: lifts already done
uv run python -m powerlifting_predictor.predict --name "..." ... --squat-attempts 260 270 -280 --bench-attempts 180 --next-weight 190   # live attempts
uv run python -m powerlifting_predictor.predict --sex M --age 25 --bodyweight 83 --equipment Raw   # new lifter
uv run python -m powerlifting_predictor.web        # website on http://localhost:8000 (--host 0.0.0.0: also for a phone in the same network)
uv run python -m powerlifting_predictor.refresh    # weekly: newest lifter data for predictions (~1 min)
```

- PyTorch and Pyro come from an extra, so plain `uv sync` without `--extra` uninstalls it, and so does `uv remove`; run `uv sync --extra cpu` afterwards. `uv run` keeps whatever is installed.
- Code must run on both CPU and GPU: never hard-code a device. Pick it at runtime (`"cuda"` if `torch.cuda.is_available()`, else `"cpu"`) and move models and tensors to it. Heavy training can go to Colab or another GPU machine later.

## Working rules

- **Lint and type-check before handing over code.** Run `uv run ruff check .`, `uv run ruff format .` and `uv run pyright`, and fix all findings before presenting any code. Ruff's config is in `ruff.toml`; Pyright's is under `[tool.pyright]` in `pyproject.toml` (standard mode, with `pandas-stubs` installed).
- **Keep this file up to date.** Whenever commands, structure, tooling or data handling change, update AGENTS.md in the same step.
- **Show progress in anything slow.** A script must never sit silent long enough to look crashed:
  - Long loops (model training, epochs, batches, per-model fits) get a `tqdm` progress bar, ideally showing a live metric such as validation error.
  - Short steps of a few seconds print a status line per step (`print(..., flush=True)`).
  - This applies to new scripts and whenever an existing step becomes slow.
- **Commit as you go.** Make a focused commit whenever a piece of work is finished and lint-clean.
- Installing new libraries is allowed. Add them with `uv add` so they land in `pyproject.toml` and `uv.lock`.

## Modeling decisions

- **Task:** given a lifter's past meets plus the target meet's conditions (date, bodyweight, equipment, tested, federation), predict that meet's SBD total. With an empty history, the same model predicts for a new lifter.
- **Bodyweight, not weight class:** use `BodyweightKg` as a continuous input, so moves between weight classes need no data from the new class. Old and new weight-class systems therefore don't matter, and all years are kept.
- **Targets:** squat, bench and deadlift (best of three attempts) and the total. The PyTorch model predicts the three lifts jointly as a multivariate normal (means plus a 3×3 covariance, `torch.distributions.MultivariateNormal`). The total is their sum, so lifts and total always agree, and the total's range accounts for the lifts being correlated. Rows without a lift breakdown (0.5%) train on the total only.
- **Output:** a range (mean plus uncertainty) rather than a single number.
- **Optional inputs:** only `Sex` is required. Every other target-meet input (federation, bodyweight, age, tested, equipment, date gap, …) may be unknown:
  - During training, each optional input is randomly hidden (about 15% per input per example; "feature dropout").
  - A hidden category uses its "unknown" embedding entry. A hidden number gets a neutral fill value plus a "missing" flag.
  - Don't hard-code defaults such as "same federation as last time". The model infers them from the lifter's history, and the predicted range widens when inputs are missing.
  - For a new lifter with an unknown bodyweight, the caller can simply pass an estimated bodyweight.
  - Evaluation reports accuracy both with all inputs given and with typical inputs hidden.
- **Placing is not used,** neither as input nor as target. Meet rankings can later be derived by predicting every entrant's total.
- **Evaluation:** train, validation and test sets, decided per target row in `splits.py`:
  - 5% of lifters (chosen by a stable sha256 hash of `Name`) are held out entirely as `val`, and another 5% as `test`. They test the new-lifter case.
  - All other rows are split by date: before 2024 is `train`, 2024 is `val`, 2025 onward is `test`.
  - The result is roughly 69% train, 13% val and 18% test. History features may use any earlier meet of the same lifter, including ones from an earlier split.
  - Every lifter's first meet is also a new-lifter example; about half the lifters have only one meet.
- **Baselines first:** "last total", "last total plus average progression", and LightGBM. The neural model has to beat them.

## Attempt features (implemented and trained; little effect)

Attempts are recorded for about 63% of full-power results in scope (87% since 2020). The best lift is a censored measure of capacity: after 3/3 the true maximum may be higher, and a missed heavier attempt (35–52% of results, median 5% above the best) bounds it from above.

- **History steps (sequence model)**, per lift and past meet (full-power and single-lift): attempts made (0–3, standardised), missed-above gap = (heaviest missed attempt − best) / best (0 if none), and an attempts-known flag (so unknown isn't read as 3/3).
- **LightGBM summary features:** the same values from the previous meet, so the ensemble stays fair.
- **Never from the target meet** (that would leak the answer). 4th attempts (<1%), openers/jump sizes and attempt patterns are deliberately left out.
- Implementation: `clean.py` carries the first three attempts of each lift (`ATTEMPT_COLUMNS`). `features.attempt_features` computes per meet `{lift}_made` (successful among recorded attempts; NaN if none recorded) and `{lift}_missed_above` (NaN if unknown), stored in the history table. `prev_{lift}_made` and `prev_{lift}_missed_above` (from the previous full-power meet) are summary features. An attempt weight of 0 counts as unrecorded.
- In the sequence steps, made is divided by 3 and the gap is scaled by 10 and capped at a 30% gap (some huge gaps are token openers, others entry errors such as pounds entered as kg). About 3–5% of meets record only 1–2 attempts of a lift; made then counts among the recorded ones.
- Results from before are kept in `results/before_attempts/` for the comparison plot.
- **Effect (test, total MAE):** ensemble 31.90 → 31.93; sequence model returning 20.91 → 20.92, new lifters 57.46 → 57.84 (same direction on val). Per lift for returning lifters it improved slightly (LightGBM about −0.1 kg, ~1%; sequence model −0.03 to −0.06). Sequence-model val NLL improved (11.566 → 11.546). Likely little new information beyond the sequence of results itself. A second seed (`nn_studentt_seq_seed1`) confirms the effects are real: new lifters' total is +0.42 kg worse (seed mean vs. no attempts), returning lifters' lifts −0.04 to −0.06 kg better. Probably a capacity trade-off in the shared network; the ensemble absorbs it (31.90 → 31.93).

## Live predictions during a meet (implemented)

All three steps are implemented (1 in `nn_model.condition`, 2 and 3 in `attempts.py`; see Results):
1. **Update the remaining lifts as the meet goes on:** condition the joint lift distribution (multivariate normal/Student-t) on lifts already done, e.g. the actual squat sharpens the bench, deadlift and total predictions. No retraining needed.
2. **Chance to make an attempt:** a new model trained on all recorded attempts (made/missed). Inputs: the pre-meet prediction for that lift (centre and spread), the attempt weight relative to it, the attempt number, and the attempts so far in this meet. Our distribution already gives a rough baseline, P(today's max ≥ weight).
3. **Next attempt weight:** predict the next declared weight (jump size) from the attempts so far and the lifter's history.

Caveats: only final attempt weights are recorded (not changes before the attempt), and about 37% of meets have no attempt data.

## Results (test split, MAE in kg; full tables in `results/*.csv`)

Current models (single-lift history, attempt features, calendar year, age fallback, calibrated intervals, same-day equipment rule, wide clipping for strength features, reviewer's data fixes):

| Target | LightGBM | NN Student-t + sequence | Ensemble (sequence + LightGBM) |
|---|---|---|---|
| Squat | 14.6 | 14.3 | **14.2** |
| Bench | 8.8 | 8.6 | **8.6** |
| Deadlift | 14.2 | 14.0 | **14.0** |
| Total | 32.4 | 31.8 | **31.6** |
| Total, returning lifters | 21.8 | 20.8 | **20.7** |
| Total, new lifters | 56.7 | 57.0 | **56.4** |

- **Reviewer's data fixes** (equipment preference for identical same-day totals, 20 kg floor for full-power lifts, names with both sexes dropped, repeated same-day single-lift entries dropped; 6,020 fewer full-power rows, 9,359 fewer single-lift rows): no real effect, as expected for 0.3% of rows. Ensemble total 31.58 → 31.57 (returning 20.76 → 20.72, new 56.39 → 56.44), network 31.82 → 31.80, LightGBM 32.43 → 32.41, hidden-input scenarios 0.02–0.08 kg better, coverage unchanged (79.8%); all within run-to-run noise. Sequence model val NLL 11.523 after 40 epochs (learning rate down to 2e-6). Ensemble weights: returning 0.80 for every lift, new 0.40 / 0.50 / 0.35. Results before are in `results/before_data_fixes/`.
- **Same-day equipment rule and wider clipping:** the data change (2,212 recovered lifters) made the network about 0.2 kg worse (total 31.62 → 31.82; also on the old lifters alone, and val NLL 11.508 → 11.526), while LightGBM improved slightly (32.61 → 32.43); ensemble 31.49 → 31.58. A diagnostic run with the old narrow clipping on the new data gave the same result (val NLL 11.527), so the clipping is not the cause; the recovered lifters' mixed Raw/Equipped histories are a plausible but unconfirmed reason. **Decision: keep the change** (more faithful to the data; the cost is small). Austin Perkins (Dots ~674 at Sheffield V, 928.5 kg at 73.7 kg) is still underestimated: 870 predicted, about 2.7 SD below; elite outliers regress towards the population.

**Attempt models** (`attempts.py`, with bombed-out meets; trained on 1.6M val-split attempts, evaluated on 2.4M test attempts):

| | Model | Baseline |
|---|---|---|
| Make: log loss (all attempts) | **0.440** | 0.460 (make rate per lift/attempt/last made); 0.595 (`p_dist` from the network) |
| Make: AUC | **0.78** | 0.74; 0.67 |
| Make: log loss, 3rd attempt after two misses (made 52%) | **0.663** | 0.689; 0.914 |
| Next weight: MAE (rounded to 2.5 kg) | **4.75 kg** | 5.20 kg (median jump) |
| Next weight: exactly right | **32%** | 28% |

- **Bombed-out meets** were missing before (cleaning keeps only meets with a total), so a 3rd attempt after two misses always looked made: the old model gave 100%, now e.g. 65% for Janne's squat after two misses at 250 (test rate 52%). The old numbers (log loss 0.425, AUC 0.78) were on that filtered population, so they are not comparable; the harder rows raise the log loss.
- **Chance to make:** well calibrated (each 10% bin within about 2 points). Within one lift and attempt number the AUC is only 0.62–0.70 (base rate per attempt 0.50–0.55; `p_dist` 0.55–0.63): lifters choose weights they expect to make, so the outcome is hard to predict beyond the attempt number and whether the last one was made. The network's own `p_dist` alone is much worse (log loss 0.595): an attempt can be missed below one's max (technique, judging), so P(best ≥ weight) is not the chance of a single attempt; as an input it still helps. The monotone constraint cost nothing (0.424 → 0.425 before bomb-outs).
- **Next weight:** openers are the hardest (MAE 13.0 kg squat, 6.3 bench, 9.2 deadlift; baseline 13.3/6.5/9.9), since they inherit the error of the lift prediction. 2nd and 3rd attempts: 1.3–3.2 kg (baseline 1.6–3.8), right to the 2.5 kg step 29–57% of the time. After a miss the median-jump baseline hits the exact weight more often (69% vs 62%: it repeats the weight exactly, the quantile model sometimes rounds to the next step), though the model's MAE is lower (2.21 vs 2.28). The 80% ranges cover 82–86% for openers and 89–95% later (wider than 80% because the rounded bounds are inclusive on a discrete grid).

Previous models (before the same-day rule and wider clipping):

| Target | LightGBM | NN Student-t + sequence | Ensemble (sequence + LightGBM) |
|---|---|---|---|
| Squat | 14.6 | 14.2 | **14.2** |
| Bench | 8.8 | 8.5 | **8.5** |
| Deadlift | 14.2 | 14.0 | **13.9** |
| Total | 32.6 | 31.6 | **31.5** |
| Total, returning lifters | 21.9 | 20.6 | **20.6** |
| Total, new lifters | 56.9 | 56.6 | **56.3** |

- **Year and age fallback** (vs. the attempt-feature models; same direction on val): sequence model total −0.57 kg (new lifters −1.20, returning −0.30), every lift better; ensemble 31.93 → 31.49. LightGBM: new lifters −0.52 but returning +0.18 (on val too), so the ensemble now leans more on the network (network weight then 0.85–0.90 returning, 0.45–0.70 new). Hidden-input scenarios improved too (e.g. no bodyweight 37.5 → 36.9). Sequence model best val NLL 11.546 → 11.508 (epoch 39 of 40, learning rate 6e-5).
- **Calibration** (factors fitted on val: returning 0.92, i.e. 8% narrower; new 1.02): test coverage of the total is now 80.1% for returning and 78.3% for new lifters (79.6% overall), lifts 78–81%. Returning lifters' ranges are narrower and honest; new lifters still slightly under 80% on test because val and test differ a little.

Before year/age, with single-lift history (LightGBM, sequence model, ensemble):

| Target | Last result | LightGBM | NN Student-t + sequence | Ensemble (sequence + LightGBM) |
|---|---|---|---|---|
| Squat | 20.3 | 14.7 | 14.4 | **14.3** |
| Bench | 12.4 | 8.9 | 8.7 | **8.7** |
| Deadlift | 19.4 | 14.4 | 14.2 | **14.1** |
| Total | 47.7 | 32.7 | 32.1 | **31.9** |
| Total, returning lifters | 30.9 | 21.9 | 20.9 | **20.8** |
| Total, new lifters | 86.0 | 57.4 | 57.5 | **57.1** |

- **Single-lift history helped,** mostly for new lifters (no earlier full-power meet, but 7.6% of them have single-lift meets) and the bench: sequence-model total 32.51 → 32.07 (new lifters 58.63 → 57.46, returning 21.02 → 20.91), bench 8.90 → 8.68. LightGBM 32.96 → 32.69. The ensemble network weights for new lifters rose to 0.40–0.55. Coverage unchanged (82%, new lifters 77%). The sequence model converged (`--resume` for 5 more epochs found no improvement).

Before single-lift history:

| Target | LightGBM | NN Gaussian | NN Student-t | NN Student-t + sequence | Ensemble |
|---|---|---|---|---|---|
| Squat | 14.7 | 14.9 | 14.8 | 14.5 | 14.4 |
| Bench | 9.1 | 9.1 | 9.0 | 8.9 | 8.9 |
| Deadlift | 14.5 | 14.6 | 14.5 | 14.3 | 14.3 |
| Total | 33.0 (sum of lift models: 32.8) | 33.2 | 33.0 | 32.5 | 32.3 |
| Total, returning lifters | 21.9 (sum: 21.6) | 21.9 | 21.6 | 21.0 | 21.0 |
| Total, new lifters | 58.1 (sum: 58.0) | 58.9 | 59.0 | 58.6 | 58.0 |

- **Ensemble** (all inputs known): best on every row, but only slightly (total 32.27 vs 32.51 for the sequence model). Network weights chosen on val: 0.80 for returning lifters, 0.15–0.25 for new lifters (LightGBM is slightly better there). 80% coverage unchanged (82%, new lifters 77%). With equipment, federation, tested, bodyweight or the date unknown, it falls back to the network.
- **Sequence model** (GRU over the last 16 meets): about 3–4% better than LightGBM and the summary-feature NN for returning lifters, on every lift and on both val and test. No gain for new lifters, as expected. It converged (learning rate down to 6e-5), with no overfitting (eval-mode NLL: train 11.84, val 11.60, test 11.51). ν is about 6.1, and its 80% ranges cover 82% (new lifters 77%). It is the best model so far.
- **Joint-lift analysis** (`analysis.py`, test): same-day surprises correlate at 0.48 (squat–bench), 0.59 (squat–deadlift) and 0.43 (bench–deadlift); the model's average correlations of 0.52/0.57/0.46 match. One lift's surprise moves the others by about half (in sd units), as the model expects, except in the bad tail: very bad days (z < −2.5) drag the other lifts down more than the model predicts (deadlift −3.0 vs −2.3), suggesting a shared "bad day" cause the single Student-t can't express. Live conditioning: returning lifters' total MAE is 20.6 before the meet → 10.9 after the squat → 8.4 after squat+bench (new lifters 56.6 → 19.2 → 13.6), with 80% range widths of 60 → 32 → 24 kg. Coverage after conditioning is about 77–78% for returning lifters (the calibration factor is fitted unconditioned). Experience: one earlier meet cuts the error from 57 to 22 kg; it is lowest at 3–6 meets (19 kg) and rises slightly for 8+ meets (22 kg), with coverage about 80% throughout.
- **Range levels** (one width factor, fitted at 80%, for all levels; test coverage): returning lifters before the meet are honest at 50/80/95% (within about 1 point); new lifters' 50% ranges are 3–4 points too narrow and their 95% ranges about 1 point too wide (heavier tails than the Student-t); after the squat, returning lifters are 2–3 points narrow at 50/80%. All 95% ranges are within about 1.5 points. Per-level factors would remove the gaps; not needed for now.
- **Run-to-run noise is tiny:** two seeds of the same sequence model differ by ≤0.03 kg on totals for all/returning lifters and ≤0.08 kg for new lifters (val NLL 11.546 vs 11.544, identical coverage). Differences above about 0.1 kg are real.
- **Bigger model not worth it:** `nn_studentt_seq_big` (MLP 512×4, GRU 128) gains only 0.1 kg on the total (32.43 vs 32.51; returning lifters 20.89 vs 21.02) for about 3× the training time and 5× the size. Model capacity is not the bottleneck; keep `nn_studentt_seq` (256×3, GRU 64) as the main model. Further gains have to come from more information (e.g. attempts, single-lift meets) or ensembling.
- **Near the data's limit:** three model types land within about 1 kg of each other. Returning lifters are off by about 4.3% of their total, partly irreducible meet-to-meet variation.
- **Accuracy:** the first neural model (summary features + MLP) ties with LightGBM; all differences are under 1 kg.
- **Student-t vs. Gaussian:** Student-t is better. Its test NLL is 11.57 vs. 11.84, and its 80% ranges cover 82% of test results vs. 85% (the Gaussian ranges are too wide). The learned ν is about 5.8, so the errors are clearly heavy-tailed. Use Student-t by default.
- **Calibration gap:** for new lifters, both models' 80% ranges cover only 77%, i.e. they are slightly too narrow.
- **Hidden inputs (Student-t, total MAE):** no federation +1%, no bodyweight +16%, only sex and history +33%. Federation adds little beyond the history and the tested flag.
- **No overfitting:** in eval mode, the train NLL (11.90) is *worse* than val (11.65) and test (11.57), because the pre-2024 data is noisier. Val NLL never rose during training.
- **Convergence:** Student-t converged (learning rate halved down to 1.6e-5, val NLL flat). The Gaussian model was still improving slightly when it hit the 30-epoch cap.
- **Baselines:** summing the three LightGBM lift models is slightly better than predicting the total directly. Extrapolating the average progression is worse than repeating the last result. Lift errors partly cancel in the total. Errors are heavy-tailed (RMSE/MAE about 1.6).

## Data

`data/` is gitignored; don't commit it.

- Raw dataset: `data/raw/openpowerlifting-2026-12-05/openpowerlifting-2026-12-05-80016dd6.csv`, the full OpenPowerlifting export (snapshot 2026-12-05): all federations, tested and untested, about 4.1M rows, 836 MB. Source: https://openpowerlifting.gitlab.io/opl-csv/files/openpowerlifting-latest.zip
- The full column spec is in `README.txt` next to the CSV. Read it before writing parsing or feature code.
- Load the CSV with a dataframe library and read only the columns you need. Avoid reading it line by line in Python.

### Agreed data scope

- **Event:** `SBD` only, with a valid `TotalKg`.
- **Equipment:** keep `Raw`, `Wraps` and `Single-ply`; drop `Multi-ply`, `Unlimited` and `Straps`.
- **Federations:** drop the Texas high-school federations `THSPA` and `THSWPA`. They are about 28% of the SBD results: teenagers, Single-ply or Unlimited equipment only, and 94% missing `Age`.
- **Plausibility:** `BodyweightKg` must be present and between 30 and 300 kg, `TotalKg` at least 50 kg and every given best lift at least 20 kg (removes child lifters and entry errors). The `Mx` sex category (164 rows) is dropped.
- **Duplicates:** same lifter, same day and same total are collapsed into one row (one performance listed in several divisions), keeping the preferred equipment's row (Raw, else Wraps, else Single-ply). Different totals on the same day count as one lifter in several equipment divisions (e.g. USAPL Raw and Equipped Nationals) only if every row has a different equipment, the same sex and federation, and bodyweights within 2 kg; then the Raw row is kept (else Wraps, else Single-ply). Any other same-day conflict is probably two people sharing a name, and every row of that name is dropped. The equipment rule recovered 2,212 lifters (21,964 meets), e.g. Austin Perkins #1. A name recorded as both sexes (on different days) is also probably two people and is dropped (about 5,500 rows).
- **Result:** 1,773,566 rows, 627,804 lifters, 313k of them with 2+ meets, giving about 1.13M "previous meet → next meet" pairs.
- **Drug testing:** `Tested` is a model input. It describes the meet's category, not the lifter: an untested result can come from a drug-free lifter, and moving from tested to untested meets can raise a lifter's total sharply. Treat the history of tested and untested meets as signal.
- We use only the full dataset. The IPF-only OpenIPF export was dropped because it is a strict subset and leaves gaps in the histories of lifters who also compete outside the IPF.

### Dataset quirks that affect modeling

- **One row = one lifter at one meet.** To build per-lifter histories, group by `Name` and sort by `Date` (ISO `YYYY-MM-DD`). Lifters who share a name are told apart by a `#N` suffix (`John Doe #1`), so `Name` is the lifter ID.
- **`TotalKg` is empty** when the lifter bombed out or was disqualified. `Place` can be a number or `G` (guest), `DQ`, `DD` (doping DQ), or `NS` (no-show).
- **Totals are only comparable within the same `Event` and `Equipment`.** `SBD` is full power; `B`, `BD` and the others are partial events. `Raw` and `Single-ply` totals differ a lot.
- **Attempt columns** (`Squat1Kg`, etc.) use negative values for failed attempts. 4th attempts don't count toward the total. Many federations only report the `Best3*Kg` columns.
- **`Age`** is either exact (`23`) or approximate (`23.5`, meaning 23 or 24). It is often missing; `features.py` fills it from `AgeClass`/`BirthYearClass` midpoints where possible (`AgeApprox` flag).
- **Undetected name collisions:** the source doesn't always tell apart people who share a name. `clean.py` only catches collisions on the same day; collisions across different days may remain and show up as implausible jumps in bodyweight or total.
- **CSV format:** no quoted fields and no commas inside fields.
