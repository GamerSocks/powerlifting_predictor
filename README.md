# Powerlifting Predictor

Predicts a lifter's squat, bench, deadlift and total at their next meet from their
[OpenPowerlifting](https://www.openpowerlifting.org) history. During a meet, it updates after every
attempt and estimates the next attempt and the chance to make it. You can also create a meet with any
lifters and see the predicted ranking per weight class and by Dots.

![Live meet page](docs/website.png)

## Accuracy

Average error of the predicted total, on 326,000 meets not used for training:

| | Repeating the last total | This model |
|---|---|---|
| Lifters with past meets | 31 kg | **21 kg** |
| First meet | 86 kg* | **56 kg** |

\* No last total exists, so this is the median for the lifter's sex and equipment.

**The error shrinks during the meet.** For lifters with past meets it falls from 21 kg to 11 kg after
the squat and 8 kg after the bench. About 80% of totals land inside the 80% range.

![Error, range width and coverage before and during the meet](docs/live_meet.png)

**One past meet is enough for most of the gain.** More meets change little.

![Error and coverage by number of earlier meets](docs/experience.png)

The charts show the neural network alone; the table shows the full model.

## Limitations

- The model sees only meet results, not training, injuries or weight cuts.
- It tends to underestimate exceptional lifters.
- The chance to make an attempt is too optimistic for unusually heavy weights.

## How it works

A neural network reads the lifter's last 16 meets and predicts the three lifts together, with their
uncertainty and how they move together on the day. Before the meet, its prediction is averaged with
LightGBM. Separate LightGBM models predict the attempts. Trained on 1.2 million results.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Data and trained models are not in the repository: download
and unpack the [OpenPowerlifting export](https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html),
then build them once.

```sh
uv sync --extra cpu
uv run python -m powerlifting_predictor.clean --input path/to/openpowerlifting.csv
uv run python -m powerlifting_predictor.features
uv run python -m powerlifting_predictor.baselines
uv run python -m powerlifting_predictor.train --dist studentt --history-len 16 --epochs 40
uv run python -m powerlifting_predictor.ensemble
uv run python -m powerlifting_predictor.attempts
```

Start the website on http://localhost:8000:

```sh
uv run python -m powerlifting_predictor.web
```

Update the lifter data (published weekly), without retraining:

```sh
uv run python -m powerlifting_predictor.refresh
```

Details on data, models and results are in [AGENTS.md](AGENTS.md).

## Data and thanks

This project uses data from the OpenPowerlifting project, https://www.openpowerlifting.org.
You may download a copy of the data at https://gitlab.com/openpowerlifting/opl-data.

Thank you to everyone who contributes to it.

The code is under the [MIT License](LICENSE).
