# powerlifting_predictor
Predict someones future powerlifting total using data from OpenPowerlifting.

## Website

With the trained models and data in place (see AGENTS.md):

```sh
uv run python -m powerlifting_predictor.web       # then open http://localhost:8000
uv run python -m powerlifting_predictor.refresh   # weekly: get the newest meets
```

## Thanks

This project uses data from the OpenPowerlifting project, https://www.openpowerlifting.org.
You may download a copy of the data at https://gitlab.com/openpowerlifting/opl-data.

Thank you to everyone who contributes to it. This project would not exist without you.
