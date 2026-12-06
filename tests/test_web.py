import io
import zipfile

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from powerlifting_predictor import refresh
from powerlifting_predictor.clean import CLEAN_PARQUET, COLUMNS
from powerlifting_predictor.train import CHECKPOINT_DIR
from powerlifting_predictor.web import (
    PredictRequest,
    app,
    finished_early,
    fold,
    known_federation,
    read_lifter_csv,
    summary,
    targets,
)

needs_models = pytest.mark.skipif(
    not ((CHECKPOINT_DIR / "attempt_make.txt").exists() and CLEAN_PARQUET.exists()),
    reason="needs trained models and data",
)


def _raw(**overrides) -> pd.DataFrame:
    """Two full-power meets and a bench-only one, like an OpenPowerlifting lifter CSV."""
    meet = dict.fromkeys(COLUMNS)
    meet.update(Name="Zoë Test", Sex="F", Event="SBD", Equipment="Raw", Age=25.0, Tested="Yes")
    meet.update(BodyweightKg=63.0, Federation="IPF", Country="Switzerland", Dots=380.0)
    meet.update(Best3SquatKg=130.0, Best3BenchKg=70.0, Best3DeadliftKg=160.0, TotalKg=360.0)
    bench = {"Event": "B", "Best3SquatKg": None, "Best3DeadliftKg": None, "TotalKg": 70.0}
    rows = [
        {**meet, "Date": "2025-05-01"},
        {**meet, "Date": "2024-09-01", **bench},
        {**meet, "Date": "2024-05-01", "Age": 24.0},
    ]
    return pd.DataFrame(rows, columns=COLUMNS).assign(**overrides)


def _csv(**overrides) -> str:
    return _raw(**overrides).to_csv(index=False)


def test_read_lifter_csv_cleans_and_sorts_the_meets():
    sbd, single = read_lifter_csv(_csv())
    assert sbd["Date"].dt.year.tolist() == [2024, 2025] and len(single) == 1
    info = summary(sbd)
    assert info["name"] == "Zoë Test" and info["meets"] == 2 and info["date"] == "2025-05-01"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello",
        "a,b\n1,2\n",
        _csv(Name=["A", "B", "C"]),
        _csv(Date="x"),
        _csv(Event="B"),
        _csv(Dots="x"),
        "a," * 500,
    ],
)
def test_read_lifter_csv_rejects_other_files(text):
    with pytest.raises(ValueError, match="CSV"):
        read_lifter_csv(text)


def test_fold_ignores_case_and_accents():
    assert fold(pd.Series(["Zoë MÜLLER"])).tolist() == ["zoe muller"]


def test_finished_early():
    attempts, known = finished_early({"squat": [200, -210], "bench": [100]}, ["squat"])
    assert attempts == {"bench": [100]} and known == {"squat": 200}
    assert finished_early({"squat": [-200]}, ["squat"]) == ({"squat": [-200] * 3}, {})  # bombed
    with pytest.raises(ValueError, match="without any attempt"):
        finished_early({}, ["squat"])


def test_known_federation():
    assert known_federation(" ipf ", ["IPF", "USAPL"]) == "IPF"
    assert known_federation("  ", ["IPF"]) is None and known_federation(None, []) is None
    with pytest.raises(ValueError, match="Unknown federation"):
        known_federation("Foo", ["IPF"])


def test_targets_fill_missing_meet_inputs_in_a_second_run():
    sbd, _ = read_lifter_csv(_csv())
    complete = {"date": "2026-05-01", "bodyweight": 64, "equipment": "Raw", "tested": True}
    ((title, only),) = targets(
        PredictRequest.model_validate({**complete, "federation": "IPF"}), sbd
    )
    assert title == "" and only.unknown() == []  # age and country come from the history
    assert only.age == pytest.approx(26.0, abs=0.01)
    (title, given), (_, filled) = targets(PredictRequest.model_validate(complete), sbd)
    assert "federation" in title and given.unknown() == ["federation"]
    assert filled.federation == "IPF" and filled.bodyweight == 64


def test_refresh_reads_the_csv_inside_the_zip_and_swaps_files(tmp_path):
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("export/README.txt", "x")
        archive.writestr("export/openpowerlifting-2026-01-01.csv", _csv())
    raw = refresh.read_zip(file)
    assert len(raw) == 3
    path = tmp_path / "live" / "sbd.parquet"
    refresh.write(raw, path)
    assert len(pd.read_parquet(path)) == 3 and [p.name for p in path.parent.iterdir()] == [
        path.name
    ]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


@needs_models
def test_page_search_and_info(client):
    page = client.get("/").text
    assert "Powerlifting Predictor" in page
    assert "This page uses data from the OpenPowerlifting project" in page  # attribution
    assert client.get("/app.js").status_code == 200
    assert "IPF" in client.get("/api/info").json()["federations"]
    assert client.get("/api/lifters", params={"q": "ja"}).json() == []  # too short
    found = client.get("/api/lifters", params={"q": "AUSTIN perkins"}).json()
    assert found[0]["name"].startswith("Austin Perkins")


@needs_models
def test_predict_from_csv_live(client):
    meet = {"date": "2026-05-01", "bodyweight": 64, "equipment": "Raw", "tested": True}
    body = {"csv": _csv(), **meet, "federation": "IPF", "live": True}
    before = client.post("/api/predict", json=body).json()
    assert len(before["runs"]) == 1 and before["next_attempt"]["lift"] == "squat"
    rows = {r["lift"]: r for r in before["runs"][0]["rows"]}
    lifts = sum(rows[x]["centre"] for x in ["squat", "bench", "deadlift"])
    assert rows["total"]["centre"] == pytest.approx(lifts)

    attempts = {"squat": [125, 135], "bench": [67.5]}
    after = client.post(
        "/api/predict",
        json={**body, "attempts": attempts, "passed": ["squat"], "next_weight": 72.5},
    ).json()
    rows = {r["lift"]: r for r in after["runs"][0]["rows"]}
    assert rows["squat"]["status"] == "done" and rows["squat"]["centre"] == 135
    assert rows["bench"]["ranges"][2][0] >= 67.5  # already made
    assert after["next_attempt"]["attempt"] == 2 and after["next_attempt"]["declared"] == 72.5

    nine = {"squat": [125, 130, 135], "bench": [65, 70, 72.5], "deadlift": [150, 160, 165]}
    finished = client.post("/api/predict", json={**body, "attempts": nine}).json()
    assert {r["status"] for r in finished["runs"][0]["rows"]} == {"done"}
    assert finished["runs"][0]["rows"][3]["centre"] == 372.5 and not finished["next_attempt"]

    bombed = client.post("/api/predict", json={**body, "attempts": {"squat": [-130] * 3}}).json()
    assert [r["status"] for r in bombed["runs"][0]["rows"]] == [
        "bombed",
        *["predicted"] * 2,
        "bombed",
    ]


@needs_models
@pytest.mark.parametrize(
    "body",
    [
        {},  # new lifter without a sex
        {"name": "Nobody Of This Name"},
        {"csv": "hello"},
        {"csv": _csv(), "date": "2020-01-01"},  # before the last meet
        {"sex": "F", "bodyweight": 5},
        {"sex": "F", "federation": "Foo"},
        {"sex": "F", "attempts": {"squat": [0]}},
        {"sex": "F", "attempts": {"bench": [100]}},  # bench before the squat
    ],
)
def test_predict_rejects_bad_requests(client, body):
    response = client.post("/api/predict", json=body)
    assert response.status_code == 422 and isinstance(response.json()["detail"], str)


@needs_models
def test_malformed_json_numbers_and_text_are_rejected(client):
    for content in ['{"sex": "F", "bodyweight": NaN}', '{"name": "\\ud800"}']:
        response = client.post("/api/predict", content=content)
        assert response.status_code == 422


ENTRY = {"sex": "M", "weight_class": "83", "equipment": "Raw", "tested": True}


@needs_models
def test_entry_uses_only_meets_before_the_date(client):
    sbd = client.app.state.predictor.snapshot()[0]
    name = sbd["Name"].value_counts().index[0]
    meets = sbd[sbd["Name"] == name]
    sex, date = str(meets["Sex"].iloc[0]), meets["Date"].iloc[3]
    body = {**ENTRY, "name": name, "sex": sex, "weight_class": "84" if sex == "F" else "83"}
    answer = client.post("/api/entry", json={**body, "date": str(date.date())}).json()
    assert answer["meets"] == 3 and answer["range"][0] < answer["total"] < answer["range"][1]
    first = client.post("/api/entry", json={**body, "date": "1950-01-01"}).json()
    assert first["meets"] == 0


@needs_models
def test_entry_new_lifter_and_bad_requests(client):
    body = {**ENTRY, "date": "2027-01-01"}
    assert client.post("/api/entry", json=body).json()["bodyweight"] == 83
    heavy = client.post("/api/entry", json={**body, "weight_class": "120+"}).json()
    assert heavy["total"] > 0 and heavy["bodyweight"] is None and heavy["dots"] is None
    for wrong in [{"weight_class": "84"}, {"federation": "Foo"}, {"name": "Nobody Here"}]:
        response = client.post("/api/entry", json={**body, **wrong})
        assert response.status_code == 422 and isinstance(response.json()["detail"], str)
