"""One lifter of a made-up meet: weight class, expected total and Dots before the meet.

Used by the website's "Create meet" page, which ranks the lifters. Only meets before the meet's
date are used, so past meets can be predicted as well.
"""

from dataclasses import dataclass, replace

import numpy as np

from powerlifting_predictor.predict import History, Predictor, TargetMeet, fill_from_last_meet

# IPF open classes (upper limits in kg); above the last one is the open class, e.g. "120+".
LIMITS: dict[str, list[int]] = {
    "M": [59, 66, 74, 83, 93, 105, 120],
    "F": [47, 52, 57, 63, 69, 76, 84],
}
CLASSES = {sex: [*map(str, limits), f"{limits[-1]}+"] for sex, limits in LIMITS.items()}

# Dots = 500 * total / polynomial(bodyweight), with the bodyweight limited to a range.
DOTS = {
    "M": ([-0.0000010930, 0.0007391293, -0.1918759221, 24.0900756, -307.75076], 40, 210),
    "F": ([-0.0000010706, 0.0005158568, -0.1126655495, 13.6175032, -57.96288], 40, 150),
}


@dataclass
class Entry:
    total: float
    range: tuple[float, float]  # 80%
    bodyweight: float | None  # used for the prediction
    dots: float | None  # None without a bodyweight
    meets: int  # earlier full-power meets used


def weight_class(sex: str, bodyweight: float) -> str:
    return CLASSES[sex][int(np.searchsorted(LIMITS[sex], bodyweight))]


def class_bodyweight(sex: str, name: str, last: float | None) -> float | None:
    """The last known bodyweight, moved to the nearest one that fits the class. Without one:
    the class limit, or unknown in the open class."""
    position = CLASSES[sex].index(name)
    limits = LIMITS[sex]
    upper = limits[position] if position < len(limits) else None
    if last is None:
        return upper
    lower = limits[position - 1] + 0.1 if position else 0.0
    return max(last, lower) if upper is None else min(max(last, lower), float(upper))


def dots(sex: str, bodyweight: float, total: float) -> float:
    coefficients, low, high = DOTS[sex]
    return float(500 * total / np.polyval(coefficients, np.clip(bodyweight, low, high)))


def predict_entry(
    predictor: Predictor, history: History, sex: str, name: str, target: TargetMeet
) -> Entry:
    """Predict a lifter in weight class `name` at `target` (date required) from the meets in
    `history` before that date; without any, as a new lifter."""
    date = target.date
    if date is None:
        raise ValueError("the meet needs a date")
    sbd, single = (meets[meets["Date"] < date].reset_index(drop=True) for meets in history)
    last = None if sbd.empty else float(sbd["BodyweightKg"].iloc[-1])
    bodyweight = class_bodyweight(sex, name, last)
    target = replace(target, sex=sex, bodyweight=bodyweight)
    if not sbd.empty:
        filled = fill_from_last_meet(target, sbd)
        target = replace(
            target, age=filled.age, age_approx=filled.age_approx, country=filled.country
        )
    lifter = None if history[0].empty else str(history[0]["Name"].iloc[0])
    prediction = predictor.predict(lifter, target, history=(sbd, single))
    total = prediction.mean["total"]
    return Entry(
        total=total,
        range=prediction.ranges[0.8]["total"],
        bodyweight=bodyweight,
        dots=None if bodyweight is None else dots(sex, bodyweight, total),
        meets=len(sbd),
    )
