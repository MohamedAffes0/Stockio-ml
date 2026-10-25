"""Time splitting: monthly cutoffs, training / validation / test."""

import pandas as pd

from stockio.features.recommendations import HORIZON, RecData

FIRST_CUTOFF = "2024-07-01"

def month_cutoffs(data: RecData) -> list[int]:
    """Month starts whose 30-day window is entirely within the data."""
    last_day = data.now_day - 1
    days = pd.date_range(FIRST_CUTOFF, data.date(last_day), freq="MS")
    return [(d - data.start).days for d in days if (d - data.start).days + HORIZON - 1 <= last_day]

def split_cutoffs(data: RecData) -> dict[str, list[int] | int]:
    """Test = last complete month, validation = the preceding month.

    For training, a cutoff every 15 days (more examples), provided its 30-day
    window ends before the start of validation: no validation purchase can be
    used as a training label.
    """
    cuts = month_cutoffs(data)
    valid, test = cuts[-2], cuts[-1]
    first = (pd.Timestamp(FIRST_CUTOFF) - data.start).days
    return {"train": list(range(first, valid - HORIZON + 1, 15)), "valid": valid, "test": test}
