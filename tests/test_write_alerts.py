"""
Tests for the comparison between open alerts and computed alerts (no database needed).
"""

from stockio.db import plan_alert_changes

OPEN = (1, "stockout_risk", 10, "warning", "Couverture 5 j")


def _row(entity_id: int, severity: str = "warning", message: str = "Couverture 5 j") -> tuple:
    return ("stockout_risk", "product", entity_id, severity, message)


def test_open_alert_is_updated_when_it_worsens():
    insert, update, resolve = plan_alert_changes(
        [OPEN], [_row(10, "critical", "Stock épuisé")], ("stockout_risk",)
    )
    assert (insert, update, resolve) == ([], [("critical", "Stock épuisé", 1)], [])


def test_unchanged_alert_is_left_alone():
    assert plan_alert_changes([OPEN], [_row(10)], ("stockout_risk",)) == ([], [], [])


def test_complete_list_resolves_absent_alerts_even_when_empty():
    assert plan_alert_changes([OPEN], [], ("stockout_risk",)) == ([], [], [1])


def test_partial_list_keeps_other_alerts_open():
    insert, update, resolve = plan_alert_changes([OPEN], [_row(11)], ())
    assert (insert, update, resolve) == ([_row(11)], [], [])
