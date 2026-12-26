from datetime import datetime, timedelta, timezone

import pytest

from bolna.helpers.analytics_helpers import update_historical_spread, update_historical_values


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        (1, [2, 3, 4, 5, 6]),
        (2, [3, 4, 5, 0, 6]),
        (4, [5, 0, 0, 0, 6]),
        (5, [0, 0, 0, 0, 6]),
        (7, [0, 0, 0, 0, 6]),
    ],
)
def test_five_day_history_advances_by_elapsed_intervals(days, expected):
    last_update = datetime.now(timezone.utc) - timedelta(days=days, hours=1)
    assert update_historical_values([1, 2, 3, 4, 5], 6, last_update.isoformat(), should_increment=True) == expected


def test_average_duration_uses_the_conversation_count_before_the_new_call():
    history = {
        "number_of_conversations_in_past_5_days": [],
        "cost_past_5_days": [],
        "average_duration_past_5_days": [],
    }
    data = {"last_updated_at": datetime.now(timezone.utc).isoformat(), "historical_spread": history}

    for duration in (10, 30):
        update_historical_spread(data, {"total_cost": 1, "conversation_time": duration})

    assert history["number_of_conversations_in_past_5_days"][-1] == 2
    assert history["average_duration_past_5_days"][-1] == 20
