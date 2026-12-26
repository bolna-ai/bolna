from bolna.helpers.analytics_helpers import update_extraction_details


def test_extraction_counts_accumulate_per_field_and_value():
    data = {"extraction_details": {}}
    for outcome in ("yes", "no", "yes"):
        update_extraction_details(data, {"extracted_data": {"outcome": outcome, "language": "en"}})

    assert data["extraction_details"] == {"outcome": {"yes": 2, "no": 1}, "language": {"en": 3}}


def test_extracted_value_can_also_be_a_field_name():
    data = {"extraction_details": {"city": {"Paris": 1}, "destination": {"Rome": 1}}}
    update_extraction_details(data, {"extracted_data": {"destination": "city"}})

    assert data["extraction_details"]["destination"] == {"Rome": 1, "city": 1}
