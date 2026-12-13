from videodoxxer.data.aircraft_db import classify_aircraft, is_propeller_aircraft


def test_classify_aircraft():
    assert classify_aircraft("PC12") == "turboprop"
    assert classify_aircraft("C172") == "prop"
    assert classify_aircraft("A320") == "jet"
    assert classify_aircraft("B738") == "jet"
    assert classify_aircraft("R44") == "heli"
    assert is_propeller_aircraft("PC12") is True
    assert is_propeller_aircraft("B738") is False
    assert is_propeller_aircraft(None, include_unknown=True) is True
    assert is_propeller_aircraft(None, include_unknown=False) is False
