"""ICAO aircraft type-code classification (propeller / turboprop / jet / helicopter)."""

from __future__ import annotations

# Common single-engine & twin-engine piston propeller aircraft (ICAO type codes)
PISTON_PROP_CODES: frozenset[str] = frozenset({
    "C150", "C152", "C172", "C177", "C180", "C182", "C185", "C206", "C207", "C210",
    "C310", "C337", "C340", "C402", "C404", "C414", "C421",
    "PA18", "PA22", "PA23", "PA24", "PA28", "P28A", "P28B", "P28R", "P28T",
    "PA30", "PA31", "PA32", "PA34", "PA38", "PA44", "PA46",
    "BE23", "BE24", "BE33", "BE35", "BE36", "BE55", "BE58", "BE76",
    "SR20", "SR22", "DA20", "DA40", "DA42", "DA62",
    "M20P", "M20T", "M20J", "M20K", "M20R",
    "AA5", "AG5B", "G115", "DR40", "R216", "TB10", "TB20", "TB21",
    "RV4", "RV6", "RV7", "RV8", "RV9", "RV10", "RV12", "RV14",
    "ULAC", "FDCT", "WT9", "P208", "P206", "P06T", "P202", "P92", "EV97", "FOX",
    "BN2P", "DC3", "DHC2", "DHC3", "AN2", "Y12", "P68", "AC11", "AC50", "AC68",
})

# Common turboprop aircraft (strong blade-pass harmonics 50-300 Hz!)
TURBOPROP_CODES: frozenset[str] = frozenset({
    "PC12", "PC21", "PC6T", "PC9", "TBM7", "TBM8", "TBM9",
    "BE9L", "BE9T", "BE20", "B350", "BE30", "BE10", "B190",
    "C208", "C425", "C441", "PAY1", "PAY2", "PAY3", "PAY4",
    "DH8A", "DH8B", "DH8C", "DH8D", "DHC6", "DHC4", "DHC5",
    "AT43", "AT45", "AT46", "AT72", "AT75", "AT76",
    "SF34", "SB20", "F50", "F27", "JS31", "JS32", "JS41",
    "SW3", "SW4", "E120", "E110", "SH33", "SH36", "BN2T",
    "P180", "MU2", "AC90", "AC95", "C130", "C30J", "A400",
    "KODI", "EPIC", "E500", "P750", "L410", "AN24", "AN26",
})

# Common jets (broadband roar; only useful very close to airports)
JET_PREFIXES: tuple[str, ...] = (
    "A31", "A32", "A33", "A34", "A35", "A38", "A20N", "A21N", "A19N", "BCS",
    "B71", "B72", "B73", "B74", "B75", "B76", "B77", "B78", "B38M", "B39M",
    "E135", "E145", "E170", "E175", "E190", "E195", "E290", "E295",
    "CRJ", "GLF", "GLEX", "GL5T", "GL7T", "CL30", "CL35", "CL60",
    "C510", "C525", "C550", "C560", "C56X", "C650", "C680", "C700", "C750",
    "E50P", "E55P", "LJ", "FA", "F900", "F2TH", "HDJT", "PC24", "PRM1", "BE40",
)

HELI_CODES: frozenset[str] = frozenset({
    "R22", "R44", "R66", "B06", "B206", "B407", "B412", "B429", "EC35", "EC45",
    "EC30", "EC20", "EC55", "AS50", "AS55", "A109", "A139", "A169", "S76", "S92",
    "MD50", "H500", "UH1", "H60", "NH90", "EC75",
})


def classify_aircraft(type_code: str | None) -> str:
    """Classify an ICAO aircraft type code into 'prop', 'turboprop', 'heli', 'jet', or 'unknown'."""
    if not type_code:
        return "unknown"
    code = type_code.strip().upper()
    if code in PISTON_PROP_CODES:
        return "prop"
    if code in TURBOPROP_CODES:
        return "turboprop"
    if code in HELI_CODES:
        return "heli"
    if code.startswith(JET_PREFIXES):
        return "jet"
    return "unknown"


def is_propeller_aircraft(type_code: str | None, include_unknown: bool = True) -> bool:
    """Return True if aircraft is likely propeller/turboprop (or unknown when include_unknown=True)."""
    cat = classify_aircraft(type_code)
    if cat in ("prop", "turboprop"):
        return True
    if cat == "unknown":
        return include_unknown
    return False
