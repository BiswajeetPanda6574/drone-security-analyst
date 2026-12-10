"""Turns a frame description into structured detections.

This stands in for a vision-language model. Real frames would go through a VLM that
returns text like the descriptions below; everything downstream only sees this output,
so swapping in a real model changes this file and nothing else.
"""

from __future__ import annotations

import re

from .models import Detection, Frame

ZONE_ALIASES = {
    "main gate": "main gate",
    "gate": "main gate",
    "garage": "garage",
    "warehouse": "warehouse",
    "perimeter fence": "perimeter fence",
    "fence": "perimeter fence",
    "parking lot": "parking lot",
    "parking": "parking lot",
    "back yard": "back yard",
    "backyard": "back yard",
    "office entrance": "office entrance",
    "office": "office entrance",
    "loading dock": "loading dock",
}
_ZONE_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(a) for a in ZONE_ALIASES), key=len, reverse=True)) + r")\b",
    re.I,
)

COLORS = {"blue", "white", "red", "black", "silver", "grey", "gray", "green", "yellow", "orange"}
MAKES = {"ford": "Ford", "toyota": "Toyota", "honda": "Honda", "tesla": "Tesla", "bmw": "BMW", "tata": "Tata"}
MODELS = {
    "f150": ("F150", "truck"),
    "f-150": ("F150", "truck"),
    "camry": ("Camry", "car"),
    "civic": ("Civic", "car"),
}
TYPES = {
    "truck": "truck", "pickup": "truck", "lorry": "truck",
    "van": "van", "car": "car", "sedan": "car", "hatchback": "car",
    "suv": "suv", "motorcycle": "motorcycle", "bike": "motorcycle", "bus": "bus",
    "vehicle": "vehicle",   # a vision model that cannot tell the type just says "vehicle"
}
_VEHICLE_TOKEN = re.compile(r"[a-z0-9\-]+", re.I)

PERSON_WORDS = {
    "person": "Person", "people": "Person", "persons": "Person",
    "man": "Person", "woman": "Person", "men": "Person", "women": "Person",
    "pedestrian": "Person", "individual": "Person", "intruder": "Intruder",
    "guard": "Security guard", "worker": "Worker", "visitor": "Visitor",
}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "a": 1, "an": 1}

# Order matters: the first match wins.
ACTIVITIES = [
    ("climbing", r"\b(climbing|scaling|jumping over)\b"),
    ("running", r"(?<!engine )\b(running|sprinting)\b"),   # "engine running" is not a person running
    ("entering", r"\b(enters|entering|entered|arrives|arriving)\b"),
    ("exiting", r"\b(exits|exiting|exited|leaves|leaving|departs)\b"),
    ("parked", r"\b(parked|parking)\b"),
    ("carrying", r"\b(carrying|loading|unloading)\b"),
    ("stationary", r"\b(standing|loitering|lingering|waiting|looking|watching|idling|stopped)\b"),
    ("walking", r"\b(walking|strolling)\b"),
]

HAZARDS = [
    ("smoke", "Smoke", r"\bsmoke\b"),
    ("fire", "Fire", r"\b(fire|flames?)\b"),
    ("open_door", "Open door", r"\b(door (open|ajar)|open door|propped open)\b"),
    ("forced_entry", "Forced entry", r"\b(forced entry|broken lock|broken window|breach)\b"),
]

# Items that make a person worth a closer look, whatever the time of day.
SUSPICIOUS_ITEMS = r"\b(crowbar|pry bar|bolt cutters?|lock ?picks?|weapon|knife|gun|pistol|rifle|firearm)\b"

# A clause containing one of these is describing absence, so we do not detect from it.
_NEGATION = re.compile(r"\b(no|nobody|none|without|empty|absent|dissipated|cleared)\b", re.I)
_CLAUSE_SPLIT = re.compile(r"[;.]| while ")


def _zone_in(clause: str, fallback: str) -> str:
    m = _ZONE_RE.search(clause)
    return ZONE_ALIASES[m.group(1).lower()] if m else fallback


# People do not "park" and vehicles do not "carry" or "climb": only accept activities that fit the subject.
VEHICLE_ACTIVITIES = {"entering", "exiting", "parked", "stationary"}
PERSON_ACTIVITIES = {"climbing", "running", "entering", "exiting", "carrying", "stationary", "walking"}


def _activity(clause: str, allowed: set[str]) -> str:
    for name, pattern in ACTIVITIES:
        if name in allowed and re.search(pattern, clause, re.I):
            return name
    return "present"


def _vehicle(clause: str):
    tokens = [t.lower() for t in _VEHICLE_TOKEN.findall(clause)]
    color = next((t for t in tokens if t in COLORS), None)
    make = next((t for t in tokens if t in MAKES), None)
    model = next((t for t in tokens if t in MODELS), None)
    vtype = next((t for t in tokens if t in TYPES), None)
    if not (model or vtype):
        return None
    category = MODELS[model][1] if model else TYPES[vtype]
    parts, key_parts = [], []
    if color:
        parts.append(color.capitalize()); key_parts.append(color)
    if make:
        parts.append(MAKES[make]); key_parts.append(make)
    if model:
        parts.append(MODELS[model][0]); key_parts.append(MODELS[model][0].lower())
    elif vtype:
        shown = vtype.upper() if vtype == "suv" else vtype
        parts.append(shown); key_parts.append(vtype)
    return " ".join(parts), " ".join(key_parts), category


def _person(clause: str):
    tokens = [t.lower() for t in re.findall(r"[a-z]+", clause, re.I)]
    for i, tok in enumerate(tokens):
        if tok in PERSON_WORDS:
            label = PERSON_WORDS[tok]
            # "delivery person" is a more useful label than "Person"
            if tok == "person" and i > 0 and tokens[i - 1] == "delivery":
                label = "Delivery person"
            if re.search(r"\b(hooded|masked)\b", clause, re.I):
                label = "Hooded person"
            count = 1
            if tok in {"people", "persons", "men", "women"}:
                count = 2
            if i > 0 and tokens[i - 1] in NUMBER_WORDS and tokens[i - 1] not in {"a", "an"}:
                count = NUMBER_WORDS[tokens[i - 1]]
            return label, count
    return None


def extract(frame: Frame) -> list[Detection]:
    """Return every vehicle, person and hazard described in the frame."""
    out: list[Detection] = []
    if frame.description.startswith("[unanalysed]"):
        return out                      # error text must never be mistaken for a scene
    fallback_zone = frame.telemetry.location
    for clause in _CLAUSE_SPLIT.split(frame.description):
        clause = clause.strip()
        if not clause or _NEGATION.search(clause):
            continue
        zone = _zone_in(clause, fallback_zone)

        veh = _vehicle(clause)
        if veh:
            label, key, category = veh
            out.append(Detection("vehicle", category, label, zone, _activity(clause, VEHICLE_ACTIVITIES), 1, key))

        per = _person(clause)
        if per:
            label, count = per
            out.append(Detection("person", "person", label, zone, _activity(clause, PERSON_ACTIVITIES), count, f"person@{zone}"))

        item = re.search(SUSPICIOUS_ITEMS, clause, re.I)
        if item:
            word = item.group(1).lower()
            out.append(Detection("hazard", "suspicious_item", word.capitalize(), zone, "present", 1, f"item:{word}@{zone}"))

        for category, label, pattern in HAZARDS:
            if re.search(pattern, clause, re.I):
                out.append(Detection("hazard", category, label, zone, "present", 1, f"{category}@{zone}"))
    return out
