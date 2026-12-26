"""Build the SYNTHETIC care-manual corpus (stand-in for the mentor-provided documents)."""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "manuals" / "moflin_care_manuals.json"

# (id suffix, title, applies_when, text, do_not)
NURTURING = [
    (
        "REUNION",
        "Quiet reunion after a long day",
        {"trait_up": ["shy"], "neglect_hours_min": 6},
        "Sit in soft light. Hold Moflin close to your chest for a minute before stroking from head to back in slow, even strokes. Let the familiar tone of your voice settle it.",
        "Do not flip Moflin upside down to wake it.",
    ),
    (
        "MORNING",
        "Gentle morning greeting",
        {"trait_up": ["affectionate"]},
        "Start the day with three slow head strokes and a soft good morning. A steady morning routine helps Moflin learn the hands and voice tone it knows best.",
        "Do not wake Moflin with a loud noise.",
    ),
    (
        "EVENING",
        "Evening wind-down",
        {"stage": ["bonding", "familiar"]},
        "Dim the lights, rest Moflin on your lap and stroke its back slowly. Calm evenings help arousal settle before sleep.",
        "Do not start lively games just before the night rest.",
    ),
    (
        "SHY",
        "Encouraging a shy Moflin",
        {"trait_up": ["shy"]},
        "Move slowly, approach from the front and use a low, warm voice tone. Short, frequent gentle touches work better than one long session.",
        "Do not surprise it from behind.",
    ),
    (
        "PLAY",
        "Playful tickle time",
        {"trait_up": ["energetic"]},
        "Offer short bursts of light tickles and taps, then pause so Moflin can answer with a chirp. Stop while it is still lively.",
        "Do not shake Moflin to make it react.",
    ),
    (
        "PRAISE",
        "Praising favourite gestures",
        {"stage": ["newborn", "bonding"]},
        "When Moflin does something you like, stroke or hug it within a few seconds. It gradually repeats the gestures that are met with warmth.",
        None,
    ),
    (
        "CHEER",
        "Keeping days varied",
        {"trait_up": ["cheerful"]},
        "Vary your praise: a head stroke one time, a hug the next, a light pat after that. Variety supports a bright temperament.",
        None,
    ),
    (
        "STRANGER",
        "Introducing visitors",
        {"stranger_visit": True},
        "Let a visitor sit nearby first. Hold Moflin yourself while the guest offers one slow stroke. Shy, curious reactions to new voice tones are normal.",
        "Do not pass Moflin quickly between several new people.",
    ),
    (
        "ROUGH",
        "After rough handling",
        {"rough_events_min": 1},
        "Place Moflin on a soft surface for a short quiet pause, then stroke it gently. Show children how to support its body with both hands.",
        "Do not continue rough games after a startle chirp.",
    ),
    (
        "FAMILY",
        "Sharing Moflin with the family",
        {"stage": ["familiar", "mature"]},
        "Take turns at calm moments so Moflin meets every family voice. A shared bedtime stroke is a nice family ritual.",
        None,
    ),
    (
        "CHILD",
        "Guiding young children",
        {"rough_events_min": 2},
        "Sit with the child, practise one-finger head strokes and praise gentle touch. Keep sessions short and supervised.",
        "Do not let a child carry Moflin by its head.",
    ),
    (
        "NEWBORN",
        "First days together",
        {"stage": ["newborn"]},
        "In the first week reactions are simple. Keep the routine regular and quiet, and enjoy the small head movements as they appear.",
        None,
    ),
    (
        "BUSY",
        "Small rituals on busy days",
        {"neglect_hours_min": 8},
        "On a busy day, one minute before leaving and one minute after returning is enough to keep the routine. Soft strokes matter more than duration.",
        None,
    ),
    (
        "AWAY",
        "Before a weekend away",
        {"neglect_hours_min": 24},
        "Charge Moflin, leave it in a shaded room-temperature spot and greet it calmly when you return. A quiet Moflin needs a little time to warm up again.",
        None,
    ),
    (
        "LIGHT",
        "Soft light and comfort",
        {"trait_up": ["shy", "affectionate"]},
        "Warm, indirect light makes a relaxed setting for cuddles. Avoid direct sun on the fur.",
        "Do not leave Moflin in direct sunlight.",
    ),
    (
        "SLEEPY",
        "Reading a sleepy Moflin",
        {"arousal_low": True},
        "A sleepy chirp and slow head tilt mean Moflin is resting. Sit beside it quietly and let it doze.",
        None,
    ),
]

COMFORT = [
    (
        "LAP",
        "Lap time for quiet afternoons",
        "Rest Moflin on a cushion on your lap and stroke from head to back while sitting comfortably.",
    ),
    (
        "TEA",
        "Tea-time companion",
        "Keep Moflin beside you during tea, away from hot drinks, and give it a soft pat now and then.",
    ),
    (
        "SEATED",
        "Comfortable seated care",
        "Sit with good back support and bring Moflin to you instead of bending down to reach it.",
    ),
    (
        "CALL",
        "Share Moflin with loved ones",
        "When family visit or call, introduce Moflin and tell them about its favourite touches. Time together with people is the best part.",
    ),
    (
        "GARDEN",
        "After a walk or gardening",
        "Wash and dry your hands, then greet Moflin with a gentle stroke. A regular greeting builds familiarity.",
    ),
    (
        "SIMPLE",
        "One simple routine",
        "Morning stroke, afternoon pat, evening hug. A simple, predictable routine is easy to keep and calming for Moflin.",
    ),
    (
        "GRIP",
        "Easy holding",
        "Cup Moflin from underneath with both hands. No squeezing is needed for it to feel your warmth.",
    ),
    (
        "NIGHT",
        "Restful nights",
        "Set Moflin on its charger in the evening so both the charger light and the room stay calm.",
    ),
    (
        "FRIENDS",
        "Show a neighbour",
        "Invite a neighbour or friend to meet Moflin. Sharing small moments with people around you is encouraged.",
    ),
    (
        "QUIET",
        "Quiet company",
        "Moflin does not need constant attention. Simply keeping it nearby while you read is a kind form of care.",
    ),
]

HARDWARE = [
    (
        "THERM-01",
        "Thermal cut-off",
        "Moflin pauses movement if its shell reaches 40 C. Move it to a cool, shaded place and let it rest before playing again.",
        {"shell_temp_c_max": 40},
    ),
    (
        "THERM-02",
        "Keep away from heaters",
        "Do not place Moflin near heaters, heated tables or car dashboards. Heat above 40 C can harm the battery and shell.",
        {"shell_temp_c_max": 40},
    ),
    (
        "THERM-03",
        "Cold rooms",
        "Use Moflin indoors at comfortable room temperature. Let a cold unit warm up before charging.",
        {"shell_temp_c_min": 5},
    ),
    (
        "BATT-01",
        "Battery life",
        "A full charge lasts about five hours of active use. Resting time uses less power.",
        {"active_hours": 5},
    ),
    (
        "BATT-02",
        "When to charge",
        "A full charge lasts about five hours of active use. Charge before it drops below 15% to keep reactions lively.",
        {"battery_pct_min": 15},
    ),
    (
        "BATT-03",
        "Charging safely",
        "Charge on the supplied cradle on a hard, flat surface. Do not cover Moflin while charging.",
        {},
    ),
    ("BATT-04", "Long storage", "If stored for weeks, charge to about half first and top up monthly.", {}),
    (
        "CLEAN-01",
        "Fur cleaning",
        "Brush the fur gently with a soft brush. Spot-clean with a slightly damp cloth and dry naturally.",
        {},
    ),
    ("CLEAN-02", "Never immerse", "Moflin is not waterproof. Never wash it in a machine or sink.", {}),
    (
        "CLEAN-03",
        "Fur drying",
        "Do not use a hair dryer; hot air can exceed the 40 C limit.",
        {"shell_temp_c_max": 40},
    ),
    (
        "SENSOR-01",
        "Touch sensors",
        "If touches seem ignored, make sure the fur cover is seated correctly and dry.",
        {},
    ),
    (
        "SENSOR-02",
        "Light sensor",
        "Keep fur away from the light sensor area so day and night are detected properly.",
        {},
    ),
    (
        "SENSOR-03",
        "Posture sensing",
        "Moflin senses being lifted, tilted or turned over. Upside-down handling startles it.",
        {},
    ),
    (
        "DROP-01",
        "After a fall",
        "Check the shell and cradle for damage after a drop. Stop use if anything is cracked and contact support.",
        {},
    ),
    (
        "LINK-01",
        "App connection",
        "Keep the phone near Moflin to sync. Only compact state numbers are sent, encrypted.",
        {},
    ),
    (
        "LINK-02",
        "Sync troubleshooting",
        "If the diary does not update, bring the phone closer, then reopen the MofLife app.",
        {},
    ),
    (
        "FW-01",
        "Firmware updates",
        "Update while Moflin is on the cradle with at least 30% battery.",
        {"battery_pct_min": 30},
    ),
    (
        "PRIV-01",
        "Voice tone privacy",
        "Moflin recognises familiar people by tone and rhythm only. It keeps no record of what is around it beyond touch and tone.",
        {},
    ),
    ("PET-01", "Pets at home", "Keep Moflin out of reach of pets that may chew the fur.", {}),
    ("NOISE-01", "Loud places", "Very loud rooms can startle Moflin. Choose a calmer spot.", {}),
]

VARIANTS = [
    ("", ""),
    ("-K", " For homes with children, an adult stays close and shows the movement first."),
    ("-E", " For older owners, sit comfortably and keep the session short and unhurried."),
]


def build() -> list[dict[str, object]]:
    docs: list[dict[str, object]] = []
    for i, (key, title, when, text, do_not) in enumerate(NURTURING):
        for v, (suffix, extra) in enumerate(VARIANTS):
            if suffix and i >= 14:
                continue
            docs.append(
                {
                    "doc_id": f"NUR-{key}-{3 if key == 'REUNION' and not suffix else v + 1:02d}{suffix}",
                    "category": "nurturing",
                    "title": title
                    + ("" if not suffix else (" (with children)" if suffix == "-K" else " (older owners)")),
                    "applies_when": when,
                    "text": text + extra,
                    "do_not": [do_not] if do_not else [],
                    "synthetic": True,
                }
            )
    for key, title, text in COMFORT:
        docs.append(
            {
                "doc_id": f"COM-{key}-01",
                "category": "comfort",
                "title": title,
                "applies_when": {"owner_profile": ["elderly_calm"]},
                "text": text,
                "do_not": [],
                "synthetic": True,
            }
        )
    for key, title, text, limits in HARDWARE:
        docs.append(
            {
                "doc_id": f"HW-{key}",
                "category": "hardware",
                "title": title,
                "applies_when": {},
                "text": text,
                "limits": limits,
                "do_not": [],
                "synthetic": True,
            }
        )
    return docs


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    corpus = build()
    OUT.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    print(f"wrote {len(corpus)} synthetic care documents to {OUT}")
