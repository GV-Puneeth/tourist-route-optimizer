"""Tourist attractions dataset for Mysuru (Mysore), Karnataka, India."""

DEFAULT_CITY = {
    "name": "Mysuru",
    "state": "Karnataka, India",
    "center": [12.3150, 76.6550],
    "zoom": 12,
}

LOCATIONS = [
    {
        "id": "mysore_palace",
        "name": "Mysore Palace",
        "lat": 12.3052,
        "lng": 76.6552,
        "description": "Historic royal residence and seat of the Kingdom of Mysore.",
    },
    {
        "id": "chamundi_hills",
        "name": "Chamundi Hills",
        "lat": 12.2725,
        "lng": 76.6707,
        "description": "Scenic hilltop temple offering panoramic views of Mysuru.",
    },
    {
        "id": "mysuru_zoo",
        "name": "Mysuru Zoo",
        "lat": 12.3008,
        "lng": 76.6677,
        "description": "Sri Chamarajendra Zoological Gardens, established in 1892.",
    },
    {
        "id": "brindavan_gardens",
        "name": "Brindavan Gardens",
        "lat": 12.4261,
        "lng": 76.5761,
        "description": "Symmetric terrace gardens adjoining the Krishnarajasagara Dam.",
    },
    {
        "id": "st_philomenas_church",
        "name": "St. Philomena’s Church",
        "lat": 12.3210,
        "lng": 76.6583,
        "description": "Neo-Gothic cathedral built in 1936, among the tallest in Asia.",
    },
    {
        "id": "karanji_lake",
        "name": "Karanji Lake",
        "lat": 12.3028,
        "lng": 76.6736,
        "description": "Tranquil nature park featuring a walk-through aviary and butterfly park.",
    },
    {
        "id": "jaganmohan_palace",
        "name": "Jaganmohan Palace",
        "lat": 12.3068,
        "lng": 76.6500,
        "description": "1861 royal palace housing a renowned fine arts gallery.",
    },
    {
        "id": "lalitha_mahal_palace",
        "name": "Lalitha Mahal Palace",
        "lat": 12.2983,
        "lng": 76.6923,
        "description": "Grand heritage white palace built in 1921 at the foot of Chamundi Hills.",
    },
]

LOCATIONS_BY_ID = {loc["id"]: loc for loc in LOCATIONS}


def get_all_locations():
    """Return the full list of Mysuru tourist locations."""
    return list(LOCATIONS)


def get_ordered_locations(start_id: str, selected_ids: list[str]) -> list[dict]:
    """Return selected location objects with the starting location placed at index 0.

    Preserves deterministic ordering based on the canonical LOCATIONS list so that
    all algorithms always receive an identical ordered list and distance matrix.
    """
    if start_id not in LOCATIONS_BY_ID:
        raise ValueError(f"Unknown starting location ID: {start_id}")

    selected_set = set(selected_ids)
    for loc_id in selected_set:
        if loc_id not in LOCATIONS_BY_ID:
            raise ValueError(f"Unknown attraction location ID: {loc_id}")

    selected_set.add(start_id)

    ordered = [LOCATIONS_BY_ID[start_id]]
    for loc in LOCATIONS:
        if loc["id"] in selected_set and loc["id"] != start_id:
            ordered.append(loc)

    return ordered
