"""Single source of truth for the 25 project classes and COCO 2017 mapping."""

from typing import Dict, List, Tuple

# Ordered list matching configs/data.yaml (IDs 0 through 24)
CLASS_NAMES: List[str] = [
    "Person",
    "Bicycle",
    "Car",
    "Motorcycle",
    "Airplane",
    "Bus",
    "Train",
    "Truck",
    "Boat",
    "Traffic Light",
    "Stop Sign",
    "Bird",
    "Cat",
    "Dog",
    "Horse",
    "Sheep",
    "Cow",
    "Bottle",
    "Chair",
    "Couch",
    "Laptop",
    "Cell Phone",
    "Book",
    "Umbrella",
    "Backpack",
]

# Official Microsoft COCO 2017 category `name` (lowercase) -> project class ID (0-24)
COCO_NAME_TO_CLASS_ID: Dict[str, int] = {
    name.lower(): idx for idx, name in enumerate(CLASS_NAMES)
}

# Reverse mapping: COCO 2017 lowercase name -> Display name
COCO_NAME_TO_DISPLAY: Dict[str, str] = {
    name.lower(): name for name in CLASS_NAMES
}

# Official COCO 2017 JSON category IDs (reference metadata; scripts also match by name)
PROJECT_ID_TO_COCO_ID: Dict[int, int] = {
    0: 1,    # person
    1: 2,    # bicycle
    2: 3,    # car
    3: 4,    # motorcycle
    4: 5,    # airplane
    5: 6,    # bus
    6: 7,    # train
    7: 8,    # truck
    8: 9,    # boat
    9: 10,   # traffic light
    10: 13,  # stop sign
    11: 16,  # bird
    12: 17,  # cat
    13: 18,  # dog
    14: 19,  # horse
    15: 20,  # sheep
    16: 21,  # cow
    17: 44,  # bottle
    18: 62,  # chair
    19: 63,  # couch
    20: 73,  # laptop
    21: 77,  # cell phone
    22: 84,  # book
    23: 28,  # umbrella
    24: 27,  # backpack
}

CLASS_CATEGORIES: Dict[str, List[str]] = {
    "People & Accessories": ["Person", "Umbrella", "Backpack"],
    "Vehicles & Traffic": [
        "Bicycle", "Car", "Motorcycle", "Airplane", "Bus",
        "Train", "Truck", "Boat", "Traffic Light", "Stop Sign",
    ],
    "Animals": ["Bird", "Cat", "Dog", "Horse", "Sheep", "Cow"],
    "Indoor & Everyday": ["Bottle", "Chair", "Couch", "Laptop", "Cell Phone", "Book"],
}

# Distinct color palette for bounding boxes & UI badges (HEX)
CLASS_COLORS_HEX: List[str] = [
    "#2563EB", "#0D9488", "#DC2626", "#D97706", "#7C3AED",
    "#0284C7", "#059669", "#EA580C", "#4F46E5", "#CA8A04",
    "#BE123C", "#16A34A", "#9333EA", "#0891B2", "#B45309",
    "#65A30D", "#C026D3", "#0E7490", "#B91C1C", "#6D28D9",
    "#1D4ED8", "#047857", "#A16207", "#4338CA", "#0F766E",
]


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Convert #RRGGBB hex string to OpenCV BGR tuple."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


CLASS_COLORS_BGR: List[Tuple[int, int, int]] = [hex_to_bgr(c) for c in CLASS_COLORS_HEX]

DIFFICULT_CONDITIONS: List[Dict[str, str]] = [
    {
        "key": "daytime",
        "label": "Daytime",
        "description": "Well-lit outdoor or indoor scenes captured during daylight.",
    },
    {
        "key": "nighttime",
        "label": "Nighttime",
        "description": "Low-light, dusk, artificial lighting, or nighttime scenes.",
    },
    {
        "key": "blurry",
        "label": "Blurry",
        "description": "Motion blur, out-of-focus, or degraded clarity images.",
    },
    {
        "key": "different_angles",
        "label": "Different Angles & Backgrounds",
        "description": "Elevated, low-angle, occluded, or varied background scenes.",
    },
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv"}
