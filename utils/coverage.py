import numpy as np

CLASS_NAMES = [
    "vegetation",
    "water",
    "roads",
    "buildings",
    "bare_soil"
]


def calculate_coverage(mask):

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D class-ID array")

    if not np.isin(mask, [0, 1, 2, 3, 4, 255]).all():
        raise ValueError("Invalid class ID in mask")

    valid_pixels = mask[mask != 255]
    total = valid_pixels.size

    if total == 0:
        raise ValueError("No valid pixels found")

    percentages = {}

    for class_id, name in enumerate(CLASS_NAMES):
        count = np.count_nonzero(valid_pixels == class_id)
        percentages[name] = count / total * 100

    return {
        "class_percentages": percentages,
        "green_space_percentage": percentages["vegetation"],
        "impervious_surface_percentage": (
            percentages["roads"] + percentages["buildings"]
        ),
        "total_valid_pixels": total
    }