import numpy as np

CLASS_COLORS = {
    0: (50, 147, 77),    # Vegetation
    1: (54, 139, 214),   # Water
    2: (136, 136, 136),  # Roads
    3: (217, 91, 80),    # Buildings
    4: (182, 139, 85),   # Bare soil
    255: (0, 0, 0)      # Ignored pixels
}


def colorize_mask(mask):

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D array")

    if not np.isin(mask, list(CLASS_COLORS)).all():
        raise ValueError("Invalid class ID")

    height, width = mask.shape

    colored_mask = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    for class_id, color in CLASS_COLORS.items():
        colored_mask[mask == class_id] = color

    return colored_mask