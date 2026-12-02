"""Pure helpers for the AnimeSegParts node: turn the colour-coded part map
returned by anime_seg (Mask2Former variant) into per-class masks.
No torch / anime_seg imports here, so this file is unit-testable anywhere.
"""
import numpy as np

# class id -> (name, (R, G, B)) as documented for suzukimain/AnimeSeg Mask2Former
PALETTE = {
    0: ("background", (0, 0, 0)),
    1: ("skin", (255, 220, 180)),
    2: ("face", (100, 150, 255)),
    3: ("hair_main", (255, 0, 0)),
    4: ("left_eye", (0, 255, 255)),
    5: ("right_eye", (255, 255, 0)),
    6: ("left_eyebrow", (150, 255, 0)),
    7: ("right_eyebrow", (0, 255, 100)),
    8: ("nose", (255, 140, 0)),
    9: ("mouth", (255, 0, 150)),
    10: ("clothes", (180, 0, 255)),
    11: ("accessory", (128, 128, 0)),
}

# output name -> class ids combined into that mask
MASK_GROUPS = {
    "hair": (3,),
    "skin_all": (1, 2),
    "face": (2,),
    "skin": (1,),
    "eyes": (4, 5),
    "clothes": (10,),
    "accessory": (11,),
}


def labels_from_output(arr):
    """arr: HxW (label ids) or HxWx3/HxWx4 uint8 colour map -> HxW label ids.
    Colour maps are matched to the nearest palette colour per pixel."""
    a = np.asarray(arr)
    if a.ndim == 2:
        return a.astype(np.int32)
    rgb = a[:, :, :3].astype(np.int32)
    ids = sorted(PALETTE.keys())
    pal = np.array([PALETTE[i][1] for i in ids], dtype=np.int32)  # Kx3
    flat = rgb.reshape(-1, 3)
    # squared distance to every palette colour, argmin
    d = ((flat[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
    lab = np.array(ids, dtype=np.int32)[d.argmin(axis=1)]
    return lab.reshape(rgb.shape[:2])


def masks_from_labels(labels):
    """labels: HxW int array -> {output name: HxW float32 mask in 0..1}"""
    out = {}
    for name, ids in MASK_GROUPS.items():
        m = np.isin(labels, np.array(ids))
        out[name] = m.astype(np.float32)
    return out
