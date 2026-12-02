import numpy as np
from seg_core import PALETTE, labels_from_output, masks_from_labels

# synthetic colour map: left half hair (class 3), right half face (class 2),
# one eye pixel (class 4), background elsewhere
img = np.zeros((4, 6, 3), dtype=np.uint8)
img[:, :] = PALETTE[0][1]
img[:, :3] = PALETTE[3][1]
img[:, 3:] = PALETTE[2][1]
img[0, 4] = PALETTE[4][1]
labels = labels_from_output(img)
assert labels[1, 1] == 3 and labels[1, 4] == 2 and labels[0, 4] == 4 and labels[3, 5] == 2
m = masks_from_labels(labels)
assert m["hair"].sum() == 12, m["hair"].sum()
assert m["face"].sum() == 11 and m["skin_all"].sum() == 11 and m["skin"].sum() == 0
assert m["eyes"].sum() == 1
# slight colour noise still classifies to the nearest palette colour
noisy = img.copy()
noisy[2, 1] = (250, 8, 6)
assert labels_from_output(noisy)[2, 1] == 3
# label-id input passes through
lab2 = labels_from_output(labels)
assert (lab2 == labels).all()
print("test_seg_core: OK")
