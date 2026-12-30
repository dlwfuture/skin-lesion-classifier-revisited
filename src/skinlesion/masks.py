"""Finds the lesion in a photo by its contrast with the surrounding skin."""
import cv2
import numpy as np

MIN_AREA, MAX_AREA = 0.003, 0.75
MAX_DISTANCE = 0.75


def grow(mask, margin):
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    return cv2.dilate(mask.astype(np.uint8), disc) > 0


def lesion_mask(image):
    """Returns the lesion area, and False when a central ellipse had to be used instead."""
    size = image.shape[0]
    y, x = np.mgrid[:size, :size] / (size - 1) * 2 - 1
    radius = np.sqrt(x**2 + y**2)
    smooth = cv2.medianBlur(cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), 7)
    lab = cv2.cvtColor(smooth.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    # black corners and frames belong to the device, not to the skin
    visible = lab[..., 0] > 20
    outer = visible & (np.maximum(abs(x), abs(y)) > 0.8) & (radius < 1.15)
    fallback = radius < 0.6
    if outer.sum() < 200:
        return fallback, False
    skin = np.median(lab[outer], 0)
    # a brighter spot is a reflection, so lightness only counts when the area is darker than the skin
    change = np.maximum(skin[0] - lab[..., 0], 0) + np.linalg.norm(lab[..., 1:] - skin[1:], axis=-1)
    change = change * np.exp(-1.2 * radius**2)
    change[radius > 1.2] = 0
    scaled = np.clip(change / max(change.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    level, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    found = cv2.morphologyEx((scaled > level).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, parts = cv2.connectedComponents(found)
    if count < 2:
        return fallback, False
    weights = [change[parts == n].sum() for n in range(1, count)]
    part = (parts == 1 + int(np.argmax(weights))).astype(np.uint8)
    contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros_like(part), contours, -1, 1, cv2.FILLED)
    inside = filled > 0
    far = np.hypot(x[inside].mean(), y[inside].mean()) > MAX_DISTANCE
    if far or not MIN_AREA < inside.mean() < MAX_AREA:
        return fallback, False
    return inside, True
