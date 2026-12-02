"""Mask cleanup and coarse polygon conversion, independent of model inference."""

import cv2
import numpy as np


EPSILON = {"coarse": 0.018, "medium": 0.012, "fine": 0.007}


def clean_mask(mask, seed=None):
    mask = np.asarray(mask, dtype=np.uint8)
    size = max(3, int(round(max(mask.shape) * 0.006)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    index = 0
    if seed is not None:
        x, y = seed
        index = int(labels[min(mask.shape[0] - 1, max(0, int(y))),
                           min(mask.shape[1] - 1, max(0, int(x)))])
    if index == 0:
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cleaned = (labels == index).astype(np.uint8)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cleaned.fill(0)
    cv2.drawContours(cleaned, contours, -1, 1, cv2.FILLED)
    return cleaned


def polygon(mask, coarseness):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    # Bounding size, unlike noisy perimeter length, makes the coarseness predictable.
    _, _, w, h = cv2.boundingRect(contour)
    epsilon = np.hypot(w, h) * EPSILON[coarseness]
    points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    while len(points) > 12:
        epsilon *= 1.15
        points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(points) < 3 or cv2.contourArea(points) < 1:
        return None
    height, width = mask.shape
    return [[round(float(x) * 1000 / width, 2), round(float(y) * 1000 / height, 2)] for x, y in points]
