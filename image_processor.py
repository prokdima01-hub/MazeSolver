"""Transformarea fotografiei într-o matrice de pereți."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


@dataclass
class Maze:
    grid: np.ndarray
    gates: list
    original: Image.Image
    to_original: np.ndarray


def read_image(filename):
    """Aplică orientarea camerei și tratează transparența ca hârtie albă."""
    with Image.open(filename, formats=["PNG", "JPEG", "BMP"]) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
        paper = Image.new("RGB", im.size, "white")
        paper.paste(im, mask=im.getchannel("A"))
        return paper


def openings(grid):
    """Alege centrul fiecărui interval liber de pe contur."""
    n, m = grid.shape
    border = ([(0, j) for j in range(m)] + [(i, m-1) for i in range(1, n)]
              + [(n-1, j) for j in reversed(range(m-1))]
              + [(i, 0) for i in reversed(range(1, n-1))])
    pivot = next((i for i, p in enumerate(border) if grid[p]), None)
    if pivot is None:
        return []
    gates, run = [], []
    for p in border[pivot+1:] + border[:pivot+1]:
        if not grid[p]:
            run.append(p)
        elif run:
            if len(run) >= max(1, min(n, m)//150):
                gates.append(run[len(run)//2])
            run = []
    return gates if len(gates) == 2 else []


def process(original, threshold=0, invert=False, rectify=True):
    """Limitează rezoluția de lucru și păstrează transformarea inversă."""
    im = original.copy()
    im.thumbnail((900, 900))
    w, h = im.size
    if min(w, h) < 5:
        raise ValueError("Image too small.")
    gray = cv.cvtColor(np.asarray(im), cv.COLOR_RGB2GRAY)
    if invert:
        gray = 255-gray
    gray = cv.medianBlur(gray, 3)
    if not threshold:
        # Estimăm iluminarea locală pentru a reduce umbrele.
        size = max(9, min(w, h)//2 | 1)
        bg = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((size, size), np.uint8))
        gray = cv.divide(gray, np.maximum(bg, 1), scale=255)
    mode = cv.THRESH_BINARY_INV | (0 if threshold else cv.THRESH_OTSU)
    _, mask = cv.threshold(gray, threshold, 1, mode)
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = stats[:, cv.CC_STAT_AREA] >= max(4, w*h//20000)
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    points = cv.findNonZero(mask)
    if points is None or mask.all():
        raise ValueError("No maze detected. Adjust threshold or invert.")
    x, y, a, b = cv.boundingRect(points)
    if min(a, b) < 4:
        raise ValueError("Maze area too small.")
    transform = np.array([[1., 0, -x], [0, 1., -y], [0, 0, 1.]])
    if rectify:
        hull = cv.convexHull(points)
        poly = cv.approxPolyDP(hull, .02*cv.arcLength(hull, True), True)
        if len(poly) == 4 and cv.contourArea(poly) > .45*a*b:
            corners = poly.reshape(4, 2).astype(np.float32)
            corners = np.roll(corners, -corners.sum(axis=1).argmin(), axis=0)
            if cv.contourArea(corners, oriented=True) < 0:
                corners = corners[[0, 3, 2, 1]]
            dest = np.float32([[0, 0], [a-1, 0], [a-1, b-1], [0, b-1]])
            transform = cv.getPerspectiveTransform(corners, dest)
    grid = cv.warpPerspective(mask, transform, (a, b), flags=cv.INTER_NEAREST)
    scale = np.diag([original.width/w, original.height/h, 1.])
    return Maze(grid, openings(grid), original, scale @ np.linalg.inv(transform))
