"""Desenarea hărții, a explorării și a soluției."""
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

GREEN = "#00c853"


def binary(grid):
    return Image.fromarray((1-grid)*255).convert("RGB")


def explore(image, cells):
    """Actualizăm doar pixelii vizitați în cadrul curent."""
    ImageDraw.Draw(image).point([(j, i) for i, j in cells], fill="#77dafa")


def overlay(maze, gates, path=(), color=GREEN, frame=None):
    """Proiectează coordonatele (linie, coloană) în imaginea afișată."""
    original = frame is None
    image = (maze.original if original else frame).copy()
    factor = max(1, min(32, 650//max(image.size)))
    if factor > 1:
        image = image.resize(tuple(v*factor for v in image.size), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)

    def project(cells):
        xy = np.float32([(j, i) for i, j in cells]).reshape(-1, 1, 2)
        if original:
            xy = cv.perspectiveTransform(xy, maze.to_original)
        return [tuple(p) for p in ((xy[:, 0]+.5)*factor).astype(int).tolist()]

    width = max(1, factor//3, min(image.size)//125)
    if path:
        # Limităm grosimea liniei la suprafața liberă a coridorului.
        stroke = Image.new("L", image.size)
        ImageDraw.Draw(stroke).line(project(path), fill=255, width=width)
        if original and factor == 1:
            free = cv.warpPerspective(1-maze.grid, maze.to_original, image.size,
                                      flags=cv.INTER_NEAREST)
            stroke = Image.fromarray(np.asarray(stroke)*free)
        image.paste(color, (0, 0, *image.size), stroke)
    for point, fill in zip(gates, ("#2165ff", "#ef3232")):
        if point is not None:
            (x, y), = project([point])
            r = max(1, width, min(image.size)//120)
            draw.ellipse((x-r, y-r, x+r, y+r), fill=fill)
    return image
