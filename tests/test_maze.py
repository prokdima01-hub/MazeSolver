"""Teste reproductibile pentru căutare și imagini sintetice."""
import unittest
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, UnidentifiedImageError
from image_processor import process, read_image
from maze_solver import ALGORITHMS, solve
from utils import parse
from visualizer import overlay

EX = Path(__file__).resolve().parents[1] / "examples"


class Search(unittest.TestCase):
    def test_simple(self):
        grid, gates = parse("# . #\n#.#\n# . #")
        for name in ALGORITHMS:
            self.assertEqual(len(solve(grid, *gates, name).path), 3)

    def test_empty(self):
        self.assertRaises(ValueError, parse, " \n ")

    def test_symbols(self):
        self.assertRaises(ValueError, parse, "#.#\n#X#\n#.#")

    def test_lengths(self):
        self.assertRaises(ValueError, parse, "#.#\n##\n#.#")

    def test_gates(self):
        self.assertRaises(ValueError, parse, "...")

    def test_blocked(self):
        grid, gates = parse((EX/"blocked.txt").read_text())
        for name in ALGORITHMS:
            self.assertFalse(solve(grid, *gates, name).path)

    def test_multiple(self):
        grid, gates = parse("#.###\n#...#\n#.#.#\n#...#\n###.#")
        for name in ALGORITHMS:
            path = solve(grid, *gates, name).path
            self.assertEqual([path[0], path[-1]], gates)
            if name != "DFS":
                self.assertEqual(len(path)-1, 6)

    def test_large(self):
        grid = np.zeros((301, 401), np.uint8)
        grid[1::2] = 1
        grid[1::4, -1] = 0
        grid[3::4, 0] = 0
        for name in ALGORITHMS:
            self.assertEqual(len(solve(grid, (0, 0), (300, 400), name).path), 60701)

    def test_stop(self):
        self.assertRaises(InterruptedError, solve, np.zeros((5, 5), np.uint8),
                          (0, 0), (3, 3), cancelled=lambda: True)


class Photos(unittest.TestCase):
    def setUp(self):
        self.im = read_image(EX/"maze.png")
        self.rgb = np.array(self.im)

    def check_route(self, im, **kwargs):
        maze = process(im, **kwargs)
        self.assertEqual(len(maze.gates), 2)
        route = solve(maze.grid, *maze.gates).path
        self.assertTrue(route)
        self.assertTrue(all(not maze.grid[p] for p in route))
        result = overlay(maze, maze.gates, route)
        self.assertEqual(im.size, result.size)
        changed = np.any(np.asarray(result) != np.asarray(im), axis=2)
        self.assertGreater(changed.sum(), 100)
        self.assertGreater((np.asarray(im)[changed].mean(axis=1)>50).mean(), .92)

    def test_invalid(self):
        self.assertRaises(UnidentifiedImageError, read_image, EX/"simple.txt")
        self.assertRaises(ValueError, process, Image.new("RGB", (200, 200), "white"))

    def test_shadow(self):
        light = np.linspace(.25, .92, 520)[None, :, None]
        self.check_route(Image.fromarray((light*self.rgb).astype("uint8")))

    def test_angle(self):
        matrix = cv.getPerspectiveTransform(np.float32([[0,0],[519,0],[519,279],[0,279]]),
                                             np.float32([[85,20],[510,65],[560,350],[15,300]]))
        img = cv.warpPerspective(self.rgb, matrix, (600, 400), borderValue=(255,)*3)
        self.check_route(Image.fromarray(img))

    def test_irregular(self):
        y, x = np.indices((280, 520), dtype=np.float32)
        img = cv.remap(self.rgb, x+3*np.sin(y/12), y+3*np.sin(x/16),
                       cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        img[img[:,:,0] < 128] = (32, 50, 160)
        self.check_route(Image.fromarray(img))

    def test_invert(self):
        maze = process(Image.fromarray(255-self.rgb), 128, True)
        self.assertTrue(solve(maze.grid, *maze.gates).path)
