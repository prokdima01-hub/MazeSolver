"""Interfața Tk. Numai firul principal modifică widgeturile."""
import tkinter as tk
from tkinter import ttk, filedialog, colorchooser
from pathlib import Path
from queue import Queue, Empty
from threading import Thread, Event

import numpy as np
from PIL import Image, ImageTk
from image_processor import Maze, process, read_image
from maze_solver import ALGORITHMS, solve
from utils import parse
from visualizer import GREEN, binary, explore, overlay


class View(ttk.Frame):
    """Panou cu zoom, derulare și conversie din coordonate ecran."""
    def __init__(self, parent, title, click):
        super().__init__(parent)
        ttk.Label(self, text=title, style="Heading.TLabel").grid(sticky="w", pady=6)
        c = self.canvas = tk.Canvas(self, bg="#e3eaf1", highlightthickness=0,
                                    width=200, height=180)
        c.grid(row=1, column=0, sticky="nsew")
        for axis, row, col, orient in [("x", 2, 0, "horizontal"), ("y", 1, 1, "vertical")]:
            bar = ttk.Scrollbar(self, orient=orient, command=getattr(c, axis+"view"))
            bar.grid(row=row, column=col, sticky="nsew")
            c.configure(**{axis+"scrollcommand": bar.set})
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        self.image = None
        self.zoom = 1
        c.bind("<Configure>", lambda e: self.draw())
        c.bind("<Button-1>", lambda e: self.pick(e, click))

    def pick(self, e, click):
        if self.image:
            c = self.canvas
            x = (c.canvasx(e.x)-self.x)/self.photo.width()
            y = (c.canvasy(e.y)-self.y)/self.photo.height()
            if 0 <= x < 1 and 0 <= y < 1:
                click(x, y)

    def show(self, image):
        self.image = image
        self.draw()

    def draw(self):
        c = self.canvas
        c.delete("all")
        if not self.image:
            return
        w, h = c.winfo_width(), c.winfo_height()
        a, b = self.image.size
        s = min(w/a, h/b, 4096/max(a, b)/self.zoom)*self.zoom
        size = max(1, int(a*s)), max(1, int(b*s))
        self.photo = ImageTk.PhotoImage(self.image.resize(size, Image.Resampling.NEAREST))
        self.x, self.y = max(0, (w-size[0])//2), max(0, (h-size[1])//2)
        c.create_image(self.x, self.y, anchor="nw", image=self.photo)
        c.configure(scrollregion=(0, 0, max(w, size[0]), max(h, size[1])))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Maze Solver")
        self.geometry("1140x780")
        self.minsize(940, 670)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background="#f5f8fb", foreground="#172c43")
        style.configure("Heading.TLabel", font=("Arial", 12, "bold"))
        style.configure("Accent.TButton", background="#106858", foreground="white")
        style.map("Accent.TButton", background=[("active", "#144f46")])
        self.configure(bg="#f5f8fb")
        self.color = GREEN
        self.threshold = tk.IntVar()
        self.invert = tk.BooleanVar()
        self.rectify = tk.BooleanVar(value=True)
        self.animate = tk.BooleanVar(value=True)
        self.speed = tk.DoubleVar(value=2)
        self.algorithm = tk.StringVar(value="BFS")
        self.stop = Event()
        self.job = None
        self.source = self.maze = self.result = self.select = None

        def row(index):
            f = ttk.Frame(self)
            f.grid(row=index, sticky="nsew", padx=14, pady=4)
            return f

        def add(widget):
            widget.pack(side="left", padx=3)

        def button(label, action, accent=False):
            add(ttk.Button(bar, text=label, command=action,
                           style="Accent.TButton" if accent else "TButton"))

        bar = row(0)
        add(ttk.Label(bar, text="Maze Solver  ", font=("Arial", 20, "bold")))
        button("Import Image", self.load)
        add(ttk.Label(bar, text="Select Algorithm"))
        add(ttk.Combobox(bar, values=ALGORITHMS, textvariable=self.algorithm,
                         state="readonly", width=9))
        button("Solve Maze", self.run, True)
        button("Compare Algorithms", lambda: self.run(True))
        button("Save Result", self.save)
        bar = row(1)
        add(ttk.Label(bar, text="Threshold · 0 auto"))
        add(tk.Scale(bar, from_=0, to=255, variable=self.threshold,
                     orient="horizontal", length=145, highlightthickness=0))
        add(ttk.Checkbutton(bar, text="Invert", variable=self.invert))
        add(ttk.Checkbutton(bar, text="Perspective", variable=self.rectify))
        button("Apply Image", self.apply_image)
        button("Path Color", self.choose_color)
        button("Reset", self.reset)
        button("Clear", self.clear)
        panels = row(2)
        panels.rowconfigure(0, weight=1)
        self.left = View(panels, "01    Original", lambda x, y: self.pick(x, y, True))
        self.right = View(panels, "02    Map  /  Solution", self.pick)
        for col, view in enumerate((self.left, self.right)):
            panels.columnconfigure(col, weight=1, uniform="views")
            view.grid(row=0, column=col, sticky="nsew", padx=5)
        bar = row(3)
        button("Select Start", lambda: self.arm(0))
        button("Select Finish", lambda: self.arm(1))
        button("Zoom −", lambda: self.zoom(.67))
        button("Zoom +", lambda: self.zoom(1.5))
        add(ttk.Checkbutton(bar, text="Show Animation", variable=self.animate))
        add(ttk.Label(bar, text="Speed"))
        add(ttk.Scale(bar, variable=self.speed, from_=0, to=4, length=110))
        button("Stop", self.cancel)
        bar = row(4)
        self.editor = tk.Text(bar, width=29, height=8, font=("Courier", 12),
                              wrap="none", bg="white", fg="#172c43", insertbackground="black")
        add(self.editor)
        actions = ttk.Frame(bar)
        add(actions)
        ttk.Label(actions, text="# wall   . open\n2 border openings").pack(pady=5)
        ttk.Button(actions, text="Apply Text", command=self.apply_text).pack()
        columns = ("Algorithm", "Solved", "Steps", "Explored", "Time (ms)")
        self.table = ttk.Treeview(bar, columns=columns, show="headings", height=5)
        for name in columns:
            self.table.heading(name, text=name)
            self.table.column(name, width=91, anchor="center")
        self.table.pack(fill="both", expand=True, padx=10)
        self.status = ttk.Label(row(5), text="", foreground="#106858")
        self.status.pack(anchor="w")
        example = Path(__file__).parent / "examples/simple.txt"
        self.editor.insert("1.0", example.read_text())
        self.apply_text()

    def message(self, text):
        self.status.configure(text=str(text))

    def cancel(self):
        self.stop.set()
        if self.job is not None:
            self.after_cancel(self.job)
            self.job = None
        self.select = None
        self.message("Stopped.")

    def invalidate(self):
        self.cancel()
        self.result = None
        self.table.delete(*self.table.get_children())

    def clear(self):
        self.invalidate()
        self.source = self.maze = None
        self.editor.delete("1.0", "end")
        self.left.show(None)
        self.right.show(None)
        self.message("Import an image or enter a maze and click Apply Text.")

    def reset(self):
        self.threshold.set(0)
        self.rectify.set(True)
        self.invert.set(False)
        self.color = GREEN
        self.algorithm.set("BFS")
        self.animate.set(True)
        self.speed.set(2)
        if self.source:
            self.apply_image()
        elif self.maze:
            self.install(self.maze)
        else:
            self.cancel()

    def zoom(self, factor):
        for view in (self.left, self.right):
            view.zoom = min(8, max(1, view.zoom*factor))
            view.draw()

    def apply_text(self):
        try:
            grid, gates = parse(self.editor.get("1.0", "end-1c"))
        except ValueError as error:
            self.cancel()
            self.message(error)
            return
        self.source = None
        self.install(Maze(grid, gates, binary(grid), np.eye(3)))

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("Maze", "*.png *.jpg *.jpeg *.bmp")])
        if path:
            self.apply_image(path)

    def apply_image(self, path=None):
        source = self.source
        if not path and not source:
            self.message("Import an image first.")
            return
        options = self.threshold.get(), self.invert.get(), self.rectify.get()

        def recognize(send, stop):
            im = read_image(path) if path else source
            send(("maze", process(im, *options)))

        self.launch(recognize, "Recognizing image…")

    def install(self, maze):
        self.invalidate()
        self.maze = maze
        self.gates = list(maze.gates) or [None, None]
        self.left.zoom = self.right.zoom = 1
        self.left.show(maze.original)
        self.preview()
        self.message("Ready. DFS may return a longer path." if maze.gates else
                     "Choose Start and Finish manually on the white passages.")

    def preview(self):
        self.frame = binary(self.maze.grid)
        self.right.show(overlay(self.maze, self.gates, frame=self.frame))

    def arm(self, index):
        if self.maze:
            self.invalidate()
            self.select = index
            self.preview()
            self.message("Click a passage on either panel.")

    def pick(self, x, y, original=False):
        if self.select is None:
            return
        n, m = self.maze.grid.shape
        if original:
            w, h = self.maze.original.size
            u, v, t = np.linalg.solve(self.maze.to_original, [x*w, y*h, 1])
            if abs(t) < 1e-9:
                return
            x, y = u/t/m, v/t/n
        i, j = int(y*n), int(x*m)
        if not (0 <= x < 1 and 0 <= y < 1) or self.maze.grid[i, j]:
            self.message("Wall or outside the maze. Click a white passage.")
            return
        self.gates[self.select] = (i, j)
        self.select = None
        self.preview()
        self.message("Point set.")

    def choose_color(self):
        color = colorchooser.askcolor(self.color)[1]
        if color:
            self.color = color
            if self.result:
                self.render()

    def render(self):
        self.right.show(overlay(self.maze, self.gates, self.result.path, self.color))

    def save(self):
        if not self.result:
            self.message("Solve a maze before saving.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            try:
                self.right.image.save(path)
                self.message("Saved " + path)
            except (OSError, ValueError) as error:
                self.message(error)

    def run(self, compare=False):
        if not self.maze or None in self.gates:
            self.message("Apply a maze and choose both points.")
            return
        grid, gates = self.maze.grid, tuple(self.gates)
        chosen = self.algorithm.get()
        names = ALGORITHMS if compare else (chosen,)
        animated = self.animate.get() and not compare
        self.preview()

        def search(send, stop):
            def report(batch):
                send(("cells", batch))
            for name in names:
                result = solve(grid, *gates, name, report if animated else None, stop.is_set)
                send(("row", result))
                if name == chosen:
                    selected = result
            send(("done", selected))

        self.launch(search, "Comparing without animation…" if compare else "Searching…")

    def launch(self, worker, message):
        """Un canal separat pentru fiecare sarcină previne rezultate vechi."""
        self.invalidate()
        self.message(message)
        events = Queue()
        stop = self.stop = Event()

        def work():
            try:
                worker(events.put, stop)
            except InterruptedError:
                return
            except Exception as error:
                events.put(("error", str(error)))

        Thread(target=work, daemon=True).start()
        self.pending = []
        self.poll(events)

    def poll(self, events):
        """Consumă un număr limitat de celule fără blocarea ferestrei."""
        self.job = None
        size = self.maze.grid.size if self.maze else 1
        limit = max(1, int(min(1000, size**0.5) * 10**(self.speed.get()-2)))
        if not self.animate.get():
            limit = 50000
        cells = []
        while len(cells) < limit:
            if self.pending:
                take = limit-len(cells)
                cells.extend(self.pending[:take])
                self.pending = self.pending[take:]
                continue
            try:
                kind, data = events.get_nowait()
            except Empty:
                break
            if kind == "cells":
                self.pending = data
            elif kind == "error":
                self.message(data)
                return
            elif kind == "maze":
                self.source = data.original
                self.install(data)
                return
            elif kind == "row":
                length = len(data.path)-1 if data.path else "—"
                self.table.insert("", "end", values=(data.algorithm, "Yes" if data.path else "No",
                                                      length, data.visited, f"{data.ms:.3f}"))
            elif kind == "done":
                if data.path:
                    self.result = data
                    self.render()
                    self.message(data.algorithm + " · " + str(len(data.path)-1) + " steps")
                else:
                    self.preview()
                    self.message("No path between the selected points.")
                return
        if cells:
            explore(self.frame, cells)
            self.right.show(overlay(self.maze, self.gates, frame=self.frame))
        self.job = self.after(25, self.poll, events)
