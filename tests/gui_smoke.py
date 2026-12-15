"""Test cu fereastră reală, rulat separat din directorul proiectului."""
from unittest.mock import patch
from gui import App
from PIL import Image


def steps():
    app.run()
    yield
    assert app.result
    app.run(True)
    yield
    assert len(app.table.get_children()) == 4
    app.apply_image("examples/maze.png")
    yield
    assert app.source
    app.arm(0)
    app.pick(.116, .001)
    assert app.select is None
    app.zoom(1.5)
    app.animate.set(False)
    app.run()
    yield
    assert app.result, app.status["text"]
    with patch("gui.filedialog.asksaveasfilename", return_value="example_result.png"):
        app.save()
    with Image.open("example_result.png") as im:
        im.verify()
    app.reset()
    yield
    app.run()
    app.clear()
    assert not app.maze and not app.job


def advance():
    if app.job is None:
        try:
            next(sequence)
        except StopIteration:
            print("GUI OK")
            app.success = True
            app.destroy()
            return
    app.after(50, advance)


if __name__ == "__main__":
    app = App()
    app.success = False
    sequence = steps()
    app.after(100, advance)
    app.after(15000, app.destroy)
    app.mainloop()
    assert app.success
