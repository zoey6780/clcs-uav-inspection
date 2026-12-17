"""Inspect the scientific figures as rendered from the actual PDF files."""
import math
from pathlib import Path
import sys

import fitz
from PIL import Image, ImageDraw


root, preview = map(Path, sys.argv[1:])
paths = sorted(root.glob("Fig*.pdf"))
assert len(paths) == 11
thumbs = []
for path in paths:
    with fitz.open(path) as pdf:
        assert len(pdf) == 1, path
        page = pdf[0]
        assert page.get_drawings() and page.get_text().strip(), path
        rendered = page.get_pixmap(matrix=fitz.Matrix(.9, .9), alpha=False)
        image = Image.frombytes("RGB", (rendered.width, rendered.height), rendered.samples)
        image.thumbnail((435, 275))
        thumbs.append((path.name.split("_")[0], image))
board = Image.new("RGB", (1380, math.ceil(len(thumbs) / 3) * 310), "#e3e8ec")
draw = ImageDraw.Draw(board)
for n, (label, image) in enumerate(thumbs):
    x, y = 460 * (n % 3), 310 * (n // 3)
    board.paste(image, (x + (460 - image.width) // 2, y + 24))
    draw.text((x + 12, y + 6), label, fill="black")
board.save(preview)
print("Verified 11 one-page vector PDFs and rendered the figure preview.")
