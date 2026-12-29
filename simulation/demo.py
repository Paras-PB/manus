"""Assemble the procedural verifier demo as a standalone, offline page."""
import json
from pathlib import Path


def make():
    src = Path("strokes.js").read_text(encoding="utf8").split("function examples")[0]
    model = json.loads(Path("synthetic.json").read_text(encoding="utf8"))["weights"]
    html = Path("demo.in").read_text(encoding="utf8").replace(
        "/*MODEL*/",src+"\nconst weights="+json.dumps(model)+";")
    header = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Manus | Simulated hands</title>
    <style>body{color-scheme:light dark;color:CanvasText;background:Canvas;font:16px/1.55 system-ui;
    max-width:830px;margin:4vw auto;padding:18px} button,select{font:inherit;padding:7px}
    h1{font:3em Georgia;margin:5px 0}.viz-controls{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
    </style><body><h1>Manus</h1><p>Procedural test only. The simulated hand changes at pages 5 and 9.
    The score measures evidence of a change, with 0.5 as the cutoff.</p>"""
    Path("demo.html").write_text(header+html+"</body></html>",encoding="utf8")


if __name__=="__main__":
    make()
