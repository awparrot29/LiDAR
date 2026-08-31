"""Render a joint track as a self-contained stick-figure page.

    python3 run.py            # writes track_shipped.json
    python3 make_viewer.py    # writes viewer.html

Front view, side view, and per-joint depth traces with a playhead. Open the
result in any browser; everything is inlined, so it needs no server.
"""
import json, io, os

track = json.load(open("track_shipped.json"))
template = io.open(os.path.join(os.path.dirname(__file__), "viewer_template.html"),
                   encoding="utf-8").read()
html = (template
        .replace("__TRACK__", json.dumps(track))
        .replace("__MAX__", str(len(track) - 1)))
io.open("viewer.html", "w", encoding="utf-8").write(html)
print("viewer.html", os.path.getsize("viewer.html") // 1024, "KB,", len(track), "frames")
