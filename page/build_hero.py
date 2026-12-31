"""Insert the header scene (page/hero.html) at the top of docs/previous.html.

Weather for the hero comes from docs/weather.json: the latest record for a few cities.
Everything else (plume, stations, solver) is computed in the browser with the same
model as the explorer below it.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CITIES = ["Ranchi", "Mumbai", "New Delhi", "Kolkata", "Chennai"]


def main():
    wx = json.loads((ROOT / "docs/weather.json").read_text())
    pick = []
    for c in CITIES:
        rows = sorted((r for r in wx if r[0] == c), key=lambda r: r[1])
        pick.append(rows[-1])
    block = (ROOT / "page/hero.html").read_text().replace("__WX__", json.dumps(pick))
    idx = ROOT / "docs/previous.html"
    s = re.sub(r"\n?<!--HEADER-->.*?<!--/HEADER-->\n?", "\n", idx.read_text(), flags=re.S)
    j = s.index(">", s.index("<body")) + 1
    idx.write_text(s[:j] + "\n<!--HEADER-->\n" + block + "\n<!--/HEADER-->\n" + s[j:])
    print("hero inserted", [p[:2] for p in pick])


if __name__ == "__main__":
    main()
