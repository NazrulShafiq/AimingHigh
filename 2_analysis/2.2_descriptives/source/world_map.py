#!/usr/bin/env python3
"""Generate the world map of the funders that run vertically ranked grant programs.

    python3 world_map.py

Writes output/world_map.tex: a TikZ picture, in the Equal Earth projection, with the countries
whose research funder runs a top and a regular program with overlapping eligibility, and
equalizes success rates across fields within each program, in blue, and every other country
in grey. The first four funders are the ones named in the introduction of the paper
(Writeup.tex, the paragraph "Although our headline result is motivated by the MSCA ..."):
  European Union   MSCA (Global vs European Fellowship) and ERC (Advanced vs Consolidator)
  China            NSFC (Young Scientists Fund A, B and C)
  Japan            JSPS KAKENHI (Scientific Research A, B and C)
  Canada           SSHRC (Insight Grants vs Insight Development Grants)
and three more were found later:
  Chile            ANID FONDECYT (Regular vs Iniciacion): one application across the two
                   contests; within each contest, each study group gets the share of the funds
                   that its projects request ("Distribucion de Recursos en los Concursos
                   Fondecyt", https://www.conicyt.cl/fondecyt/files/2012/08/DISTRIBUCION-DE-RECURSOS-CONCURSOS-FONDECYT.pdf)
  South Korea      NRF individual basic research (mid-career types 1 and 2 and creative type,
                   early-career): one application as lead investigator; 90% of the budget is
                   allocated across fields by application demand (MSIT/NRF, 2024 basic research
                   briefing, 17 January 2024, p. 18)
  Norway           RCN FRIPRO (Researcher Project for Experienced vs for Early Career
                   Scientists): one application across the calls; each round, 90% of the budget
                   follows the previous split across the three domains and 10% the amounts
                   applied for, with the goal of equal success rates across domains and across
                   the calls (FRIPRO granting principles v1.0, 2024, section 1.3,
                   https://forskningsradet.no/siteassets/malgruppene/forskningsorganisasjoner/fripro-granting-principles-v.1.0.pdf)
The EU programs are coloured over the 27 member states (not the Horizon Europe associated
countries, which also host their grants). Only the picture, as wide as \\linewidth: the document
that inputs it supplies the figure environment, the caption and the label.

Input: 0_raw/natural_earth/ne_110m_admin_0_countries.geojson (Natural Earth 1:110m countries,
public domain). Antarctica is left out; Malta is too small to appear at this scale.
"""

import json
import math
import re
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1]
RAW = MODULE.parents[1] / "0_raw" / "natural_earth" / "ne_110m_admin_0_countries.geojson"
OUTDIR = MODULE / "output"

EU27 = ("AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL "
        "PRT ROU SVK SVN ESP SWE").split()
# name (LaTeX, \\ breaks the line), Natural Earth ADM0_A3 codes, programs, (lon, lat) of the
# label and of the end of its leader line inside the country, and the side of the label the
# leader line leaves from
FUNDERS = [
    ("Canada", ["CAN"], "SSHRC", (-150, 38), (-112, 57), "north east"),
    ("European\\\\Union", EU27, "MSCA, ERC", (-40, 32), (6, 48), "north east"),
    ("China", ["CHN"], "NSFC", (80, 0), (100, 30), "north"),
    ("Japan", ["JPN"], "KAKENHI", (164, 33), (140, 37), "north west"),
    ("South\\\\Korea", ["KOR"], "NRF", (141, 8), (128, 36.5), "north west"),
    ("Chile", ["CHL"], "FONDECYT", (-102, -36), (-71, -33), "east"),
    ("Norway", ["NOR"], "FRIPRO", (-40, 67), (12, 64), "east"),
]
BLUE = "2A78D6"          # categorical slot 1, the blue of the data figures
LAND = "D3D6DB"          # neutral grey of the countries without such programs
DROP = {"ATA"}           # Antarctica


def equal_earth(lon, lat):
    """Equal Earth projection (Savric, Patterson and Jenny 2018) of degrees, unit sphere."""
    a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
    t = math.asin(math.sqrt(3) / 2 * math.sin(math.radians(lat)))
    x = (2 * math.sqrt(3) * math.radians(lon) * math.cos(t)
         / (3 * (9 * a4 * t**8 + 7 * a3 * t**6 + 3 * a2 * t**2 + a1)))
    y = a4 * t**9 + a3 * t**7 + a2 * t**3 + a1 * t
    return x, y


def rings(geometry):
    polys = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return [ring for poly in polys for ring in poly]


def figure_world_map():
    features = [f for f in json.loads(RAW.read_text())["features"]
                if f["properties"]["ADM0_A3"] not in DROP]
    blue = {code for _, codes, *_ in FUNDERS for code in codes}
    found = {f["properties"]["ADM0_A3"] for f in features}
    missing = blue - found - {"MLT"}
    if missing:
        raise SystemExit(f"countries not in the map data: {sorted(missing)}")

    projected = []           # (ADM0_A3, [[(x, y), ...], ...])
    for f in features:
        projected.append((f["properties"]["ADM0_A3"],
                          [[equal_earth(lon, lat) for lon, lat in ring] for ring in rings(f["geometry"])]))
    xs = [x for _, rs in projected for r in rs for x, _ in r]
    ys = [y for _, rs in projected for r in rs for _, y in r]
    x0, y0 = min(xs), min(ys)
    width = (max(xs) - x0) / 0.995      # leave room for the outer half of the white borders

    def pt(x, y):
        return f"({x - x0:.3f},{y - y0:.3f})"

    def path(rs):
        out = []
        for r in rs:
            pts = [pt(x, y) for x, y in r]
            pts = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
            out.append("--".join(pts) + "--cycle")
        return " ".join(out)

    lines = [
        "% World map: countries whose research funder runs vertically ranked grant programs with",
        "% success rates equalized across fields, as listed in the introduction of the paper.",
        "% GENERATED BY world_map.py - edit that file, not this one. Only the picture, as wide as",
        "% \\linewidth: the document that inputs it supplies the figure environment, the caption and the label.",
        "% Blue: " + "; ".join(f"{name.replace(chr(92) * 2, ' ')} ({programs})"
                               for name, _, programs, *_ in FUNDERS) + ".",
        "% Map: Natural Earth 1:110m countries (public domain), Equal Earth projection, no Antarctica.",
        f"\\definecolor{{mapFunder}}{{HTML}}{{{BLUE}}}",
        f"\\definecolor{{mapLand}}{{HTML}}{{{LAND}}}",
        f"\\begin{{tikzpicture}}[x={1 / width:.5f}\\linewidth, y={1 / width:.5f}\\linewidth,",
        "  country/.style={draw=white, line width=0.2pt, line join=round, even odd rule}]",
    ]
    # grey countries first, so that the borders of the blue ones are drawn on top
    for code, rs in sorted(projected, key=lambda c: c[0] in blue):
        fill = "mapFunder" if code in blue else "mapLand"
        lines.append(f"\\fill[country, fill={fill}] % {code}\n  {path(rs)};")
    for name, _, programs, label, tip, side in FUNDERS:
        lx, ly = equal_earth(*label)
        tx, ty = equal_earth(*tip)
        node = re.sub("[^A-Za-z]", "", name)
        lines += [
            f"\\node[align=center, font=\\footnotesize, inner sep=1.5pt] ({node}) at {pt(lx, ly)}",
            "  {" + "\\\\".join(f"\\textbf{{{part}}}" for part in name.split("\\\\"))
            + f"\\\\{programs}}};",          # bold each line: no \\ inside a group of a node
            f"\\draw[black!60, line width=0.5pt] ({node}.{side}) -- {pt(tx, ty)};",
            f"\\fill[black!60] {pt(tx, ty)} circle[radius=0.9pt];",
        ]
    lines.append("\\end{tikzpicture}")
    (OUTDIR / "world_map.tex").write_text("\n".join(lines) + "\n")
    print("wrote output/world_map.tex")


if __name__ == "__main__":
    OUTDIR.mkdir(exist_ok=True)
    figure_world_map()
