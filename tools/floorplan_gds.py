#!/usr/bin/env python3
"""Generate an educational GDSII floorplan of Z1 v0.1.

This is not a foundry-clean tapeout. It records the intended physical
organization of the accelerator (compute array, SRAM banks, controller, I/O)
as real GDSII geometry so the prototype produces a GDS artifact. A production
layout requires OpenROAD/OpenLane plus a PDK (for example SKY130).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gdsii_writer import GdsWriter, boundary, text  # noqa: E402

# Coordinates in nanometers (GDS user unit = 1 nm)
UM = 1000


def rect(layer, x, y, w, h, dt=0):
    return boundary(layer, x, y, x + w, y + h, dt)


def main() -> None:
    out_dir = ROOT / "build" / "gds"
    out_dir.mkdir(parents=True, exist_ok=True)

    die_w, die_h = 400 * UM, 300 * UM  # 400 µm x 300 µm conceptual die
    elements = []

    # Die outline — layer 235 (prBoundary-style)
    elements.append(rect(235, 0, 0, die_w, die_h, 4))
    elements.append(text(64, 10 * UM, die_h - 15 * UM, "Z1 v0.1 AI ACCELERATOR"))

    # I/O pad ring
    pad = 20 * UM
    elements.append(rect(68, 0, 0, die_w, pad))  # south
    elements.append(rect(68, 0, die_h - pad, die_w, pad))
    elements.append(rect(68, 0, 0, pad, die_h))
    elements.append(rect(68, die_w - pad, 0, pad, die_h))
    elements.append(text(64, 24 * UM, 6 * UM, "HOST MMIO / CLK / RST"))

    core_x, core_y = 30 * UM, 30 * UM

    # SRAM A (left)
    elements.append(rect(66, core_x, 160 * UM, 80 * UM, 100 * UM))
    elements.append(text(64, core_x + 8 * UM, 245 * UM, "SRAM A"))
    elements.append(text(64, core_x + 8 * UM, 232 * UM, "4x256xINT8"))

    # SRAM B (left lower)
    elements.append(rect(66, core_x, 40 * UM, 80 * UM, 100 * UM))
    elements.append(text(64, core_x + 8 * UM, 125 * UM, "SRAM B"))
    elements.append(text(64, core_x + 8 * UM, 112 * UM, "4x256xINT8"))

    # 4x4 MAC array (center)
    array_x, array_y = 130 * UM, 70 * UM
    pe = 28 * UM
    gap = 4 * UM
    for r in range(4):
        for c in range(4):
            x = array_x + c * (pe + gap)
            y = array_y + (3 - r) * (pe + gap)
            elements.append(rect(67, x, y, pe, pe))
            elements.append(text(64, x + 3 * UM, y + 12 * UM, f"PE{r}{c}"))
    elements.append(text(64, array_x, array_y + 4 * (pe + gap) + 4 * UM, "4x4 INT8 MAC ARRAY"))

    # Accumulator / C SRAM (right)
    elements.append(rect(66, 300 * UM, 70 * UM, 70 * UM, 140 * UM))
    elements.append(text(64, 305 * UM, 195 * UM, "SRAM C"))
    elements.append(text(64, 305 * UM, 182 * UM, "4x256xINT32"))
    elements.append(text(64, 305 * UM, 169 * UM, "ACC / RELU"))

    # Controller (top)
    elements.append(rect(69, 130 * UM, 230 * UM, 160 * UM, 40 * UM))
    elements.append(text(64, 150 * UM, 248 * UM, "CONTROLLER / METRICS"))

    # Activation engine
    elements.append(rect(70, 300 * UM, 230 * UM, 70 * UM, 40 * UM))
    elements.append(text(64, 308 * UM, 248 * UM, "ReLU"))

    stats_path = ROOT / "build" / "synth" / "z1_stats.txt"
    if stats_path.exists():
        excerpt = stats_path.read_text()[:120].replace("\n", " ")
        elements.append(text(64, 30 * UM, 18 * UM, "YOSYS " + excerpt[:48]))

    json_path = ROOT / "build" / "synth" / "z1_netlist.json"
    extra = []
    if json_path.exists():
        extra.append(text(64, 200 * UM, 18 * UM, "netlist.json present"))

    gds = GdsWriter("Z1_V01")
    gds.add_structure("z1_top", elements)
    gds_path = out_dir / "z1_v01.gds"
    gds.write(gds_path)

    # Companion SVG so the floorplan is reviewable without a GDS viewer.
    svg = _svg()
    svg_path = out_dir / "z1_v01_floorplan.svg"
    svg_path.write_text(svg)

    print(f"wrote {gds_path} ({gds_path.stat().st_size} bytes)")
    print(f"wrote {svg_path}")


def _svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300" width="800" height="600">
  <rect x="0" y="0" width="400" height="300" fill="#0b1020" stroke="#7aa2f7" stroke-width="2"/>
  <text x="12" y="18" fill="#c0caf5" font-family="monospace" font-size="12">Z1 v0.1 AI Accelerator — educational floorplan</text>
  <rect x="30" y="40" width="80" height="100" fill="#1a3a4a" stroke="#7dcfff"/>
  <text x="40" y="90" fill="#7dcfff" font-family="monospace" font-size="10">SRAM A</text>
  <rect x="30" y="160" width="80" height="100" fill="#1a3a4a" stroke="#7dcfff"/>
  <text x="40" y="210" fill="#7dcfff" font-family="monospace" font-size="10">SRAM B</text>
  <rect x="130" y="30" width="160" height="40" fill="#3a2a1a" stroke="#e0af68"/>
  <text x="145" y="54" fill="#e0af68" font-family="monospace" font-size="10">CONTROLLER</text>
  <g fill="#1a2a4a" stroke="#bb9af7">
    <rect x="130" y="90" width="28" height="28"/><rect x="162" y="90" width="28" height="28"/>
    <rect x="194" y="90" width="28" height="28"/><rect x="226" y="90" width="28" height="28"/>
    <rect x="130" y="122" width="28" height="28"/><rect x="162" y="122" width="28" height="28"/>
    <rect x="194" y="122" width="28" height="28"/><rect x="226" y="122" width="28" height="28"/>
    <rect x="130" y="154" width="28" height="28"/><rect x="162" y="154" width="28" height="28"/>
    <rect x="194" y="154" width="28" height="28"/><rect x="226" y="154" width="28" height="28"/>
    <rect x="130" y="186" width="28" height="28"/><rect x="162" y="186" width="28" height="28"/>
    <rect x="194" y="186" width="28" height="28"/><rect x="226" y="186" width="28" height="28"/>
  </g>
  <text x="145" y="250" fill="#bb9af7" font-family="monospace" font-size="10">4x4 INT8 MAC ARRAY</text>
  <rect x="300" y="90" width="70" height="140" fill="#1a3a2a" stroke="#9ece6a"/>
  <text x="308" y="155" fill="#9ece6a" font-family="monospace" font-size="10">SRAM C</text>
  <rect x="300" y="30" width="70" height="40" fill="#3a1a2a" stroke="#f7768e"/>
  <text x="318" y="54" fill="#f7768e" font-family="monospace" font-size="10">ReLU</text>
</svg>
"""


if __name__ == "__main__":
    main()
