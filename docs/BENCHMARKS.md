# Z1 v0.1 Benchmarks

Run:

```
make lib
python3 benchmarks/run_bench.py
```

## Methodology

- Operands are random INT8 matrices.
- Golden reference is NumPy `int32` matmul (`A.astype(int32) @ B.astype(int32)`).
- Cycle, MAC, and SRAM counters come from the RTL (or the cycle-accurate
  functional model, which is required to match the RTL FSM).
- **Array utilization** counts only COMPUTE cycles (the cycles the mesh is
  issued work).
- **Busy utilization** and **ops/cycle** include sequencer, accumulator
  clear, and writeback — the honest system number.

## Expected pattern

For tile-aligned shapes (`M,N` multiples of 4):

| Shape | Compute util | Notes |
|-------|--------------|--------|
| 4×4×K | 100% of compute cycles | one tile |
| 32×32×32 | 100% of compute cycles | 64 tiles |
| 5×7×K | <100% | masked edges |

Writeback costs 4 cycles per tile regardless of K, so **ops/cycle** rises
toward the peak of 32 as K grows.

Peak: **16 MACs/cycle = 32 ops/cycle**.

## Synthesis snapshot (Yosys 0.33, generic mapping)

Memories kept as `$mem_v2` macros (not exploded into flip-flops):

| Item | Count |
|------|-------|
| Cells (hierarchy) | ~17k generic gates |
| 4×4 PE array | 16 × `z1_processing_element` |
| SRAM macros | 12 (`$mem_v2`) |
| Flip-flops (control + PE acc) | ~700 |

This is a technology-independent netlist, not mm² or watts.

## Physical design

Output-stationary tiling does **not** write INT32 partial sums during the
K loop. SRAM writes equal `M*N` (one result per output). SRAM reads equal
`ceil(M/4)*ceil(N/4)*K*(valid_rows+valid_cols)` because A is reused across
N-tiles and B across M-tiles — classic output-stationary traffic.

A weight-stationary next step would invert that reuse; v0.2 should compare
the two on a real layer shape.

## What is not claimed

These counters are architectural, not silicon:

- No process node, no GHz, no watts.
- Host MMIO load time is not included (a DMA engine would hide it).
- Yosys `stat` is a gate count, not an area in mm².
- The GDS file is a floorplan artifact, not a DRC-clean layout.
