# Z1 Architecture

For a non-engineer walkthrough of the whole repo, see [FOUNDER_GUIDE.md](FOUNDER_GUIDE.md).

## Why this dataflow

AI inference is dominated by dense matrix multiplication. A conventional
CPU or a naive accelerator that writes every partial product back to SRAM
spends energy on data movement, not arithmetic.

Z1 v0.1 is **output-stationary**:

1. A 4×4 output tile is assigned to the 16 PEs.
2. Accumulators live in the PEs for the entire K reduction.
3. Each cycle broadcasts 4 INT8 activations and 4 INT8 weights.
4. 16 MACs fire; partial sums do not touch SRAM.
5. After K cycles the 16 INT32 results are written (4 per cycle).

For a tile-aligned GEMM the compute-phase array utilization is 100%.
Writeback and tile-clear add a small, predictable overhead of 5 cycles per
tile (`1 + 4`) plus two sequencer cycles for the whole op.

## Competitive thesis (prototype)

**Z1 is an INT8 inference architecture that keeps partial sums on-array
and feeds a 4×4 MAC mesh from 4-bank SRAM so the array is not starved by
single-ported memory.**

That is a local, measurable claim. It is not “faster than NVIDIA.”

Evidence v0.1 can produce:

| Metric | How it is measured |
|--------|--------------------|
| Array utilization | `macs / (16 × compute_cycles)` |
| Busy utilization | `macs / (16 × total_cycles)` |
| Ops/cycle | `2 × macs / cycles` |
| Memory movement | controller SRAM reads/writes |
| Correctness | bit-exact vs NumPy INT32 |

## Scaling

| Generation | Array | On-chip GEMM | Notes |
|------------|-------|--------------|--------|
| v0.1 | 4×4 | 32³ | this repository |
| v0.2 | 8×8 or 16×16 | larger SRAM, DMA | next |
| FPGA | same RTL | board I/O | physical prototype |
| ASIC | compiled SRAM + std cells | SKY130 / gf180 | experimental silicon |

The PE, memory banking scheme, and opcode map are intended to survive
those steps with parameterization rather than a rewrite.

## RTL modules

| File | Role |
|------|------|
| `rtl/z1_mac.sv` | INT8 multiply + INT32 add |
| `rtl/z1_processing_element.sv` | registered accumulator |
| `rtl/z1_matrix_array.sv` | 4×4 PE mesh |
| `rtl/z1_memory.sv` | 4-bank SRAM |
| `rtl/z1_activation.sv` | ReLU |
| `rtl/z1_controller.sv` | tile FSM + counters |
| `rtl/z1_top.sv` | MMIO + interconnect |

## Software stack

```
NumPy / user model
        ↓
z1.Accelerator  (runtime)
        ↓
libz1sim.so     (Verilator)   or   FunctionalBackend
        ↓
z1_top RTL
```

The functional backend is cycle-accurate for MATMUL counters and
bit-accurate for results. It is the fallback when the shared library is
not built; CI builds both.
