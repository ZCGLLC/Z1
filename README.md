# Z1

**Z1 v0.1 — a simulated INT8 AI inference accelerator.**

This repository is the first working prototype of an AI-compute architecture:
RTL, a Verilator model, a Python runtime, a tiny neural-network demo,
synthesis, and an educational GDSII floorplan. It is not a GPU, and it is
not a claim that a new company already competes with NVIDIA.

The v0.1 thesis is narrower and testable:

> Z1 executes INT8 matrix multiplies on a 4×4 output-stationary MAC array
> so partial sums stay on-chip until a tile is finished, and the array can
> be kept fully utilized on aligned GEMMs.

```
Neural network  →  Z1 Python runtime  →  Z1 opcodes
        →  simulated 4×4 INT8 array  →  GEMM / ReLU  →  correct result
```

## Quick start

Requires Python 3.10+, NumPy, pytest, [Verilator](https://verilator.org/) 5.x,
and [Yosys](https://yosyshq.net/yosys/) (optional, for synthesis).

```bash
sudo apt-get install verilator yosys python3-pytest python3-numpy

make sim          # RTL self-check
make test         # RTL + Python tests
make demo         # GEMM hello-world + tiny MLP inference
make bench        # utilization / cycle table
make synth gds    # Yosys netlist + educational GDSII
```

Python API:

```python
import numpy as np
import z1

z = z1.Accelerator()          # uses RTL sim when build/libz1sim.so exists
A = np.random.randint(-8, 8, (8, 8), dtype=np.int8)
B = np.random.randint(-8, 8, (8, 8), dtype=np.int8)
C = z.matmul(A, B)            # INT32 accumulators
print(z.last_metrics.format())
print(np.array_equal(C, A.astype(np.int32) @ B.astype(np.int32)))
```

## What is in the box

| Piece | Location |
|-------|----------|
| Founder guide (start here if you are not a chip engineer) | [docs/FOUNDER_GUIDE.md](docs/FOUNDER_GUIDE.md) |
| Architecture spec | [docs/SPECIFICATION.md](docs/SPECIFICATION.md) |
| RTL | [`rtl/`](rtl/) |
| Verilator C API + testbench | [`sim/`](sim/), [`tb/`](tb/) |
| Python runtime / NN / quantize | [`python/z1/`](python/z1/) |
| Tiny MLP demo | [`examples/infer_mlp.py`](examples/infer_mlp.py) |
| Benchmarks | [`benchmarks/run_bench.py`](benchmarks/run_bench.py) |
| Synthesis | [`synth/synth.ys`](synth/synth.ys) |
| Educational GDS | [`tools/floorplan_gds.py`](tools/floorplan_gds.py) |
| Roadmap | [docs/ROADMAP.md](docs/ROADMAP.md) |
| Honest limitations | [docs/LIMITATIONS.md](docs/LIMITATIONS.md) |

Hardware modules follow the v0.1 blueprint:

`z1_mac` → `z1_processing_element` → `z1_matrix_array` → `z1_memory` →
`z1_activation` → `z1_controller` → `z1_top`

Educational floorplan (not a tapeout):

![Z1 v0.1 floorplan](docs/z1_floorplan.svg)

## Architecture at a glance

```
Host MMIO
   │
   ├─ SRAM A (4 banks × 256 × INT8)  activations
   ├─ SRAM B (4 banks × 256 × INT8)  weights
   ├─ SRAM C (4 banks × 256 × INT32) results
   │
   └─ 4×4 output-stationary MAC array  ── ReLU
         16 × (INT8 × INT8 + INT32)
```

Peak: **16 MACs per cycle**. On-chip GEMM up to **32×32×32**; the runtime
tiles larger multiplies on the host.

## Prototype completion (v0.1)

| Gate | v0.1 |
|------|------|
| Spec written | yes |
| RTL simulates correctly | `make sim` |
| Python talks to the device | `z1.Accelerator` |
| Real (tiny) NN workload | 16→8→4 INT8 MLP |
| Performance counters | cycles, MACs, SRAM traffic, utilization |
| Synthesizable | Yosys generic mapping |
| GDS artifact | educational floorplan, not tapeout-clean |
| FPGA / silicon | not in this milestone — see roadmap |

## License

Apache-2.0. See [LICENSE](LICENSE).
