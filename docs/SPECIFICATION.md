# Z1 v0.1 Architecture Specification

**Processor name:** Z1  
**Version:** v0.1  
**Primary workload:** INT8 AI inference (GEMM + ReLU)  
**Status:** Simulated RTL prototype  

## 1. Problem

Z1 is an inference accelerator, not a general-purpose GPU. The first
design hypothesis is:

> Can a small output-stationary INT8 MAC array execute matrix-multiplication
> based inference with high compute-array utilization and without writing
> partial sums back to memory on every multiply?

v0.1 exists to prove that hypothesis in simulation, not to beat a datacenter
GPU on absolute throughput.

## 2. Block diagram

```
          Host Python runtime
                  │
                  ▼
        ┌──────────────────┐
        │  MMIO interface  │
        └────────┬─────────┘
                 │
    ┌────────────┼────────────┐
    ▼            ▼            ▼
 SRAM A       SRAM B       SRAM C
  INT8         INT8         INT32
 4 banks      4 banks      4 banks
    │            │            ▲
    └──────► 4×4 MAC array ───┘
             (output-stat.)
                    │
                    ▼
              ReLU engine
```

Data path: **Input interface → local SRAM → matrix processing array →
accumulator (inside each PE) → activation engine → output interface.**

## 3. Compute array

| Parameter | Value |
|-----------|--------|
| Array | 4 × 4 processing elements |
| MAC format | INT8 × INT8 → INT32 accumulate |
| Dataflow | Output-stationary, row/column broadcast |
| Peak | 16 MACs / cycle (32 arithmetic ops / cycle) |
| Max problem | 32 × 32 × 32 on-chip (host tiles larger GEMMs) |

Each PE keeps its accumulator locally. A K-length reduction therefore
performs 16 reads of A-column fragments and 16 reads of B-row fragments
per cycle, and **zero** partial-sum writebacks until the tile is finished.

## 4. Memory

Three 4-bank SRAMs, combinational-read model for the prototype:

| Bank group | Geometry | Role |
|------------|----------|------|
| A | 4 × 256 × INT8 | Activations / left GEMM operand |
| B | 4 × 256 × INT8 | Weights / right GEMM operand |
| C | 4 × 256 × INT32 | Accumulators / results |

Layout uses a **fixed stride of 32** so host and controller addressing is
bit-slicing, not division:

- `A[m,k]` → bank `m[1:0]`, addr `{m[4:2], k[4:0]}`
- `B[k,n]` → bank `n[1:0]`, addr `{n[4:2], k[4:0]}`  (stored as `mem[n,k]`)
- `C[m,n]` → bank `n[1:0]`, addr `{m[4:0], n[4:2]}`

## 5. Instructions

| Opcode | Code | Action |
|--------|------|--------|
| NOP | 0 | No operation |
| MATMUL | 1 | `C = A @ B` over programmed M, N, K |
| RELU | 2 | `C = max(C, 0)` |
| CLEAR | 3 | `C = 0` over programmed M, N |

Tiling: `ceil(M/4)` by `ceil(N/4)` output tiles. Partial tiles are masked.

Cycle model for MATMUL (matches the RTL FSM):

```
cycles = 2 + ceil(M/4)*ceil(N/4)*(K + 5)
```

(`PREP` + `DONE` + per tile: 1 clear + K compute + 4 row writebacks)

## 6. Host MMIO

| Address | Name | Notes |
|---------|------|-------|
| `0x0000–0x03FF` | A SRAM | byte, 32-stride |
| `0x0400–0x07FF` | B SRAM | byte, 32-stride, `mem[n*32+k]=B[k,n]` |
| `0x1000–0x1FFC` | C SRAM | little-endian INT32 words |
| `0xF000` | CTRL | `[7:4]` opcode, `[0]` start |
| `0xF004` | STATUS | `[0]` busy, `[1]` done |
| `0xF008/0C/10` | DIM_M/N/K | 1–32 |
| `0xF014` | CYCLES | busy cycles of last op |
| `0xF018` | MACS | valid MAC count |
| `0xF01C/20` | MEM_RD / MEM_WR | controller SRAM traffic |
| `0xF024` | COMP_CYC | cycles spent in COMPUTE |

## 7. Software

Python package `z1`:

```python
import z1
accel = z1.Accelerator()          # RTL sim if libz1sim.so exists
C = accel.matmul(A, B)            # INT8 in, INT32 out
Y = accel.relu(C)
```

Neural-network path: train a tiny MLP in NumPy, quantize symmetrically to
INT8, run `Linear` GEMMs on Z1, apply hardware ReLU on INT32 accumulators,
requantize on the host.

## 8. Verification

- Self-checking Verilator testbench (`make sim`)
- Python tests vs NumPy INT32 (`make test`)
- RTL vs predicted cycle/MAC counters
- End-to-end 16→8→4 classifier (`examples/infer_mlp.py`)

## 9. Non-goals (v0.1)

- Floating-point, INT4, sparsity, and convolution units
- DMA, multi-core, cache hierarchy, virtual memory
- Foundry-clean GDS / timing-closed P&R
- CUDA / ONNX / PyTorch compiler stack

Those belong to v0.2+, FPGA, and experimental ASIC stages.
