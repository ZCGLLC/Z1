# Z1 Roadmap

This repository is **v0.1 — a simulated INT8 AI accelerator**. It is the
first technical foundation of a semiconductor company, not a GPU product.

```
Z1 v0.1     simulated INT8 accelerator          ← you are here
    ↓
Z1 v0.2     larger array, more ops, DMA sketch
    ↓
Z1 FPGA     RTL on programmable hardware
    ↓
Z1 ASIC     experimental silicon (MPW)
    ↓
Z2          higher-performance architecture
    ↓
Z-Series    commercial inference hardware
    ↓
Z Compute   hardware + compiler + runtime + ecosystem
```

Two tracks must move together: **hardware** (array, memory, silicon) and
**software** (runtime, later compiler, later frameworks). NVIDIA’s moat is
both. v0.1 starts both at the smallest useful size.

## v0.1 exit criteria

- [x] Written architecture specification
- [x] Synthesizable RTL with 4×4 MAC array, SRAM, ReLU, controller
- [x] Automated Verilator testbench
- [x] Python runtime talking to the simulated device
- [x] Tiny neural-network workload
- [x] Reproducible performance counters
- [x] Yosys synthesis netlist
- [x] Educational GDSII floorplan artifact
- [ ] FPGA board bring-up (requires hardware)
- [ ] Foundry-clean GDS / LVS / DRC (requires PDK + OpenROAD)

## v0.2 candidates

- Parameterized 8×8 / 16×16 array
- INT4 and a first floating format (FP16 or BF16)
- Bias-add and requantize in hardware
- Conv2D via im2col or a dedicated engine
- DMA / double buffering
- ONNX subset importer for GEMM+ReLU graphs
- cocotb constrained-random verification
- OpenLane SKY130 tapeout scripts

## Company thesis test

v0.1 is successful as a *company* prototype if the measured numbers make
this sentence defensible:

> Z1 is an AI inference architecture designed to minimize memory movement
> of partial sums and maximize INT8 MAC utilization.

If later generations cannot show a remaining advantage against GPUs, NPUs,
and edge NPUs on a real workload, the product idea should be revised
before anyone funds a 5 nm GPU.
