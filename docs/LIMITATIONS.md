# Limitations

Z1 v0.1 is a prototype. The following are known and intentional.

## Architecture

- 4×4 array and 32-stride SRAM are teaching-scale.
- Only MATMUL, ReLU, and CLEAR. No conv, softmax, layernorm, or attention.
- Symmetric INT8 only. No zero-points, per-channel scales, or FP16.
- Combinational SRAM reads are a simulation convenience; a tapeout would
  use compiled SRAM with registered reads and a 1-cycle extra latency.
- No DMA: the Python host pokes MMIO byte-by-byte (slow, not representative
  of PCIe/SoC bandwidth).
- Host tiling of >32 dimensions is functionally correct but multiplies
  launch overhead.

## Tools

- Verilator is the supported simulator. Icarus Verilog is not.
- Yosys synthesis leaves memories unmapped; gate counts exclude SRAM macros.
- The GDSII file is an **educational floorplan**, not a foundry-clean
  layout. DRC/LVS/PEX, clock-tree synthesis, and timing closure need
  OpenROAD/OpenLane and a PDK.
- FPGA files are a placeholder (PCF + notes). No bitstream is produced in CI
  because nextpnr is optional and no board is present.

## Software

- Not CUDA, not ONNX Runtime, not a compiler.
- Quantization is naive symmetric per-tensor.
- The tiny MLP is a synthetic 4-class 4×4-pattern task, not ImageNet or a
  language model.

## Business

Passing v0.1 does not prove a semiconductor company can compete with NVIDIA.
It proves the team can specify, implement, verify, measure, and document an
accelerator idea. That is the intended $0 milestone.
