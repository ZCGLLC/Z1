# Z1 Founder Guide

**Who this is for:** the founder of Z1, who owns the company but does not need to be a semiconductor engineer to understand what has actually been built.

**What this document is:** a plain-language map of the v0.1 repository. Every important file is explained. Every important word is defined using Z1 as the example.

**What this document is not:** a redesign, a pitch deck, or a claim that Z1 competes with NVIDIA.

**Rule used throughout:** simple explanation first, then the technical one.

---

## How to read this guide

1. Read **What exists today** so you know the one-sentence truth.
2. Look at the **architecture diagram** so you can picture the machine.
3. Skim the **concept dictionary** when a word is unfamiliar.
4. Use the **file-by-file tour** when you open the GitHub repo.
5. Walk the **2×2 multiply** once. After that, the rest of the chip makes sense.
6. Read **benchmarks** and **Why Z1 is not yet an NVIDIA competitor** before talking to investors or engineers.

Companion documents (more technical, less teaching):

| Document | Role |
|----------|------|
| [SPECIFICATION.md](SPECIFICATION.md) | The v0.1 blueprint |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Why this dataflow |
| [BENCHMARKS.md](BENCHMARKS.md) | How numbers are measured |
| [LIMITATIONS.md](LIMITATIONS.md) | What is intentionally missing |
| [ROADMAP.md](ROADMAP.md) | v0.1 → v0.2 → FPGA → ASIC |

---

## What exists today (one page)

**Simple.**  
Z1 v0.1 is a *pretend chip* that lives as text files. A program called Verilator reads those files and pretends the chip is running inside your computer. Python talks to that pretend chip, sends it two tables of small integers, and reads back the multiplied result. We also trained a tiny four-class toy network and ran it through the same pretend chip. The answers match ordinary Python math (NumPy).

**Technical.**  
Z1 v0.1 is a cycle-accurate, synthesizable SystemVerilog RTL design of a 4×4 output-stationary INT8 MAC array with three 4-bank SRAMs, a ReLU unit, an MMIO host port, and hardware performance counters. It is simulated with Verilator, driven from a Python runtime (`z1.Accelerator`), checked against a NumPy INT32 golden model, synthesized to a generic gate netlist with Yosys, and accompanied by an educational (not foundry-clean) GDSII floorplan.

**What you own as IP today**

1. An architecture idea, written down.
2. RTL that implements that idea.
3. A software remote control for the simulated device.
4. Tests that prove the math is bit-exact for the cases we ran.
5. Cycle counters that match a published formula.

**What you do not own yet**

- A physical chip.
- An FPGA board running Z1.
- A compiler, CUDA-like stack, or real ML framework plugin.
- A measured frequency, wattage, or mm² area in a real process.
- Evidence that this architecture beats GPUs or NPUs on a product workload.

That is a successful **v0.1**, not a product.

---

## Complete architecture diagram

This is the real v0.1 data path. Arrows are the only way numbers move.

```
┌─────────────────────────────────────────────────────────────────┐
│  Python application                                             │
│  examples/hello_z1.py, examples/infer_mlp.py, your script       │
│  Arrays of INT8 numbers (and, for the toy NN, a tiny model)     │
└────────────────────────────┬────────────────────────────────────┘
                             │  z.matmul(A, B)  /  z.relu(C)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Z1 Python runtime          python/z1/accelerator.py            │
│  Picks RTL sim if build/libz1sim.so exists, else a Python fake  │
│  Packs matrices into the chip's memory layout (stride 32)       │
└────────────────────────────┬────────────────────────────────────┘
                             │  ctypes: z1_write / z1_read
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Verilator C API            sim/z1_api.cpp  →  libz1sim.so      │
│  Wiggles clk, rst_n, host_we, host_addr, host_wdata             │
└────────────────────────────┬────────────────────────────────────┘
                             │  MMIO bus (16-bit address, 32-bit data)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  z1_top                     rtl/z1_top.sv                       │
│  Mailbox + traffic cop: decode address, start opcodes,          │
│  mux host vs controller onto SRAM ports                         │
└──────────────┬─────────────┬──────────────┬─────────────────────┘
               │             │              │
               ▼             ▼              ▼
        ┌──────────┐  ┌──────────┐  ┌──────────────┐
        │ SRAM A   │  │ SRAM B   │  │ SRAM C       │
        │ INT8     │  │ INT8     │  │ INT32        │
        │ left     │  │ right    │  │ results      │
        │ matrix   │  │ matrix   │  │              │
        │ 4 banks  │  │ 4 banks  │  │ 4 banks      │
        └────┬─────┘  └────┬─────┘  └──────▲───────┘
             │             │               │
             │  4 values   │  4 values     │ 16 INT32s
             │  of A[:,k]  │  of B[k,:]    │  written 4/cycle
             ▼             ▼               │
        ┌──────────────────────────────────┴──────────────────────┐
        │  4×4 MAC array          rtl/z1_matrix_array.sv          │
        │                                                         │
        │   PE00 PE01 PE02 PE03     each PE = multiplier +        │
        │   PE10 PE11 PE12 PE13     local INT32 accumulator       │
        │   PE20 PE21 PE22 PE23                                   │
        │   PE30 PE31 PE32 PE33                                   │
        │                                                         │
        │   A broadcast across a row                              │
        │   B broadcast down a column                             │
        │   C[i,j] stays inside PE(i,j) until K is done           │
        └──────────────────────────┬──────────────────────────────┘
                                   │  after K compute cycles
                                   ▼
        ┌─────────────────────────────────────────────────────────┐
        │  Writeback to SRAM C, then optional ReLU                │
        │  rtl/z1_activation.sv  (if opcode = RELU)               │
        └──────────────────────────┬──────────────────────────────┘
                                   │  host reads C over MMIO
                                   ▼
                            Python gets INT32 result
```

Controller (`rtl/z1_controller.sv`) sits above the array. It does not multiply. It says *when* to clear, compute, write, and ReLU, and it counts cycles.

---

## Concept dictionary (using Z1 as the example)

Each entry: **simple**, then **technical**, then **where it lives in Z1**.

### CPU

**Simple.** A CPU is a general-purpose brain. It can run a spreadsheet, a website, or Python. It is flexible and relatively slow at giant piles of identical math.

**Technical.** A CPU is a latency-optimized uniprocessor (or small core complex) with a program counter, caches, and a rich instruction set. Matrix multiply is a loop of scalar or SIMD instructions.

**In Z1.** Your laptop CPU runs Python, Verilator, and NumPy. Z1 is not a CPU. Z1 cannot run Python.

### GPU

**Simple.** A GPU is a huge classroom of identical workers, originally for graphics, now also for AI. NVIDIA’s advantage is both the classroom *and* the software that assigns homework (CUDA).

**Technical.** A GPU is a throughput processor: thousands of threads, high-bandwidth DRAM, tensor cores, a full ISA, and a massive software stack.

**In Z1.** Z1 is not a GPU. It has 16 multipliers, three tiny on-chip memories, and three operations (MATMUL, ReLU, CLEAR). It has no graphics, no DRAM controller, no CUDA.

### AI accelerator

**Simple.** A specialist that only does the math AI needs, hoping to use less energy or fewer cycles than a general GPU for that one job.

**Technical.** A domain-specific architecture for GEMM, convolutions, and related operators, usually at reduced precision (INT8, FP8, etc.).

**In Z1.** v0.1 is a teaching-scale inference accelerator: INT8 GEMM + ReLU only.

### RTL

**Simple.** A written description of the chip’s digital wiring and registers, at the level of “this box stores a number and updates it when the clock ticks.”

**Technical.** Register Transfer Level: clocked state elements plus combinational next-state logic. This is the abstraction at which Z1 is designed.

**In Z1.** Everything under `rtl/*.sv`.

### SystemVerilog

**Simple.** The language used to *describe hardware*, not to write a normal app. Python says “do these steps.” SystemVerilog says “these wires and flip-flops exist.”

**Technical.** IEEE hardware description language. Z1 uses a synthesizable subset (modules, `always_ff`, generate loops). Packages were avoided so Yosys 0.33 can parse the design.

**In Z1.** `rtl/`, included by Verilator and Yosys.

### Clock cycle

**Simple.** The chip’s heartbeat. On each beat, registers may update. “11 cycles” means 11 heartbeats to finish one job.

**Technical.** One period of `clk`. Z1 samples control and updates PE accumulators on the rising edge. Busy-cycle counter `CYCLES` increments while the controller is not IDLE.

**In Z1.** Driven in `sim/z1_api.cpp` (`tick_once`). Counted in `z1_controller`.

### Processing element (PE)

**Simple.** One worker at one desk. Z1 has 16 desks in a 4×4 grid. Each desk owns one output number of a 4×4 tile.

**Technical.** `z1_processing_element`: INT8 inputs, INT32 accumulator register, enable, and clear.

**In Z1.** 16 instances inside `z1_matrix_array`. PE(i,j) computes C[i,j] for the current tile.

### MAC

**Simple.** Multiply two numbers, then add the product onto a running total. AI does this billions of times.

**Technical.** Multiply-accumulate: `acc_out = acc_in + (a * b)`. Z1: INT8 × INT8 → INT16 product, sign-extended, added into INT32.

**In Z1.** `rtl/z1_mac.sv`, combinational (no clock of its own). The PE registers the result.

### Matrix multiplication

**Simple.** Combining two tables of numbers into a third. Each output cell is “row of A dotted with column of B.”

**Technical.** For A[M,K] and B[K,N], `C[m,n] = Σ_k A[m,k] * B[k,n]`.

**In Z1.** Opcode MATMUL. See the 2×2 walkthrough below.

### INT8

**Simple.** A whole number stored in 8 bits, from −128 to +127. Smaller than the 32-bit floats laptops often use, so more numbers fit in the same memory.

**Technical.** Signed two’s-complement 8-bit activation/weight format. v0.1 does not implement floating point.

**In Z1.** SRAM A, SRAM B, and the MAC inputs.

### INT32 accumulation

**Simple.** The running total is kept in a much bigger box so many INT8 multiplies can be added without overflowing as quickly.

**Technical.** 32-bit signed accumulator. Worst-case `|127*127*32|` still fits. Host-side tiling of K beyond 32 adds INT32 partials in Python.

**In Z1.** PE register and SRAM C.

### SRAM

**Simple.** Fast memory on the chip, next to the workers, so they are not constantly walking to a warehouse (DRAM).

**Technical.** Static RAM model: combinational read, synchronous write, 256 entries per bank. This is a simulation convenience. A tapeout would use compiled foundry SRAM with registered reads.

**In Z1.** `rtl/z1_memory.sv`, three instances in `z1_top` (A, B, C).

### Memory banking

**Simple.** Four drawers instead of one. The 4×4 array needs four A values and four B values in the same heartbeat. One drawer could not serve them all at once.

**Technical.** Four independent single-port banks. A is banked by row `m % 4`. B and C are banked by column `n % 4`. Same bank address is presented to all four banks during compute.

**In Z1.** `z1_memory_4bank`. Mapping is documented in [SPECIFICATION.md](SPECIFICATION.md).

### Output-stationary architecture

**Simple.** Each answer stays on its worker’s desk until the whole sum is finished. We do not mail partial answers back to memory after every multiply.

**Technical.** Dataflow where C is stationary in the PE, A is broadcast along rows, B along columns, over K beats. Partial sums are not written to SRAM during the K loop.

**In Z1.** This is the v0.1 thesis. Measured: SRAM writes for MATMUL equal `M*N` result stores, not `M*N*K` partials.

### GEMM

**Simple.** The standard name for “multiply two matrices,” the workhorse of modern AI layers.

**Technical.** General Matrix Multiply. Z1 implements dense INT8 GEMM with INT32 output, no alpha/beta scaling in hardware.

**In Z1.** `Accelerator.matmul`.

### Tiling

**Simple.** If the table is bigger than the 4×4 classroom, cut it into 4×4 classroom-sized pieces and do them one after another.

**Technical.** Two levels: (1) controller tiles M and N by 4, looping K innermost; (2) Python tiles problems larger than 32 in `Accelerator._tiled_matmul`.

**In Z1.** Hardware: `tm`, `tn` in the controller. Software: 32×32×32 chunks.

### MMIO

**Simple.** Python talks to the chip by writing numbers into numbered mailboxes (addresses), like PO boxes.

**Technical.** Memory-mapped I/O. 16-bit address, 32-bit data. Regions: A `0x0000`, B `0x0400`, C `0x1000`, registers `0xF000`.

**In Z1.** Ports on `z1_top`; poked by `RTLBackend` and `sim/z1_api.cpp`.

### ReLU

**Simple.** If a number is negative, make it zero. If positive, keep it. A common AI “activation.”

**Technical.** `out = (in < 0) ? 0 : in`, implemented by testing the sign bit.

**In Z1.** `z1_activation`, opcode RELU over C. The toy MLP also calls this after adding bias in Python.

### Verilator

**Simple.** A translator that turns the chip description into a C++ program that behaves like the chip, clock tick by clock tick.

**Technical.** Open-source SystemVerilog simulator. `--cc --build` produces `Vz1_top` and, with `-shared`, `build/libz1sim.so`.

**In Z1.** `Makefile` targets `sim` and `lib`.

### Testbench

**Simple.** An automatic quizzer: send known problems, compare to the answer key, print PASS or FAIL.

**Technical.** `tb/z1_tb.cpp` drives the C API with identity, random GEMMs, and ReLU. `tests/*.py` drive the Python runtime vs NumPy.

**In Z1.** `make sim` and `make test`.

### NumPy reference model

**Simple.** Ordinary Python math we trust: `A.astype(int32) @ B.astype(int32)`. If Z1 disagrees, Z1 is wrong.

**Technical.** Bit-exact INT32 golden. Not a cycle model. Cycle goldens live in `predicted_matmul_metrics`.

**In Z1.** Tests and `benchmarks/run_bench.py`.

### Python runtime

**Simple.** The remote control: `import z1`. You do not wiggle individual wires.

**Technical.** `z1.Accelerator` plus RTL/functional backends. Not a compiler, not a driver in the OS sense, not CUDA.

**In Z1.** `python/z1/`.

### Yosys synthesis

**Simple.** A program that reads the chip description and lists the logic gates you would need. It does not fabricate silicon.

**Technical.** Open-source synthesis. `synth/synth.ys` maps to generic cells (`$_AND_`, `$_MUX_`, flip-flops) and keeps memories as `$mem_v2` macros (`memory -nomap`).

**In Z1.** `make synth` → `build/synth/z1_netlist.v` and `z1_stats.txt`. Last measured hierarchy: on the order of 17k generic cells, 16 PEs, 12 memory macros. That is **not** mm² and **not** a foundry standard-cell library.

### Gates / cells

**Simple.** The LEGO bricks of digital chips: AND, OR, multiplexers, flip-flops.

**Technical.** Yosys generic cell library after `techmap`. Area in a real chip depends on the PDK (SKY130, TSMC, etc.), which v0.1 does not target.

**In Z1.** Counted in `build/synth/z1_stats.txt` after `make synth`.

### GDSII

**Simple.** The drawing file a factory expects: shapes of metal and silicon.

**Technical.** Stream format for layout. Z1’s `build/gds/z1_v01.gds` is an **educational floorplan** of labeled rectangles (array, SRAMs, controller), not place-and-route, not DRC/LVS clean, not tapeout data.

**In Z1.** `tools/floorplan_gds.py`, `tools/gdsii_writer.py`.

### FPGA

**Simple.** A chip you can rewire after manufacturing, used to try a design on real hardware before paying for a custom chip.

**Technical.** Field-programmable gate array. v0.1 has a placeholder pin file (`fpga/z1.pcf`) and notes. No bitstream, no board bring-up.

**In Z1.** Not demonstrated.

### ASIC

**Simple.** A custom chip whose wiring is frozen at manufacturing. Faster and more efficient than an FPGA for the same design, much more expensive to invent.

**Technical.** Application-specific integrated circuit. Experimental ASICs often go through multi-project wafers (MPW).

**In Z1.** Roadmap item, not built.

### Foundry

**Simple.** The factory (TSMC, GlobalFoundries, SkyWater, …) that prints chips.

**Technical.** Fab partner plus PDK (process design kit): design rules, standard cells, SRAM compilers, extraction models.

**In Z1.** No foundry engagement. Open PDKs (SKY130) are the usual next research step, still unused here.

### Process node

**Simple.** A marketing/engineering name for how small the transistors are (e.g. “7 nm”). Smaller is usually denser and more expensive.

**Technical.** A full process technology, not a single number. Z1 v0.1 has **no** node. Yosys generic mapping is node-agnostic.

**In Z1.** Unspecified. Do not quote a nanometer.

### Compiler

**Simple.** Software that turns a program or a neural network into the exact instructions a chip understands.

**Technical.** For accelerators: graph lowering, scheduling, tiling, quantization. CUDA, XLA, TVM, and vendor stacks are this layer.

**In Z1.** There is no compiler. Python explicitly calls `matmul` and `relu`.

### Driver

**Simple.** The operating-system piece that lets software talk to a real PCIe/USB device.

**Technical.** Kernel driver + userspace user-mode driver. Z1 has a simulation poke API, not a Linux driver.

**In Z1.** Absent. Closest analog: `rtl_backend.py` + `z1_api.cpp`.

### DMA

**Simple.** A mover that copies big blocks of memory without Python writing one byte at a time.

**Technical.** Direct Memory Access engine. v0.1 host loads are MMIO byte/word pokes; **not** representative of PCIe bandwidth or energy.

**In Z1.** Absent. Listed as IMPORTANT for v0.2.

---

## File-by-file tour

For each file: simple first, then the nine questions.

Legend for **kind**: Hardware · Simulation · Software · Testing · Tooling · Docs · Build

---

### Repository root

#### `README.md`

1. **What.** The front door of the GitHub repo.  
2. **Why.** So a stranger (or you, in six months) can run v0.1.  
3. **Architecture part.** None; it points at the architecture.  
4. **Inputs.** A human reader.  
5. **Outputs.** How to `make sim/test/demo`.  
6. **Interacts with.** Everything, by reference.  
7. **If removed.** The project still builds; newcomers will not know how.  
8. **If modified.** Messaging and onboarding change, not silicon behavior.  
9. **Kind.** Docs.

#### `LICENSE`

1. **What.** Apache 2.0 legal text.  
2. **Why.** States how others may use the work.  
3. **Architecture part.** None.  
4–6. Legal file only.  
7. **If removed.** Unclear licensing.  
8. **If modified.** Changes rights, not circuits.  
9. **Kind.** Docs / legal.

#### `Makefile`

1. **What.** The recipe book: `make sim`, `make test`, `make demo`, `make synth`.  
2. **Why.** One command instead of remembering Verilator flags.  
3. **Architecture part.** None; it *builds* the architecture.  
4. **Inputs.** RTL, C++, Python.  
5. **Outputs.** `build/z1_tb`, `build/libz1sim.so`, test/demo runs.  
6. **Interacts with.** `rtl/`, `sim/`, `tb/`, `python/`, `synth/`, `tools/`.  
7. **If removed.** Experts could still invoke Verilator by hand; the project would be painful.  
8. **If modified.** Build flags, warning sets, output paths. Wrong flags can break CI.  
9. **Kind.** Build / tooling.

#### `requirements.txt`

1. **What.** Python package list: NumPy, pytest.  
2. **Why.** Reproducible software tests.  
3. **Architecture part.** None.  
4. **Inputs.** `pip`.  
5. **Outputs.** Installed libraries.  
6. **Interacts with.** `tests/`, `examples/`, `python/z1`.  
7. **If removed.** Manual installs.  
8. **If modified.** Dependency versions.  
9. **Kind.** Software / tooling.

#### `pytest.ini`

1. **What.** Tells pytest that Python code lives in `python/`.  
2. **Why.** `import z1` works during tests.  
3. **Architecture part.** None.  
4–5. Pytest config.  
6. **Interacts with.** `tests/`.  
7. **If removed.** Tests fail to import `z1` unless `PYTHONPATH` is set.  
8. **If modified.** Test discovery paths.  
9. **Kind.** Testing.

#### `.gitignore`

1. **What.** Files Git should not save (`build/`, caches).  
2. **Why.** Generated binaries are not source.  
3. **Architecture part.** None.  
7. **If removed.** Accidental commits of `libz1sim.so`.  
9. **Kind.** Tooling.

#### `.github/workflows/ci.yml`

1. **What.** Cloud recipe: install Verilator/Yosys, run sim, tests, demo, synth.  
2. **Why.** Catch breakage on every push.  
3. **Architecture part.** None.  
7. **If removed.** No automatic GitHub checks.  
9. **Kind.** Testing / tooling.

---

### Hardware — `rtl/`

This folder **is** the chip, as text.

#### `rtl/z1_params.vh`

1. **What.** A shared cheat sheet of sizes and addresses.  
2. **Why.** So every hardware file agrees that the array is 4×4, INT8, stride 32.  
3. **Architecture part.** Global constants (not a block on the diagram, but every block reads them).  
4. **Inputs.** Included by other `.sv` files.  
5. **Outputs.** Macros: `Z1_ARRAY`, opcodes, MMIO bases.  
6. **Interacts with.** All RTL; Python mirrors it in `python/z1/params.py`.  
7. **If removed.** RTL will not compile.  
8. **If modified.** Changing `Z1_ARRAY` to 8 without rewriting the controller, memory map, and Python constants will produce a broken chip. This is the “one knob that is not actually one knob.”  
9. **Kind.** Hardware (parameters).

#### `rtl/z1_mac.sv`

1. **What.** One multiply-and-add calculator. No memory. No clock.  
2. **Why.** The atomic math of inference.  
3. **Architecture part.** The arithmetic heart inside each PE.  
4. **Inputs.** Signed INT8 `a`, `b`; signed INT32 `acc_in`.  
5. **Outputs.** Signed INT32 `acc_out = acc_in + a*b`.  
6. **Interacts with.** Instantiated by `z1_processing_element`.  
7. **If removed.** No PE can compute; the array is empty.  
8. **If modified.** Switching to INT4 or FP16 starts here—and then everywhere that assumes INT8/INT32.  
9. **Kind.** Hardware.

#### `rtl/z1_processing_element.sv`

1. **What.** One worker: a MAC plus a locked drawer (the accumulator register).  
2. **Why.** Output-stationary dataflow *is* “the answer lives in this register until K is done.”  
3. **Architecture part.** One cell of the 4×4 array.  
4. **Inputs.** Clock, reset, enable, acc_clear, `a_in`, `b_in`.  
5. **Outputs.** Current `acc_out`.  
6. **Interacts with.** Contains `z1_mac`; 16 of these sit in `z1_matrix_array`.  
7. **If removed.** No on-array storage of partial sums; the thesis collapses.  
8. **If modified.** Adding a pipeline stage changes cycle counts; tests that check `predicted_matmul_metrics` would fail until updated.  
9. **Kind.** Hardware.

#### `rtl/z1_matrix_array.sv`

1. **What.** The classroom: 16 PEs wired so each row shares an A value and each column shares a B value.  
2. **Why.** One heartbeat can perform up to 16 MACs.  
3. **Architecture part.** Matrix processing array.  
4. **Inputs.** `a_vec[4]`, `b_vec[4]`, row/col masks, enable, clear.  
5. **Outputs.** 16 INT32 accumulators, flattened.  
6. **Interacts with.** Fed by controller from SRAM A/B; accumulators read during writeback.  
7. **If removed.** No parallel compute.  
8. **If modified.** Changing connectivity (e.g. true systolic neighbor forwarding) is a new architecture, not a tweak.  
9. **Kind.** Hardware.

#### `rtl/z1_memory.sv`

1. **What.** Fast on-chip notebooks: one bank, then a four-bank wrapper.  
2. **Why.** The array would stall if it could fetch only one byte per cycle.  
3. **Architecture part.** Local SRAM A/B/C (this file is the memory *circuit*; `z1_top` decides there are three of them).  
4. **Inputs.** Clock, write-enable, address, write data.  
5. **Outputs.** Read data (same cycle in this model).  
6. **Interacts with.** Three instantiations in `z1_top`.  
7. **If removed.** Nowhere to put A, B, or C.  
8. **If modified.** Registered reads would add latency; the controller FSM would need extra wait states. Documented as a tapeout requirement.  
9. **Kind.** Hardware.

#### `rtl/z1_activation.sv`

1. **What.** ReLU: negatives become zero.  
2. **Why.** So the chip does more than raw multiply—enough for a tiny MLP.  
3. **Architecture part.** Activation engine.  
4. **Inputs.** Signed INT32.  
5. **Outputs.** `max(in, 0)`.  
6. **Interacts with.** Four instances in the controller for four C banks.  
7. **If removed.** RELU opcode cannot work; GEMM still can.  
8. **If modified.** GELU/sigmoid would be new hardware, not a one-line change.  
9. **Kind.** Hardware.

#### `rtl/z1_controller.sv`

1. **What.** The conductor. It does not play notes; it cues the orchestra.  
2. **Why.** Someone must loop over tiles, K, and writeback rows.  
3. **Architecture part.** Control FSM + performance counters.  
4. **Inputs.** `start`, opcode, `dim_m/n/k`, SRAM read data, PE accumulators.  
5. **Outputs.** SRAM addresses/enables, PE enable/clear/masks, `busy`/`done`, cycle/MAC/read/write counts.  
6. **Interacts with.** All memories and the array, via `z1_top`.  
7. **If removed.** Hardware has no idea when to compute.  
8. **If modified.** Cycle formula `2 + tiles*(K+5)` would change; Python’s `predicted_matmul_metrics` must match or tests fail.  
9. **Kind.** Hardware.

FSM states: IDLE → PREP → (MATMUL: CLEAR_ACC → COMPUTE → WRITE)* → DONE, or RELU/CLEAR_MEM scans over C.

#### `rtl/z1_top.sv`

1. **What.** The whole chip in one box: mailboxes, three memories, array, controller.  
2. **Why.** Simulators and synthesis need a single top module.  
3. **Architecture part.** Chip boundary + MMIO + interconnect.  
4. **Inputs.** `clk`, `rst_n`, `host_we/re`, `host_addr`, `host_wdata`.  
5. **Outputs.** `host_rdata`, `busy`, `done`.  
6. **Interacts with.** Instantiates memory, array, controller; this is what Verilator compiles.  
7. **If removed.** Nothing to simulate.  
8. **If modified.** Address map changes would break `python/z1/params.py` and the C++ testbench together.  
9. **Kind.** Hardware.

---

### Simulation — `sim/` and `tb/`

#### `sim/z1_api.cpp`

1. **What.** A C++ remote control with buttons: init, write, read, wait.  
2. **Why.** Python cannot tick a Verilator model directly without a C API.  
3. **Architecture part.** Simulation of the host bus, not a block on silicon.  
4. **Inputs.** Address/data from Python or the testbench.  
5. **Outputs.** `host_rdata`, busy/done; internally toggles `clk`.  
6. **Interacts with.** Generated `Vz1_top`; loaded by `rtl_backend.py`; linked into `z1_tb`.  
7. **If removed.** No Python-RTL path and no C++ testbench.  
8. **If modified.** Timing of writes (currently two ticks per write) affects host overhead, not MATMUL busy counters.  
9. **Kind.** Simulation.

#### `tb/z1_tb.cpp`

1. **What.** The hardware quiz: identity matrix, random GEMMs, ReLU.  
2. **Why.** Prove RTL without involving Python.  
3. **Architecture part.** Outside the chip.  
4. **Inputs.** Hard-coded shapes and a tiny random generator.  
5. **Outputs.** PASS/FAIL on stdout; process exit code.  
6. **Interacts with.** `z1_api.cpp` only.  
7. **If removed.** `make sim` has no checker.  
8. **If modified.** Stronger tests (more shapes, overflow cases) improve confidence; they do not change the chip.  
9. **Kind.** Testing.

---

### Software — `python/z1/`

#### `python/z1/__init__.py`

1. **What.** Makes `import z1` work and lists the public names.  
2. **Why.** Package entry point.  
3. **Architecture part.** Software façade.  
7. **If removed.** `import z1` breaks.  
9. **Kind.** Software.

#### `python/z1/params.py`

1. **What.** Python copy of `z1_params.vh` (addresses, stride 32, opcodes).  
2. **Why.** Software must mail letters to the same PO boxes as hardware.  
3. **Architecture part.** MMIO map, duplicated in software.  
7. **If removed.** RTL backend cannot address the chip.  
8. **If modified without RTL.** Silent corruption. These two files must stay twins.  
9. **Kind.** Software (must match hardware).

#### `python/z1/accelerator.py`

1. **What.** The object you actually use: `z = z1.Accelerator(); z.matmul(A,B)`.  
2. **Why.** Hide MMIO, packing, and backend choice.  
3. **Architecture part.** Software interface to the whole accelerator.  
4. **Inputs.** NumPy INT8/INT32 arrays.  
5. **Outputs.** INT32 results + `last_metrics`.  
6. **Interacts with.** `rtl_backend` or `functional`; `nn.py` calls it.  
7. **If removed.** No supported user API.  
8. **If modified.** API shape for every demo and test. Host tiling lives here (`_tiled_matmul`).  
9. **Kind.** Software (runtime).

#### `python/z1/rtl_backend.py`

1. **What.** Loads `libz1sim.so` and pokes MMIO for every matrix element.  
2. **Why.** This is “Python talking to the simulated architecture.”  
3. **Architecture part.** Host side of MMIO.  
4. **Inputs.** Matrices; opcodes.  
5. **Outputs.** Results read from SRAM C; hardware counters.  
6. **Interacts with.** `sim/z1_api.cpp`.  
7. **If removed.** Runtime falls back to the functional model; you would no longer be exercising RTL from Python.  
8. **If modified.** Byte packing bugs show up as GEMM mismatches.  
9. **Kind.** Software + simulation glue.

#### `python/z1/functional.py`

1. **What.** A Python fake of the chip: NumPy does the math; a formula pretends the cycle counts.  
2. **Why.** Fast tests when Verilator is missing; a second model of counters.  
3. **Architecture part.** Behavioral twin, not silicon.  
4–5. Same load/matmul/relu API.  
6. **Interacts with.** `metrics.predicted_matmul_metrics`.  
7. **If removed.** No fallback; CI still has RTL if Verilator is installed.  
8. **If modified independently of RTL.** Tests that compare RTL cycles to the predictor will fail—that is a feature.  
9. **Kind.** Software (model).

#### `python/z1/metrics.py`

1. **What.** Definitions of utilization and the cycle formula.  
2. **Why.** So “100% utilization” has a precise meaning.  
3. **Architecture part.** Observation, not datapath.  
4. **Inputs.** Counter fields.  
5. **Outputs.** `array_utilization`, `ops_per_cycle`, formatted text.  
7. **If removed.** Demos cannot print a report card; RTL still counts.  
8. **If modified.** You can lie with statistics (e.g. hiding writeback in the denominator). The current split is honest: array util = compute phase only; busy util includes overhead.  
9. **Kind.** Software.

#### `python/z1/quantize.py`

1. **What.** Turns ordinary fractions into INT8 and back.  
2. **Why.** The chip only speaks INT8/INT32. Real models start as floats.  
3. **Architecture part.** Host quantization (not in the RTL).  
4. **Inputs.** Float tensors, scales.  
5. **Outputs.** INT8 tensors, INT32 biases, requantized INT8.  
7. **If removed.** The toy MLP cannot be prepared for Z1. GEMM tests still work (they already use INT8).  
8. **If modified.** Accuracy of the demo network, not GEMM bit-exactness.  
9. **Kind.** Software.

#### `python/z1/nn.py`

1. **What.** A baby neural network: one Linear layer type, training in NumPy, inference GEMMs on Z1.  
2. **Why.** Prove the array is useful for more than a homework multiply.  
3. **Architecture part.** Software graph; hardware still only sees matmul/relu.  
4. **Inputs.** Float weights/data; `Accelerator`.  
5. **Outputs.** INT8 logits / predicted class.  
6. **Interacts with.** `quantize.py`, `accelerator.py`. Bias add and requant happen **in Python**, not on the array.  
7. **If removed.** No MLP demo; GEMM IP remains.  
8. **If modified.** You can add layers in software without changing RTL—until you need operators Z1 does not have.  
9. **Kind.** Software.

---

### Testing and examples

#### `tests/test_matmul.py`

1. **What.** Quizzes: known 4×4, random shapes, ReLU, cycle formula vs RTL, host tiling >32.  
2. **Why.** Regression net so future edits cannot silently break math.  
7. **If removed.** Confidence collapses; the chip might still be correct.  
9. **Kind.** Testing.

#### `tests/test_nn.py`

1. **What.** Quizzes the toy MLP: quantized accuracy vs chance, plus a NumPy INT reference.  
2. **Why.** The neural-net path is easy to break with bad scales.  
9. **Kind.** Testing.

#### `examples/hello_z1.py`

1. **What.** The first thing a human should run: A×I and ReLU.  
2. **Why.** A 30-second “it lives” moment.  
9. **Kind.** Software (demo).

#### `examples/infer_mlp.py`

1. **What.** Train 16→8→4, run four template pictures on Z1.  
2. **Why.** The v0.1 AI demonstration.  
5. **Outputs.** Accuracy, per-template PASS/FAIL, last GEMM metrics.  
8. **If modified.** A harder dataset may fail without any RTL bug—quantization and model size are the limit.  
9. **Kind.** Software (demo).

#### `benchmarks/run_bench.py`

1. **What.** Prints the utilization table for several GEMM shapes.  
2. **Why.** Reproducible numbers for this document and for the PR.  
5. **Outputs.** stdout + `build/benchmarks.json`.  
8. **If modified.** New shapes are fine; changing the util formula would be a documentation event.  
9. **Kind.** Testing / measurement.

---

### Synthesis, layout, FPGA placeholders

#### `synth/synth.ys`

1. **What.** Yosys script: read RTL, synthesize, write netlist and stats.  
2. **Why.** Evidence the RTL is synthesizable, not just simulatable.  
5. **Outputs.** `build/synth/z1_netlist.v`, `.json`, `z1_stats.txt`.  
7. **If removed.** No `make synth`.  
9. **Kind.** Tooling.

#### `tools/gdsii_writer.py`

1. **What.** A tiny writer that can emit GDSII rectangles and labels.  
2. **Why.** So we can produce a `.gds` file without a commercial layout tool.  
9. **Kind.** Tooling (not a PDK flow).

#### `tools/floorplan_gds.py`

1. **What.** Draws a cartoon die: SRAM A/B, 4×4 PEs, SRAM C, controller, ReLU.  
2. **Why.** Stage-13-style artifact: “a layout file exists.”  
5. **Outputs.** `build/gds/z1_v01.gds`, SVG.  
8. **If modified.** Pictures change. Silicon does not.  
9. **Kind.** Tooling / educational physical design.

#### `docs/z1_floorplan.svg`

1. **What.** Checked-in picture of that cartoon die.  
2. **Why.** GitHub can show it without running Python.  
9. **Kind.** Docs.

#### `fpga/z1.pcf`

1. **What.** Placeholder pin names for a Lattice iCE40-style flow.  
2. **Why.** Marks the FPGA door without pretending we walked through it.  
7. **If removed.** Only the placeholder is gone.  
8. **If modified.** Still not a bitstream until nextpnr and a board exist.  
9. **Kind.** Tooling (incomplete FPGA path).

---

### Other docs (already in the repo)

| File | Kind | One-line role |
|------|------|----------------|
| `docs/SPECIFICATION.md` | Docs | Normative v0.1 spec |
| `docs/ARCHITECTURE.md` | Docs | Why output-stationary |
| `docs/BENCHMARKS.md` | Docs | How to interpret counters |
| `docs/LIMITATIONS.md` | Docs | Honest non-goals |
| `docs/ROADMAP.md` | Docs | What “next” means |
| `docs/FOUNDER_GUIDE.md` | Docs | This file |

Removing them does not change the chip. Removing them does change whether you can explain the chip.

---

## One matrix multiply, beginning to end

Example (exactly the one in `hello_z1.py` style):

```
A = [[1, 2],     B = [[5, 6],     C = A @ B = [[19, 22],
     [3, 4]]          [7, 8]]                   [43, 50]]
```

School arithmetic:

```
C00 = 1*5 + 2*7 =  5 + 14 = 19
C01 = 1*6 + 2*8 =  6 + 16 = 22
C10 = 3*5 + 4*7 = 15 + 28 = 43
C11 = 3*6 + 4*8 = 18 + 32 = 50
```

Z1 must get the same four numbers. Dimensions: **M=2, N=2, K=2**. The classroom is 4×4, so two rows and two columns of PEs are **asleep** (masks).

### Phase 0 — Python (not on the clock yet)

1. You call `z.matmul(A, B)`.
2. Runtime checks shapes, then `load_a` / `load_b`.
3. Each INT8 is written through MMIO. This takes many simulator ticks, **not** included in the hardware `CYCLES` counter.

**Where bytes land (stride 32)**

| Value | Meaning | Address idea |
|-------|---------|----------------|
| 1 | A[0,0] | A-region, index `0*32+0` |
| 2 | A[0,1] | `0*32+1` |
| 3 | A[1,0] | `1*32+0` |
| 4 | A[1,1] | `1*32+1` |
| 5 | B[0,0] | B-region, stored as `mem[n=0,k=0]` |
| 7 | B[1,0] | `mem[n=0,k=1]` |
| 6 | B[0,1] | `mem[n=1,k=0]` |
| 8 | B[1,1] | `mem[n=1,k=1]` |

Then Python writes `DIM_M=2`, `DIM_N=2`, `DIM_K=2`, and `CTRL = MATMUL | START`.

### Phase 1 — Hardware busy cycles

Formula: `cycles = 2 + ceil(M/4)*ceil(N/4)*(K+5) = 2 + 1*(2+5) = 9`.

Only **one** 4×4 tile `(tm=0, tn=0)`. Valid PEs: (0,0), (0,1), (1,0), (1,1).

```
        col0    col1    col2    col3
row0   PE00    PE01     off     off
row1   PE10    PE11     off     off
row2    off     off     off     off
row3    off     off     off     off
```

| Busy cycle | State | What happens | Accumulators after the edge |
|------------|--------|----------------|------------------------------|
| 1 | PREP | Decode opcode MATMUL. Set tile indices to 0. | Unchanged (will be cleared next) |
| 2 | CLEAR_ACC | `acc_clear=1`. All 16 PE drawers emptied. | All 0 |
| 3 | COMPUTE, k=0 | SRAM A supplies `[1, 3, x, x]`. SRAM B supplies `[5, 6, x, x]`. Four MACs fire. | PE00=1×5=**5**, PE01=1×6=**6**, PE10=3×5=**15**, PE11=3×6=**18** |
| 4 | COMPUTE, k=1 | A column k=1: `[2, 4, x, x]`. B row k=1: `[7, 8, x, x]`. Add onto the same drawers. **No SRAM write of partials.** | PE00=5+2×7=**19**, PE01=6+2×8=**22**, PE10=15+4×7=**43**, PE11=18+4×8=**50** |
| 5 | WRITE row 0 | Copy PE00, PE01 (and masked PE02/03) into SRAM C row 0. | C[0,0]=19, C[0,1]=22 |
| 6 | WRITE row 1 | Copy PE10, PE11 into SRAM C row 1. | C[1,0]=43, C[1,1]=50 |
| 7 | WRITE row 2 | Row index 2 ≥ M=2 → masks off. Dummy cycle required by the simple 4-row writeback. | Unchanged |
| 8 | WRITE row 3 | Same, masked. | Unchanged |
| 9 | DONE | `done=1`. Next cycle returns to IDLE. | Unchanged |

**Picture of cycle 3 (k = 0)**

```
         B 5        B 6
          │          │
A 1 ───► PE00=5     PE01=6
A 3 ───► PE10=15    PE11=18
```

**Picture of cycle 4 (k = 1)** — answers stay on the desks

```
         B 7        B 8
          │          │
A 2 ───► PE00=19    PE01=22
A 4 ───► PE10=43    PE11=50
```

That is output-stationary: **19, 22, 43, 50 never left the PEs until writeback.**

### Phase 2 — Python reads C

MMIO reads of SRAM C, reconstructed as a 2×2 INT32 NumPy array. Compare to `A.astype(int32) @ B.astype(int32)`. Match → PASS.

### What the counters should say for this op

| Counter | Value | Why |
|---------|-------|-----|
| cycles | 9 | Table above |
| compute_cycles | 2 | Two k beats |
| macs | 8 | 4 valid PEs × 2 k |
| array utilization | 8 / (16×2) = **50%** | Half the classroom empty because 2×2 < 4×4 |
| SRAM reads (controller) | 8 | 2 valid A + 2 valid B, each k |
| SRAM writes | 4 | Four C results (masked writeback rows write 0) |

A **4×4×4** problem fills the classroom: 100% compute-phase utilization, 11 cycles, 64 MACs. That is the number `make sim` prints (`matmul 4x4x4 cycles=11 macs=64`).

---

## Current benchmark results — what they mean

These numbers were produced by `benchmarks/run_bench.py` on the **Verilator RTL** backend. They are architectural counters inside the simulated controller, not lab oscilloscope measurements.

| Shape M×N×K | Cycles | MACs | Array util (compute phase) | Ops/cycle (all busy cycles) | NumPy match |
|-------------|--------|------|----------------------------|-----------------------------|-------------|
| 4×4×4 | 11 | 64 | 100% | 11.6 | PASS |
| 8×8×8 | 54 | 512 | 100% | 19.0 | PASS |
| 16×16×16 | 338 | 4096 | 100% | 24.2 | PASS |
| 32×32×32 | 2370 | 32768 | 100% | 27.7 | PASS |
| 5×7×13 | 74 | 455 | 54.7% | 12.3 | PASS |
| 16×4×32 | 150 | 2048 | 100% | 27.3 | PASS |

Peak if every PE MAC’d every busy cycle: **16 MACs/cycle = 32 ops/cycle**. The 32×32×32 row reaches **27.7 ops/cycle** because writeback and tile-clear still cost 5 cycles per tile.

Toy MLP (`examples/infer_mlp.py`, RTL backend): 16→8 ReLU → 4, synthetic 4×4 patterns, **100% training-set accuracy**, **4/4 templates correct**. Last layer GEMM was 4×1×8: 25% array utilization (only 4 of 16 PEs used—the class dimension is 4, the batch is 1).

Yosys (generic cells, memories as macros): on the order of **17k cells**, **16 PEs**, **12 `$mem_v2` macros**. No clock frequency was timed.

### What these results **do** prove

- The RTL implements INT8 GEMM with INT32 accumulation **bit-exactly** vs NumPy for the tested shapes, including ragged sizes (5×7×13).
- The controller’s cycle/MAC/read/write counters **match** the published FSM formula.
- On **tile-aligned** GEMMs, every PE that should work **does** work during COMPUTE (100% compute-phase array utilization).
- Partial sums are **not** written to SRAM each k (writes scale with `M*N`, not `M*N*K`).
- A quantized two-layer MLP **can** be executed as a sequence of Z1 MATMULs plus Z1 ReLU, with host bias/requant.
- The RTL is **synthesizable** to a generic netlist.

### What these results **do not** prove

- Any speedup versus a CPU, GPU, TPU, or edge NPU.
- Any watt, nanosecond, or dollar figure.
- Any advantage at 7 nm, 5 nm, or any other node.
- That host MMIO loading is efficient (it is not; it is byte pokes).
- That utilization stays high on real layers (batch 1, small N, as in the MLP’s last layer, drops utilization).
- Correctness for every possible 32×32×32 pattern (tests are extensive, not exhaustive formal proof).
- That the educational GDS could be manufactured.
- That customers can deploy models (no ONNX, no PyTorch plugin, no compiler).

Do not say “we are faster than NVIDIA” from this table. The table does not contain NVIDIA.

---

## Why Z1 Is Not Yet An NVIDIA Competitor

NVIDIA sells a **platform**: silicon + packaging + boards + drivers + CUDA + cuDNN + TensorRT + a decade of models and developers.

Z1 v0.1 is a **16-multiplier classroom in a simulator**.

| Axis | NVIDIA (typical data-center GPU) | Z1 v0.1 (measured or observed) |
|------|----------------------------------|--------------------------------|
| Physical device | Shipped silicon | None |
| Arithmetic units | Tens of thousands of tensor-core lanes | **16** MACs |
| Memory | HBM stacks, tens of GB, TB/s class | **~2 KB INT8 + 4 KB INT32** on-chip models |
| Clock | Measured GHz on silicon | **Not timed** (cycle counts only) |
| Datatypes | FP32/16/BF16/FP8/INT8/… | INT8 in, INT32 out |
| Operators | GEMM, conv, attention, … | MATMUL, ReLU, CLEAR |
| Host interface | PCIe / NVLink + DMA | Python MMIO pokes |
| Software | CUDA ecosystem | `import z1` + two examples |
| Verification | Industrial (years, formal, silicon) | Directed tests + pytest |
| Manufacturing | Foundry 4N-class (etc.) | Yosys generic + cartoon GDS |

The **architectural idea** (keep C on-array, bank SRAM to feed a mesh) is real and is the same family of ideas used in systolic arrays and TPUs. Having the idea in a 4×4 Verilator model is the first homework assignment of a semiconductor company, not the product.

Competing with NVIDIA would additionally require, at minimum: a reason this dataflow wins on a marketable workload (power, latency, cost, or privacy/edge constraints), a path to silicon, and a software stack people will actually use. v0.1 provides evidence only for: *we can specify, build, simulate, test, and measure a tiny accelerator.*

That evidence is valuable. It is not a competitive benchmark.

---

## What We Need To Build Next

Ranked for a founder deciding where engineering time goes. No new performance claims.

### CRITICAL

These block any honest statement beyond “toy simulator works.”

1. **Treat verification as a product.** More random GEMMs, overflow corners, back-to-back opcodes, reset-during-busy, and a coverage plan. A hardware bug after tapeout is existential; v0.1 tests are a start, not a sign-off.
2. **Make the memory model manufacturable.** Combinational SRAM reads are a simulation shortcut. Registered compiled SRAM (and the extra controller cycle) must be designed before FPGA or ASIC.
3. **Stop loading tensors with Python byte pokes.** Without DMA (or at least burst MMIO / SRAM DMA), every efficiency thesis is incomplete: we only measured the array, not the system.
4. **Decide the first real operator set.** Real inference needs at least bias, requantize, and either conv or a well-defined im2col path, plus softmax/normalization strategy (hardware vs CPU). Today those live in Python or not at all.
5. **Keep software and hardware twins explicit.** `z1_params.vh` and `params.py` duplicating the map is already a footgun. A single source of truth matters before the design grows.

### IMPORTANT

These turn v0.1 into v0.2 / a demo people can touch.

6. **Parameterize the array (8×8 / 16×16)** once verification and memory latency are honest—otherwise you scale a prototype bug.
7. **FPGA bring-up** on a real board (even a small Lattice/Xilinx part) with a UART/SPI/PCIe-lite so the demo is electrons, not only Verilator.
8. **Hardware bias-add + requantize** so a Linear layer is one launch, not matmul + Python + relu.
9. **Quantization that matches industry practice** (per-channel weights, zero-points) if you want models other than the toy MLP.
10. **OpenLane/OpenROAD + an open PDK (SKY130)** for a *real* (still tiny) GDS with DRC/LVS—not the educational floorplan.
11. **ONNX or a tiny graph runner** for GEMM+ReLU nets so “software stack” is more than two scripts.

### LATER

These are company-scale, not v0.1 patches.

12. FP16/BF16/FP8/INT4 as a roadmap, after INT8 system completeness.
13. Multi-core, DRAM, NoC, sparsity, attention units.
14. Linux driver, compiler/scheduler, PyTorch/TF plugins.
15. Experimental MPW ASIC, packaging, production test, sales.
16. Anything that assumes a named process node or a NVIDIA-shaped TAM.

### What not to do next

- Do not quote Yosys cell counts as die size.
- Do not grow the array before the testbench is stronger.
- Do not promise CUDA compatibility.
- Do not start a foundry conversation with the educational GDS file.

---

## How you should talk about v0.1

**Accurate:**  
“We designed a 4×4 INT8 output-stationary accelerator in RTL, simulated it cycle-accurately, matched NumPy, ran a tiny quantized MLP, and synthesized a generic netlist.”

**Too far:**  
“We built an AI chip.” / “We compete with NVIDIA.” / “We have GDS ready for tapeout.” / “100% utilization means we are efficient in watts.”

If an engineer joins tomorrow, give them this guide, then `make sim test demo bench`. If those four commands pass, they are looking at the same machine this document describes.
