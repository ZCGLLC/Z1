# Z1 v0.1 — INT8 AI Inference Accelerator
#
# Quick start:
#   make sim          # build Verilator model + run RTL testbench
#   make test         # Python tests (functional + RTL if built)
#   make demo         # matrix multiply + tiny neural-network inference
#   make synth        # Yosys synthesis
#   make gds          # educational GDSII floorplan

.PHONY: all sim lib test test-rtl test-py demo bench synth gds clean

ROOT       := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD      := $(ROOT)/build
OBJ_TB     := $(BUILD)/obj_tb
OBJ_LIB    := $(BUILD)/obj_lib
LIB        := $(BUILD)/libz1sim.so
TB         := $(BUILD)/z1_tb
RTL_SRCS   := $(ROOT)/rtl/z1_mac.sv $(ROOT)/rtl/z1_processing_element.sv \
              $(ROOT)/rtl/z1_activation.sv $(ROOT)/rtl/z1_memory.sv \
              $(ROOT)/rtl/z1_matrix_array.sv $(ROOT)/rtl/z1_controller.sv \
              $(ROOT)/rtl/z1_top.sv
PY         := python3
export PYTHONPATH := $(ROOT)/python:$(PYTHONPATH)

VERILATOR_COMMON := --cc --build -j 0 --top-module z1_top \
	-Wall -Wno-fatal -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-DECLFILENAME -Wno-WIDTHEXPAND \
	-I$(ROOT)/rtl -CFLAGS "-O2 -fPIC -std=c++17"

all: sim test demo

$(TB): $(RTL_SRCS) $(ROOT)/rtl/z1_params.vh $(ROOT)/sim/z1_api.cpp $(ROOT)/tb/z1_tb.cpp
	mkdir -p $(BUILD)
	verilator $(VERILATOR_COMMON) --Mdir $(OBJ_TB) \
		--exe $(ROOT)/sim/z1_api.cpp $(ROOT)/tb/z1_tb.cpp \
		-o $(TB) $(RTL_SRCS)

$(LIB): $(RTL_SRCS) $(ROOT)/rtl/z1_params.vh $(ROOT)/sim/z1_api.cpp
	mkdir -p $(BUILD)
	verilator $(VERILATOR_COMMON) --Mdir $(OBJ_LIB) \
		--exe $(ROOT)/sim/z1_api.cpp \
		-LDFLAGS "-shared" -o $(LIB) $(RTL_SRCS)

lib: $(LIB)

sim: $(TB)
	$(TB)

test-rtl: sim

test-py: $(LIB)
	$(PY) -m pytest -q tests

test: $(LIB) $(TB)
	$(TB)
	$(PY) -m pytest -q tests

demo: $(LIB)
	$(PY) $(ROOT)/examples/hello_z1.py
	$(PY) $(ROOT)/examples/infer_mlp.py

bench: $(LIB)
	$(PY) $(ROOT)/benchmarks/run_bench.py

synth: $(RTL_SRCS)
	mkdir -p $(BUILD)/synth
	cd $(ROOT) && yosys -s synth/synth.ys

gds: synth
	$(PY) $(ROOT)/tools/floorplan_gds.py

clean:
	rm -rf $(BUILD) python/z1/__pycache__ tests/__pycache__ .pytest_cache
