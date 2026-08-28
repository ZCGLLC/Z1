`ifndef Z1_PARAMS_VH
`define Z1_PARAMS_VH

// Z1 v0.1 architecture parameters
`define Z1_ARRAY       4
`define Z1_DW          8
`define Z1_ACCW        32
`define Z1_BANKS       4
`define Z1_BANK_D      256
`define Z1_BANK_AW     8
`define Z1_STRIDE      32
`define Z1_MAX_DIM     32
`define Z1_N_TILES_MAX 8

// Opcodes
`define Z1_OP_NOP    4'd0
`define Z1_OP_MATMUL 4'd1
`define Z1_OP_RELU   4'd2
`define Z1_OP_CLEAR  4'd3

// MMIO map (16-bit byte addresses)
`define Z1_A_BASE    16'h0000
`define Z1_B_BASE    16'h0400
`define Z1_C_BASE    16'h1000
`define Z1_REG_BASE  16'hF000

`define Z1_REG_CTRL     8'h00
`define Z1_REG_STATUS   8'h04
`define Z1_REG_DIM_M    8'h08
`define Z1_REG_DIM_N    8'h0C
`define Z1_REG_DIM_K    8'h10
`define Z1_REG_CYCLES   8'h14
`define Z1_REG_MACS     8'h18
`define Z1_REG_MEM_RD   8'h1C
`define Z1_REG_MEM_WR   8'h20
`define Z1_REG_COMP_CYC 8'h24
`define Z1_REG_BUSY_CYC 8'h28

`endif
