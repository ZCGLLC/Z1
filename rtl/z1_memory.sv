`include "z1_params.vh"

/* verilator lint_off DECLFILENAME */

// Single-port SRAM bank with combinational read (prototype model).
// Synthesis infers this as a memory array; FPGA flows should retarget
// to block RAM with a registered read if desired.
module z1_sram_bank #(
    parameter int DW    = 8,
    parameter int DEPTH = `Z1_BANK_D,
    parameter int AW    = `Z1_BANK_AW
) (
    input  logic            clk,
    input  logic            we,
    input  logic [AW-1:0]   addr,
    input  logic [DW-1:0]   wdata,
    output logic [DW-1:0]   rdata
);
    logic [DW-1:0] mem [0:DEPTH-1];

    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1)
            mem[i] = '0;
    end

    assign rdata = mem[addr];

    always_ff @(posedge clk) begin
        if (we)
            mem[addr] <= wdata;
    end
endmodule

// Four-bank SRAM. Ports are flattened 1-D buses so Yosys 0.33 can parse them.
module z1_memory_4bank #(
    parameter int DW    = 8,
    parameter int DEPTH = `Z1_BANK_D
) (
    input  logic                     clk,
    input  logic [`Z1_BANKS-1:0]     we,
    input  logic [`Z1_BANKS*8-1:0]   addr,
    input  logic [`Z1_BANKS*DW-1:0]  wdata,
    output logic [`Z1_BANKS*DW-1:0]  rdata
);
    genvar g;
    generate
        for (g = 0; g < `Z1_BANKS; g = g + 1) begin : banks
            z1_sram_bank #(
                .DW   (DW),
                .DEPTH(DEPTH)
            ) u_bank (
                .clk  (clk),
                .we   (we[g]),
                .addr (addr[g*8 +: 8]),
                .wdata(wdata[g*DW +: DW]),
                .rdata(rdata[g*DW +: DW])
            );
        end
    endgenerate
endmodule
/* verilator lint_on DECLFILENAME */
