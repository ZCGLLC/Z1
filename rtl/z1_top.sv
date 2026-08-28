`include "z1_params.vh"

// Z1 v0.1 top-level: host MMIO + local SRAM + 4x4 MAC array + controller.
//
// Address map (16-bit):
//   0x0000-0x03FF  A SRAM  (INT8, 32-stride layout, 1024 bytes)
//   0x0400-0x07FF  B SRAM  (INT8, 32-stride layout, 1024 bytes)
//   0x1000-0x1FFC  C SRAM  (INT32 words, 32-stride layout, 1024 words)
//   0xF000+        Control / status / performance counters
module z1_top (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        host_we,
    input  logic        host_re,
    input  logic [15:0] host_addr,
    input  logic [31:0] host_wdata,
    output logic [31:0] host_rdata,
    output logic        busy,
    output logic        done
);
    logic [7:0]  dim_m, dim_n, dim_k;
    logic [3:0]  opcode;
    logic        start_pulse;
    logic        start_q;

    logic [31:0] cycle_cnt, mac_cnt, mem_rd_cnt, mem_wr_cnt, compute_cyc_cnt;

    logic [`Z1_BANKS-1:0]              ctrl_a_we, host_a_we, a_we;
    logic [`Z1_BANKS-1:0]              ctrl_b_we, host_b_we, b_we;
    logic [`Z1_BANKS-1:0]              ctrl_c_we, host_c_we, c_we;
    logic [`Z1_BANKS*8-1:0]            ctrl_a_addr, ctrl_b_addr, ctrl_c_addr;
    logic [`Z1_BANKS*8-1:0]            host_a_addr, host_b_addr, host_c_addr;
    logic [`Z1_BANKS*8-1:0]            a_addr, b_addr, c_addr;
    logic [`Z1_BANKS*`Z1_DW-1:0]       ctrl_a_wdata, a_wdata, a_rdata;
    logic [`Z1_BANKS*`Z1_DW-1:0]       ctrl_b_wdata, b_wdata, b_rdata;
    logic [`Z1_BANKS*`Z1_ACCW-1:0]     ctrl_c_wdata, c_wdata, c_rdata;
    logic [`Z1_BANKS*`Z1_DW-1:0]       host_a_wdata, host_b_wdata;
    logic [`Z1_BANKS*`Z1_ACCW-1:0]     host_c_wdata;

    logic                              pe_enable, acc_clear;
    logic [`Z1_ARRAY-1:0]              row_mask, col_mask;
    logic signed [`Z1_ARRAY*`Z1_DW-1:0] a_vec, b_vec;
    logic signed [`Z1_ARRAY*`Z1_ARRAY*`Z1_ACCW-1:0] acc;

    // Host linear index -> banked 32-stride address
    // A[m,k] / B stored as idx = m*32+k  (A)  or  n*32+k with bank=n%4 (B)
    wire [9:0]  a_idx     = host_addr[9:0];
    wire [4:0]  a_m       = a_idx[9:5];
    wire [4:0]  a_k       = a_idx[4:0];
    wire [1:0]  a_bank    = a_m[1:0];
    wire [7:0]  a_baddr   = {a_m[4:2], a_k};

    wire [9:0]  b_idx     = host_addr[9:0];
    wire [4:0]  b_n       = b_idx[9:5];
    wire [4:0]  b_k       = b_idx[4:0];
    wire [1:0]  b_bank    = b_n[1:0];
    wire [7:0]  b_baddr   = {b_n[4:2], b_k};

    wire [9:0]  c_idx     = host_addr[11:2]; // word index 0..1023
    wire [4:0]  c_m       = c_idx[9:5];
    wire [4:0]  c_n       = c_idx[4:0];
    wire [1:0]  c_bank    = c_n[1:0];
    wire [7:0]  c_baddr   = {c_m, c_n[4:2]};

    wire host_sel_a   = (host_addr[15:10] == 6'h00);           // 0x0000-0x03FF
    wire host_sel_b   = (host_addr[15:10] == 6'h01);           // 0x0400-0x07FF
    wire host_sel_c   = (host_addr[15:12] == 4'h1);            // 0x1000-0x1FFF
    wire host_sel_reg = (host_addr[15:8]  == 8'hF0);           // 0xF000-0xF0FF

    always_comb begin
        host_a_we    = '0;
        host_b_we    = '0;
        host_c_we    = '0;
        host_a_addr  = '0;
        host_b_addr  = '0;
        host_c_addr  = '0;
        host_a_wdata = '0;
        host_b_wdata = '0;
        host_c_wdata = '0;
        for (int bi = 0; bi < `Z1_BANKS; bi = bi + 1) begin
            host_a_addr[bi*8 +: 8] = a_baddr;
            host_b_addr[bi*8 +: 8] = b_baddr;
            host_c_addr[bi*8 +: 8] = c_baddr;
        end
        if (host_we && !busy && host_sel_a) begin
            host_a_we[a_bank] = 1'b1;
            host_a_wdata[a_bank*`Z1_DW +: `Z1_DW] = host_wdata[7:0];
        end
        if (host_we && !busy && host_sel_b) begin
            host_b_we[b_bank] = 1'b1;
            host_b_wdata[b_bank*`Z1_DW +: `Z1_DW] = host_wdata[7:0];
        end
        if (host_we && !busy && host_sel_c) begin
            host_c_we[c_bank] = 1'b1;
            host_c_wdata[c_bank*`Z1_ACCW +: `Z1_ACCW] = host_wdata;
        end
    end

    assign a_we    = busy ? ctrl_a_we    : host_a_we;
    assign b_we    = busy ? ctrl_b_we    : host_b_we;
    assign c_we    = busy ? ctrl_c_we    : host_c_we;
    assign a_addr  = busy ? ctrl_a_addr  : host_a_addr;
    assign b_addr  = busy ? ctrl_b_addr  : host_b_addr;
    assign c_addr  = busy ? ctrl_c_addr  : host_c_addr;
    assign a_wdata = busy ? ctrl_a_wdata : host_a_wdata;
    assign b_wdata = busy ? ctrl_b_wdata : host_b_wdata;
    assign c_wdata = busy ? ctrl_c_wdata : host_c_wdata;

    z1_memory_4bank #(.DW(`Z1_DW),    .DEPTH(`Z1_BANK_D)) u_mem_a (
        .clk(clk), .we(a_we), .addr(a_addr), .wdata(a_wdata), .rdata(a_rdata)
    );
    z1_memory_4bank #(.DW(`Z1_DW),    .DEPTH(`Z1_BANK_D)) u_mem_b (
        .clk(clk), .we(b_we), .addr(b_addr), .wdata(b_wdata), .rdata(b_rdata)
    );
    z1_memory_4bank #(.DW(`Z1_ACCW),  .DEPTH(`Z1_BANK_D)) u_mem_c (
        .clk(clk), .we(c_we), .addr(c_addr), .wdata(c_wdata), .rdata(c_rdata)
    );

    z1_matrix_array u_array (
        .clk      (clk),
        .rst_n    (rst_n),
        .enable   (pe_enable),
        .acc_clear(acc_clear),
        .row_mask (row_mask),
        .col_mask (col_mask),
        .a_vec    (a_vec),
        .b_vec    (b_vec),
        .acc      (acc)
    );

    z1_controller u_ctrl (
        .clk            (clk),
        .rst_n          (rst_n),
        .start          (start_pulse),
        .opcode         (opcode),
        .dim_m          (dim_m),
        .dim_n          (dim_n),
        .dim_k          (dim_k),
        .busy           (busy),
        .done           (done),
        .a_we           (ctrl_a_we),
        .a_addr         (ctrl_a_addr),
        .a_wdata        (ctrl_a_wdata),
        .a_rdata        (a_rdata),
        .b_we           (ctrl_b_we),
        .b_addr         (ctrl_b_addr),
        .b_wdata        (ctrl_b_wdata),
        .b_rdata        (b_rdata),
        .c_we           (ctrl_c_we),
        .c_addr         (ctrl_c_addr),
        .c_wdata        (ctrl_c_wdata),
        .c_rdata        (c_rdata),
        .pe_enable      (pe_enable),
        .acc_clear      (acc_clear),
        .row_mask       (row_mask),
        .col_mask       (col_mask),
        .a_vec          (a_vec),
        .b_vec          (b_vec),
        .acc            (acc),
        .cycle_cnt      (cycle_cnt),
        .mac_cnt        (mac_cnt),
        .mem_rd_cnt     (mem_rd_cnt),
        .mem_wr_cnt     (mem_wr_cnt),
        .compute_cyc_cnt(compute_cyc_cnt)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dim_m   <= 8'd4;
            dim_n   <= 8'd4;
            dim_k   <= 8'd4;
            opcode  <= `Z1_OP_NOP;
            start_q <= 1'b0;
        end else begin
            start_q <= 1'b0;
            if (host_we && !busy && host_sel_reg) begin
                unique case (host_addr[7:0])
                    `Z1_REG_CTRL: begin
                        opcode  <= host_wdata[7:4];
                        start_q <= host_wdata[0];
                    end
                    `Z1_REG_DIM_M: dim_m <= host_wdata[7:0];
                    `Z1_REG_DIM_N: dim_n <= host_wdata[7:0];
                    `Z1_REG_DIM_K: dim_k <= host_wdata[7:0];
                    default: ;
                endcase
            end
        end
    end

    assign start_pulse = start_q;

    always_comb begin
        host_rdata = 32'd0;
        if (host_re && host_sel_a)
            host_rdata = {24'd0, a_rdata[a_bank*`Z1_DW +: `Z1_DW]};
        else if (host_re && host_sel_b)
            host_rdata = {24'd0, b_rdata[b_bank*`Z1_DW +: `Z1_DW]};
        else if (host_re && host_sel_c)
            host_rdata = c_rdata[c_bank*`Z1_ACCW +: `Z1_ACCW];
        else if (host_re && host_sel_reg) begin
            unique case (host_addr[7:0])
                `Z1_REG_CTRL:     host_rdata = {24'd0, opcode, 3'd0, start_q};
                `Z1_REG_STATUS:   host_rdata = {30'd0, done, busy};
                `Z1_REG_DIM_M:    host_rdata = {24'd0, dim_m};
                `Z1_REG_DIM_N:    host_rdata = {24'd0, dim_n};
                `Z1_REG_DIM_K:    host_rdata = {24'd0, dim_k};
                `Z1_REG_CYCLES:   host_rdata = cycle_cnt;
                `Z1_REG_MACS:     host_rdata = mac_cnt;
                `Z1_REG_MEM_RD:   host_rdata = mem_rd_cnt;
                `Z1_REG_MEM_WR:   host_rdata = mem_wr_cnt;
                `Z1_REG_COMP_CYC: host_rdata = compute_cyc_cnt;
                `Z1_REG_BUSY_CYC: host_rdata = cycle_cnt;
                default:          host_rdata = 32'd0;
            endcase
        end
    end
endmodule
