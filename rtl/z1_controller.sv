`include "z1_params.vh"

// Z1 sequencer: tiled INT8 GEMM, ReLU, and C-memory clear.
//
// Output-stationary dataflow for C[M,N] = A[M,K] x B[K,N]:
//   for each 4x4 output tile (tm, tn):
//     clear local accumulators
//     for k in 0 .. K-1:
//       broadcast A[tm*4 +: 4, k] across rows
//       broadcast B[k, tn*4 +: 4] down columns
//       16 PEs accumulate in parallel
//     write the 4x4 tile back to C SRAM (4 cycles, one row/cycle)
//
// Memory map uses a fixed stride of 32 so addresses are bit-slices
// and the host does not require a hardware divider.
module z1_controller (
    input  logic                              clk,
    input  logic                              rst_n,
    input  logic                              start,
    input  logic [3:0]                        opcode,
    input  logic [7:0]                        dim_m,
    input  logic [7:0]                        dim_n,
    input  logic [7:0]                        dim_k,

    output logic                              busy,
    output logic                              done,

    output logic [`Z1_BANKS-1:0]              a_we,
    output logic [`Z1_BANKS*8-1:0]            a_addr,
    output logic [`Z1_BANKS*`Z1_DW-1:0]       a_wdata,
    input  logic [`Z1_BANKS*`Z1_DW-1:0]       a_rdata,

    output logic [`Z1_BANKS-1:0]              b_we,
    output logic [`Z1_BANKS*8-1:0]            b_addr,
    output logic [`Z1_BANKS*`Z1_DW-1:0]       b_wdata,
    input  logic [`Z1_BANKS*`Z1_DW-1:0]       b_rdata,

    output logic [`Z1_BANKS-1:0]              c_we,
    output logic [`Z1_BANKS*8-1:0]            c_addr,
    output logic [`Z1_BANKS*`Z1_ACCW-1:0]     c_wdata,
    input  logic [`Z1_BANKS*`Z1_ACCW-1:0]     c_rdata,

    output logic                              pe_enable,
    output logic                              acc_clear,
    output logic [`Z1_ARRAY-1:0]              row_mask,
    output logic [`Z1_ARRAY-1:0]              col_mask,
    output logic signed [`Z1_ARRAY*`Z1_DW-1:0] a_vec,
    output logic signed [`Z1_ARRAY*`Z1_DW-1:0] b_vec,
    input  logic signed [`Z1_ARRAY*`Z1_ARRAY*`Z1_ACCW-1:0] acc,

    output logic [31:0]                       cycle_cnt,
    output logic [31:0]                       mac_cnt,
    output logic [31:0]                       mem_rd_cnt,
    output logic [31:0]                       mem_wr_cnt,
    output logic [31:0]                       compute_cyc_cnt
);
    typedef enum logic [3:0] {
        ST_IDLE       = 4'd0,
        ST_PREP       = 4'd1,
        ST_CLEAR_ACC  = 4'd2,
        ST_COMPUTE    = 4'd3,
        ST_WRITE      = 4'd4,
        ST_RELU       = 4'd5,
        ST_CLEAR_MEM  = 4'd6,
        ST_DONE       = 4'd7
    } state_t;

    state_t state, state_n;

    logic [2:0] tm, tn, tm_n, tn_n;
    logic [4:0] k, k_n;
    logic [1:0] wr_row, wr_row_n;
    logic [4:0] scan_m, scan_m_n;
    logic [2:0] scan_tn, scan_tn_n;

    logic [3:0] m_tiles;
    logic [3:0] n_tiles;

    assign m_tiles = dim_m[5:2] + {3'b000, |dim_m[1:0]};
    assign n_tiles = dim_n[5:2] + {3'b000, |dim_n[1:0]};

    // Row/column validity for the active tile
    always_comb begin
        for (int i = 0; i < `Z1_ARRAY; i = i + 1) begin
            row_mask[i] = ({3'b0, tm, i[1:0]} < dim_m);
            col_mask[i] = ({3'b0, tn, i[1:0]} < dim_n);
        end
    end

    wire [7:0] a_addr_k = {tm, k};
    wire [7:0] b_addr_k = {tn, k};
    wire [4:0] m_wb     = {tm, wr_row};
    wire [7:0] c_addr_wb = {m_wb, tn};
    wire [7:0] c_addr_scan = {scan_m, scan_tn};

    logic signed [`Z1_BANKS*`Z1_ACCW-1:0] relu_out;
    genvar gi;
    generate
        for (gi = 0; gi < `Z1_BANKS; gi = gi + 1) begin : relus
            z1_activation u_relu (
                .in (c_rdata[gi*`Z1_ACCW +: `Z1_ACCW]),
                .out(relu_out[gi*`Z1_ACCW +: `Z1_ACCW])
            );
        end
    endgenerate

    logic [4:0] mac_add;
    logic [3:0] rd_add;
    logic [3:0] wr_add;

    always_comb begin
        mac_add = 5'd0;
        rd_add  = 4'd0;
        wr_add  = 4'd0;
        for (int i = 0; i < `Z1_ARRAY; i = i + 1) begin
            if (row_mask[i]) rd_add = rd_add + 4'd1;
            if (col_mask[i]) rd_add = rd_add + 4'd1;
            for (int j = 0; j < `Z1_ARRAY; j = j + 1) begin
                if (row_mask[i] && col_mask[j])
                    mac_add = mac_add + 5'd1;
            end
        end
        for (int i = 0; i < `Z1_ARRAY; i = i + 1) begin
            if (col_mask[i] && ({3'b0, m_wb} < dim_m))
                wr_add = wr_add + 4'd1;
        end
    end

    logic [3:0] relu_wr_add;
    always_comb begin
        relu_wr_add = 4'd0;
        for (int i = 0; i < `Z1_ARRAY; i = i + 1) begin
            if (({3'b0, scan_m} < dim_m) && ({3'b0, scan_tn, i[1:0]} < dim_n))
                relu_wr_add = relu_wr_add + 4'd1;
        end
    end

    always_comb begin
        a_we     = '0;
        a_wdata  = '0;
        b_we     = '0;
        b_wdata  = '0;
        a_addr   = '0;
        b_addr   = '0;
        c_we     = '0;
        c_addr   = '0;
        c_wdata  = '0;
        pe_enable = 1'b0;
        acc_clear = 1'b0;
        a_vec    = a_rdata;
        b_vec    = b_rdata;

        for (int i = 0; i < `Z1_BANKS; i = i + 1) begin
            a_addr[i*8 +: 8] = a_addr_k;
            b_addr[i*8 +: 8] = b_addr_k;
            c_addr[i*8 +: 8] = c_addr_wb;
        end

        unique case (state)
            ST_CLEAR_ACC: begin
                acc_clear = 1'b1;
            end
            ST_COMPUTE: begin
                pe_enable = 1'b1;
            end
            ST_WRITE: begin
                for (int i = 0; i < `Z1_BANKS; i = i + 1) begin
                    c_addr[i*8 +: 8] = c_addr_wb;
                    c_wdata[i*`Z1_ACCW +: `Z1_ACCW] =
                        acc[(wr_row*`Z1_ARRAY + i[1:0])*`Z1_ACCW +: `Z1_ACCW];
                    c_we[i] = col_mask[i] && ({3'b0, m_wb} < dim_m);
                end
            end
            ST_RELU: begin
                for (int i = 0; i < `Z1_BANKS; i = i + 1) begin
                    c_addr[i*8 +: 8] = c_addr_scan;
                    c_wdata[i*`Z1_ACCW +: `Z1_ACCW] = relu_out[i*`Z1_ACCW +: `Z1_ACCW];
                    c_we[i] = ({3'b0, scan_m} < dim_m) &&
                              ({3'b0, scan_tn, i[1:0]} < dim_n);
                end
            end
            ST_CLEAR_MEM: begin
                for (int i = 0; i < `Z1_BANKS; i = i + 1) begin
                    c_addr[i*8 +: 8] = c_addr_scan;
                    c_wdata[i*`Z1_ACCW +: `Z1_ACCW] = '0;
                    c_we[i] = ({3'b0, scan_m} < dim_m) &&
                              ({3'b0, scan_tn, i[1:0]} < dim_n);
                end
            end
            default: ;
        endcase
    end

    always_comb begin
        state_n   = state;
        tm_n      = tm;
        tn_n      = tn;
        k_n       = k;
        wr_row_n  = wr_row;
        scan_m_n  = scan_m;
        scan_tn_n = scan_tn;

        unique case (state)
            ST_IDLE: begin
                if (start)
                    state_n = ST_PREP;
            end
            ST_PREP: begin
                tm_n     = 3'd0;
                tn_n     = 3'd0;
                k_n      = 5'd0;
                wr_row_n = 2'd0;
                scan_m_n = 5'd0;
                scan_tn_n= 3'd0;
                if (dim_m == 8'd0 || dim_n == 8'd0)
                    state_n = ST_DONE;
                else if (opcode == `Z1_OP_MATMUL)
                    state_n = ST_CLEAR_ACC;
                else if (opcode == `Z1_OP_RELU)
                    state_n = ST_RELU;
                else if (opcode == `Z1_OP_CLEAR)
                    state_n = ST_CLEAR_MEM;
                else
                    state_n = ST_DONE;
            end
            ST_CLEAR_ACC: begin
                k_n      = 5'd0;
                wr_row_n = 2'd0;
                if (dim_k == 8'd0)
                    state_n = ST_WRITE;
                else
                    state_n = ST_COMPUTE;
            end
            ST_COMPUTE: begin
                if ({3'b0, k} == (dim_k - 8'd1)) begin
                    state_n  = ST_WRITE;
                    wr_row_n = 2'd0;
                end else begin
                    k_n = k + 5'd1;
                end
            end
            ST_WRITE: begin
                if (wr_row == 2'd3) begin
                    wr_row_n = 2'd0;
                    if ({1'b0, tn} + 4'd1 == n_tiles) begin
                        tn_n = 3'd0;
                        if ({1'b0, tm} + 4'd1 == m_tiles)
                            state_n = ST_DONE;
                        else begin
                            tm_n    = tm + 3'd1;
                            state_n = ST_CLEAR_ACC;
                        end
                    end else begin
                        tn_n    = tn + 3'd1;
                        state_n = ST_CLEAR_ACC;
                    end
                end else begin
                    wr_row_n = wr_row + 2'd1;
                end
            end
            ST_RELU, ST_CLEAR_MEM: begin
                if ({1'b0, scan_tn} + 4'd1 == n_tiles) begin
                    scan_tn_n = 3'd0;
                    if ({3'b0, scan_m} == (dim_m - 8'd1))
                        state_n = ST_DONE;
                    else
                        scan_m_n = scan_m + 5'd1;
                end else begin
                    scan_tn_n = scan_tn + 3'd1;
                end
            end
            ST_DONE: begin
                state_n = ST_IDLE;
            end
            default: state_n = ST_IDLE;
        endcase
    end

    assign busy = (state != ST_IDLE);
    assign done = (state == ST_DONE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= ST_IDLE;
            tm              <= '0;
            tn              <= '0;
            k               <= '0;
            wr_row          <= '0;
            scan_m          <= '0;
            scan_tn         <= '0;
            cycle_cnt       <= '0;
            mac_cnt         <= '0;
            mem_rd_cnt      <= '0;
            mem_wr_cnt      <= '0;
            compute_cyc_cnt <= '0;
        end else begin
            state   <= state_n;
            tm      <= tm_n;
            tn      <= tn_n;
            k       <= k_n;
            wr_row  <= wr_row_n;
            scan_m  <= scan_m_n;
            scan_tn <= scan_tn_n;

            if (state == ST_IDLE && start) begin
                cycle_cnt       <= '0;
                mac_cnt         <= '0;
                mem_rd_cnt      <= '0;
                mem_wr_cnt      <= '0;
                compute_cyc_cnt <= '0;
            end else if (state != ST_IDLE) begin
                cycle_cnt <= cycle_cnt + 32'd1;
                if (state == ST_COMPUTE) begin
                    mac_cnt         <= mac_cnt + {27'd0, mac_add};
                    mem_rd_cnt      <= mem_rd_cnt + {28'd0, rd_add};
                    compute_cyc_cnt <= compute_cyc_cnt + 32'd1;
                end
                if (state == ST_WRITE)
                    mem_wr_cnt <= mem_wr_cnt + {28'd0, wr_add};
                if (state == ST_RELU || state == ST_CLEAR_MEM)
                    mem_wr_cnt <= mem_wr_cnt + {28'd0, relu_wr_add};
            end
        end
    end
endmodule
