`include "z1_params.vh"

// 4x4 output-stationary matrix processing array.
// Each PE (i, j) computes C[i, j] += A[i, k] * B[k, j] over k.
// A is broadcast across a row; B is broadcast down a column.
module z1_matrix_array (
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          enable,
    input  logic                          acc_clear,
    input  logic [`Z1_ARRAY-1:0]          row_mask,
    input  logic [`Z1_ARRAY-1:0]          col_mask,
    input  logic signed [`Z1_ARRAY*`Z1_DW-1:0] a_vec,
    input  logic signed [`Z1_ARRAY*`Z1_DW-1:0] b_vec,
    output logic signed [`Z1_ARRAY*`Z1_ARRAY*`Z1_ACCW-1:0] acc
);
    genvar i, j;
    generate
        for (i = 0; i < `Z1_ARRAY; i = i + 1) begin : rows
            for (j = 0; j < `Z1_ARRAY; j = j + 1) begin : cols
                z1_processing_element u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .enable   (enable && row_mask[i] && col_mask[j]),
                    .acc_clear(acc_clear),
                    .a_in     (a_vec[i*`Z1_DW +: `Z1_DW]),
                    .b_in     (b_vec[j*`Z1_DW +: `Z1_DW]),
                    .acc_out  (acc[(i*`Z1_ARRAY+j)*`Z1_ACCW +: `Z1_ACCW])
                );
            end
        end
    endgenerate
endmodule
