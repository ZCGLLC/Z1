`include "z1_params.vh"

// INT8 multiply-accumulate: acc_out = acc_in + (a * b)
// Product is INT16; accumulation is INT32.
module z1_mac (
    input  signed [`Z1_DW-1:0]   a,
    input  signed [`Z1_DW-1:0]   b,
    input  signed [`Z1_ACCW-1:0] acc_in,
    output signed [`Z1_ACCW-1:0] acc_out
);
    wire signed [15:0] prod;
    assign prod    = a * b;
    assign acc_out = acc_in + {{16{prod[15]}}, prod};
endmodule
