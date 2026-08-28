`include "z1_params.vh"

// ReLU: out = (in > 0) ? in : 0
module z1_activation #(
    parameter int W = `Z1_ACCW
) (
    input  logic signed [W-1:0] in,
    output logic signed [W-1:0] out
);
    assign out = in[W-1] ? '0 : in;
endmodule
