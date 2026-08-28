`include "z1_params.vh"

// One output-stationary processing element.
// The accumulator stays local so partial sums never leave the array
// until a full K reduction completes.
module z1_processing_element (
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       enable,
    input  logic                       acc_clear,
    input  logic signed [`Z1_DW-1:0]   a_in,
    input  logic signed [`Z1_DW-1:0]   b_in,
    output logic signed [`Z1_ACCW-1:0] acc_out
);
    logic signed [`Z1_ACCW-1:0] acc;
    wire  signed [`Z1_ACCW-1:0] mac_out;

    z1_mac u_mac (
        .a      (a_in),
        .b      (b_in),
        .acc_in (acc),
        .acc_out(mac_out)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            acc <= '0;
        else if (acc_clear)
            acc <= '0;
        else if (enable)
            acc <= mac_out;
    end

    assign acc_out = acc;
endmodule
