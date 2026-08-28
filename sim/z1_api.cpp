#include "Vz1_top.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

static Vz1_top *top = nullptr;
static uint64_t sim_time = 0;

static void tick_once() {
    top->clk = 0;
    top->eval();
    sim_time++;
    top->clk = 1;
    top->eval();
    sim_time++;
}

extern "C" {

int z1_init(void) {
    if (top) {
        top->final();
        delete top;
        top = nullptr;
    }
    top = new Vz1_top;
    sim_time = 0;
    top->rst_n = 0;
    top->clk = 0;
    top->host_we = 0;
    top->host_re = 0;
    top->host_addr = 0;
    top->host_wdata = 0;
    top->eval();
    for (int i = 0; i < 4; i++)
        tick_once();
    top->rst_n = 1;
    tick_once();
    return 0;
}

void z1_shutdown(void) {
    if (!top)
        return;
    top->final();
    delete top;
    top = nullptr;
}

void z1_write(uint32_t addr, uint32_t data) {
    top->host_addr = static_cast<uint16_t>(addr);
    top->host_wdata = data;
    top->host_we = 1;
    top->host_re = 0;
    tick_once();
    top->host_we = 0;
    tick_once();
}

uint32_t z1_read(uint32_t addr) {
    top->host_addr = static_cast<uint16_t>(addr);
    top->host_re = 1;
    top->host_we = 0;
    top->eval();
    uint32_t value = top->host_rdata;
    tick_once();
    top->host_re = 0;
    tick_once();
    return value;
}

int z1_busy(void) {
    return top->busy ? 1 : 0;
}

int z1_done(void) {
    return top->done ? 1 : 0;
}

void z1_tick(void) {
    tick_once();
}

int z1_wait(uint32_t max_cycles) {
    uint32_t i = 0;
    while (top->busy && i < max_cycles) {
        tick_once();
        i++;
    }
    return top->busy ? -1 : static_cast<int>(i);
}

uint64_t z1_sim_time(void) {
    return sim_time;
}

}  // extern "C"
