#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>

extern "C" {
int z1_init(void);
void z1_shutdown(void);
void z1_write(uint32_t addr, uint32_t data);
uint32_t z1_read(uint32_t addr);
int z1_busy(void);
int z1_wait(uint32_t max_cycles);
}

static const uint32_t A_BASE = 0x0000;
static const uint32_t B_BASE = 0x0400;
static const uint32_t C_BASE = 0x1000;
static const uint32_t REG_CTRL = 0xF000;
static const uint32_t REG_STATUS = 0xF004;
static const uint32_t REG_DIM_M = 0xF008;
static const uint32_t REG_DIM_N = 0xF00C;
static const uint32_t REG_DIM_K = 0xF010;
static const uint32_t REG_CYCLES = 0xF014;
static const uint32_t REG_MACS = 0xF018;
static const int STRIDE = 32;
static const int OP_MATMUL = 1;
static const int OP_RELU = 2;
static const int OP_CLEAR = 3;

static int failures = 0;

static void check(bool cond, const char *msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        failures++;
    }
}

static void load_a(const int8_t *A, int M, int K) {
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            uint32_t addr = A_BASE + static_cast<uint32_t>(m * STRIDE + k);
            uint32_t data = static_cast<uint8_t>(A[m * K + k]);
            z1_write(addr, data);
        }
    }
}

static void load_b(const int8_t *B, int K, int N) {
    // Hardware stores B[k,n] at mem[n*STRIDE + k]
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
            uint32_t addr = B_BASE + static_cast<uint32_t>(n * STRIDE + k);
            uint32_t data = static_cast<uint8_t>(B[k * N + n]);
            z1_write(addr, data);
        }
    }
}

static void read_c(int32_t *C, int M, int N) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            uint32_t addr = C_BASE + static_cast<uint32_t>((m * STRIDE + n) * 4);
            C[m * N + n] = static_cast<int32_t>(z1_read(addr));
        }
    }
}

static void start_op(int op, int M, int N, int K) {
    z1_write(REG_DIM_M, static_cast<uint32_t>(M));
    z1_write(REG_DIM_N, static_cast<uint32_t>(N));
    z1_write(REG_DIM_K, static_cast<uint32_t>(K));
    z1_write(REG_CTRL, (static_cast<uint32_t>(op) << 4) | 1u);
    if (z1_wait(1000000) < 0) {
        std::printf("FAIL: timeout opcode=%d M=%d N=%d K=%d\n", op, M, N, K);
        failures++;
    }
}

static void ref_matmul(const int8_t *A, const int8_t *B, int32_t *C, int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            int32_t acc = 0;
            for (int k = 0; k < K; k++) {
                acc += static_cast<int32_t>(A[m * K + k]) * static_cast<int32_t>(B[k * N + n]);
            }
            C[m * N + n] = acc;
        }
    }
}

static void test_matmul(int M, int N, int K, uint32_t seed) {
    std::vector<int8_t> A(M * K), B(K * N);
    std::vector<int32_t> C(M * N), G(M * N);
    uint32_t s = seed;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<int8_t>(static_cast<int>(s >> 16) - 128);
    };
    for (int i = 0; i < M * K; i++) A[i] = rnd();
    for (int i = 0; i < K * N; i++) B[i] = rnd();
    load_a(A.data(), M, K);
    load_b(B.data(), K, N);
    start_op(OP_MATMUL, M, N, K);
    read_c(C.data(), M, N);
    ref_matmul(A.data(), B.data(), G.data(), M, N, K);
    int mismatch = 0;
    for (int i = 0; i < M * N; i++) {
        if (C[i] != G[i])
            mismatch++;
    }
    uint32_t cycles = z1_read(REG_CYCLES);
    uint32_t macs = z1_read(REG_MACS);
    if (mismatch) {
        std::printf("FAIL: matmul %dx%dx%d mismatches=%d (seed=%u)\n", M, N, K, mismatch, seed);
        for (int i = 0; i < M * N && i < 4; i++) {
            if (C[i] != G[i])
                std::printf("  C[%d]=%d expected %d\n", i, C[i], G[i]);
        }
        failures++;
    } else {
        std::printf("PASS: matmul %dx%dx%d  cycles=%u macs=%u\n", M, N, K, cycles, macs);
    }
}

static void test_relu() {
    const int M = 4, N = 4;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            int32_t v = (m + n) % 2 == 0 ? 42 - 10 * m : -17 - n;
            uint32_t addr = C_BASE + static_cast<uint32_t>((m * STRIDE + n) * 4);
            z1_write(addr, static_cast<uint32_t>(v));
        }
    }
    start_op(OP_RELU, M, N, 1);
    int mismatch = 0;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            int32_t v = (m + n) % 2 == 0 ? 42 - 10 * m : -17 - n;
            int32_t exp = v < 0 ? 0 : v;
            uint32_t addr = C_BASE + static_cast<uint32_t>((m * STRIDE + n) * 4);
            int32_t got = static_cast<int32_t>(z1_read(addr));
            if (got != exp)
                mismatch++;
        }
    }
    if (mismatch) {
        std::printf("FAIL: relu mismatches=%d\n", mismatch);
        failures++;
    } else {
        std::printf("PASS: relu 4x4\n");
    }
}

static void test_identity() {
    const int M = 4, N = 4, K = 4;
    std::vector<int8_t> A(M * K), B(K * N, 0);
    for (int i = 0; i < M * K; i++)
        A[i] = static_cast<int8_t>(i - 8);
    for (int i = 0; i < K; i++)
        B[i * N + i] = 1;
    load_a(A.data(), M, K);
    load_b(B.data(), K, N);
    start_op(OP_MATMUL, M, N, K);
    std::vector<int32_t> C(M * N);
    read_c(C.data(), M, N);
    int mismatch = 0;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            int32_t exp = static_cast<int32_t>(A[m * K + n]);
            if (C[m * N + n] != exp)
                mismatch++;
        }
    }
    check(mismatch == 0, "identity matmul");
    if (!mismatch)
        std::printf("PASS: identity 4x4\n");
}

int main() {
    std::printf("Z1 v0.1 RTL testbench (Verilator)\n");
    if (z1_init() != 0) {
        std::printf("FAIL: init\n");
        return 1;
    }
    test_identity();
    test_matmul(4, 4, 4, 1);
    test_matmul(1, 1, 1, 2);
    test_matmul(5, 7, 3, 3);
    test_matmul(8, 8, 8, 4);
    test_matmul(16, 8, 12, 5);
    test_matmul(3, 5, 17, 6);
    test_relu();
    z1_shutdown();
    if (failures) {
        std::printf("RESULT: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("RESULT: ALL PASS\n");
    return 0;
}
