"""Performance counters and utilization math for Z1 v0.1."""

from __future__ import annotations

from dataclasses import dataclass, asdict

from .params import ARRAY


@dataclass
class Metrics:
    """Hardware (or modeled) counters for one accelerator invocation."""

    cycles: int = 0
    macs: int = 0
    mem_reads: int = 0
    mem_writes: int = 0
    compute_cycles: int = 0
    m: int = 0
    n: int = 0
    k: int = 0
    op: str = ""

    @property
    def peak_macs_per_cycle(self) -> int:
        return ARRAY * ARRAY

    @property
    def ops(self) -> int:
        # One MAC is a multiply plus an add.
        return self.macs * 2

    @property
    def ops_per_cycle(self) -> float:
        return (self.ops / self.cycles) if self.cycles else 0.0

    @property
    def array_utilization(self) -> float:
        """Fraction of PE-cycles that performed a valid MAC during compute."""
        denom = self.compute_cycles * self.peak_macs_per_cycle
        return (self.macs / denom) if denom else 0.0

    @property
    def busy_utilization(self) -> float:
        """MACs / (16 * all busy cycles), including writeback overhead."""
        denom = self.cycles * self.peak_macs_per_cycle
        return (self.macs / denom) if denom else 0.0

    @property
    def bytes_moved(self) -> int:
        # INT8 reads + INT32 writes (4 bytes). Host loads are excluded.
        return self.mem_reads + self.mem_writes * 4

    def theoretical_min_reads(self) -> int:
        """Lower bound: each A element and each B element read once per tile use.

        Output-stationary tiling re-reads A for every N-tile and B for every M-tile.
        """
        m_tiles = (self.m + ARRAY - 1) // ARRAY
        n_tiles = (self.n + ARRAY - 1) // ARRAY
        # Per k of a tile: up to ARRAY A values and ARRAY B values
        return m_tiles * n_tiles * self.k * (ARRAY + ARRAY)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(
            {
                "ops": self.ops,
                "ops_per_cycle": self.ops_per_cycle,
                "array_utilization": self.array_utilization,
                "busy_utilization": self.busy_utilization,
                "bytes_moved": self.bytes_moved,
            }
        )
        return d

    def format(self) -> str:
        return (
            f"op={self.op}  shape={self.m}x{self.n}x{self.k}\n"
            f"  cycles             {self.cycles}\n"
            f"  MAC operations     {self.macs}\n"
            f"  ops/cycle          {self.ops_per_cycle:.3f}\n"
            f"  array utilization  {100.0 * self.array_utilization:.1f}%\n"
            f"  busy utilization   {100.0 * self.busy_utilization:.1f}%\n"
            f"  SRAM reads         {self.mem_reads}\n"
            f"  SRAM writes        {self.mem_writes}\n"
            f"  compute cycles     {self.compute_cycles}"
        )


def predicted_matmul_metrics(m: int, n: int, k: int) -> Metrics:
    """Cycle-accurate prediction matching the Z1 v0.1 controller FSM."""
    m_tiles = (m + ARRAY - 1) // ARRAY
    n_tiles = (n + ARRAY - 1) // ARRAY
    tiles = m_tiles * n_tiles
    # PREP + DONE + per tile (CLEAR_ACC + K compute + 4 writeback)
    cycles = 1 + 1 + tiles * (1 + k + 4)
    macs = 0
    reads = 0
    writes = 0
    for tm in range(m_tiles):
        for tn in range(n_tiles):
            rows = min(ARRAY, m - tm * ARRAY)
            cols = min(ARRAY, n - tn * ARRAY)
            macs += rows * cols * k
            reads += (rows + cols) * k
            writes += rows * cols
    return Metrics(
        cycles=cycles,
        macs=macs,
        mem_reads=reads,
        mem_writes=writes,
        compute_cycles=tiles * k,
        m=m,
        n=n,
        k=k,
        op="matmul",
    )
