#!/usr/bin/env python3
"""Emit the fixed gfx950, 256x256x64, 4x2-wave, phase-free schedule.

The generated include lives inside BlockTile::run. A single inline-asm region
keeps accumulator and fragment lifetimes explicit. This is not an autotuner:
geometry and the synchronization ledger are intentionally fixed. See
docs/hgemm_interleave_gfx950.md before changing issue positions.
"""
import argparse
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / (
    "include/peak_gemm/kernel/detail/hgemm_interleave_gfx950.inc"
)
FM, FN, KS = 2, 4, 2


class Schedule:
    def __init__(self, parity=0):
        self.parity = parity
        self.slot = 0
        self.read_slot = 0
        self.tail = False
        self.prefetch = True

    def register(self, operand, half, slot):
        # The operand retained by Q3 rotates through the physical half that Q2
        # has released. This is per-wave register reuse, NOT barrier phasing.
        if operand == ("b" if self.parity == 0 else "a"):
            half ^= slot
        return f"{operand}{half}"

    def read(self, operand, half, k, atom):
        offset = half * 16384 + atom * 2048 + self.read_slot * 32768
        reg = self.register(operand, half, self.read_slot)
        return f"ds_read_b128 %[{reg}_{k}_{atom}], %[{operand}p{k}] offset:{offset}"

    def loads(self, operand, half):
        return [
            self.read(operand, half, k, atom)
            for k in range(KS)
            for atom in range(FM if operand == "a" else FN)
        ]

    def mfma(self, quadrant, m, n, k):
        a = self.register("a", quadrant // 2, self.slot)
        b = self.register("b", quadrant % 2, self.slot)
        return (
            f"v_mfma_f32_16x16x32_f16 %[c{quadrant}_{m}_{n}], "
            f"%[{a}_{k}_{m}], %[{b}_{k}_{n}], %[c{quadrant}_{m}_{n}]"
        )

    def dma(self, operand, half):
        # All steady-state requests are j+2. The last two tiles never refill.
        if self.tail:
            return []
        return [
            instruction
            for i in range(2)
            for instruction in (
                f"s_mov_b32 m0, %[ld{operand}{half}_{self.slot}_{i}]",
                f"buffer_load_dwordx4 %[g{operand}{half}_{i}], "
                f"%[{operand}r], %[off0] offen lds",
            )
        ]

    def compute(self, q, preloads=None):
        quadrant = ((0, 1, 3, 2) if self.parity == 0 else (0, 2, 3, 1))[q]
        if q == 2 and not self.prefetch:
            preloads = None
        if q == 3:
            preloads = self.loads("b" if self.parity == 0 else "a", 0) if self.prefetch else []
        n_fast = (self.parity == 1) if q < 2 else (self.parity == 0)
        operations = []
        for step in range(FM * FN):
            m, n = (step // FN, step % FN) if n_fast else (step % FM, step // FM)
            for k in range(KS):
                index = step * KS + k
                if q == 3:
                    if index == 2:
                        operations += self.dma("b", 1)
                    if index == 0:
                        operations += self.dma("a", 1)
                operations.append(self.mfma(quadrant, m, n, k))
                if q == 0 and index == 11:
                    operations.append("s_barrier")
                if q == 1 and index == 8:
                    operations += self.dma("a", 0)
                if q == 2 and index == 7:
                    operations += [f"s_waitcnt vmcnt({0 if self.tail else 4})", "s_barrier"]
                shift = 8 if q == 2 else 0
                if preloads and shift <= index < shift + len(preloads):
                    operations.append(preloads[index - shift])
        return operations

    def tile(self, slot, tail=False):
        self.slot = self.read_slot = slot
        self.tail = tail
        self.prefetch = not tail or slot == 0
        result = ["s_waitcnt lgkmcnt(0)"]
        result += self.compute(0, self.loads("b" if self.parity == 0 else "a", 1))
        result += ["s_waitcnt lgkmcnt(0)"]
        result += self.dma("b", 0)
        result += self.compute(1, self.loads("a" if self.parity == 0 else "b", 1))
        result += ["s_waitcnt lgkmcnt(0)"]
        self.read_slot = 1 - slot
        result += self.compute(2, self.loads("a" if self.parity == 0 else "b", 0))
        result += self.compute(3)
        result += ["s_add_u32 %[iter], %[iter], 1", "s_add_u32 %[off0], %[off0], 128"]
        assert result.count("s_barrier") == 2
        assert sum(x.startswith("v_mfma") for x in result) == 64
        assert sum(x.startswith("buffer_load") for x in result) == (0 if tail else 8)
        assert not any(x.startswith("s_cbranch") for x in result)
        return result


def instructions():
    seed = Schedule()
    lines = ["s_mov_b32 %[saved_m0], m0", "s_mov_b32 %[iter], 0", "s_mov_b32 %[off0], 0"]
    lines += seed.loads("b", 0) + seed.loads("a", 0)
    lines += ["s_cmp_eq_u32 %[parity], 0", "s_cbranch_scc1 .Lentry_even_%=", "s_branch .Lentry_odd_%="]
    for parity, label in enumerate(("even", "odd")):
        schedule = Schedule(parity)
        lines += [
            f".Lentry_{label}_%=:",
            "s_sub_u32 %[limit], %[tiles], 2",
            "s_cmp_eq_u32 %[limit], 0",
            f"s_cbranch_scc1 .Ltail_{label}_%=",
            f".L{label}_%=:",
        ]
        lines += schedule.tile(0) + schedule.tile(1)
        lines += ["s_cmp_lt_u32 %[iter], %[limit]", f"s_cbranch_scc1 .L{label}_%=", f".Ltail_{label}_%=:"]
        lines += schedule.tile(0, tail=True) + schedule.tile(1, tail=True)
        lines += ["s_branch .Lend_%="]
    lines += [
        ".Lend_%=:", "s_waitcnt vmcnt(0) lgkmcnt(0)", "s_nop 15", "s_nop 15", "s_mov_b32 m0, %[saved_m0]"
    ]
    return lines


def operands():
    outputs = []
    for q in range(4):
        for m in range(FM):
            for n in range(FN):
                outputs.append((
                    f"c{q}_{m}_{n}", "+a",
                    f"*reinterpret_cast<backend::floatx4_t*>(&output_[{q // 2}][{q % 2}][{m}][{n}])",
                ))
    for op, count in (("a", FM), ("b", FN)):
        for h in range(2):
            for k in range(KS):
                for i in range(count):
                    outputs.append((f"{op}{h}_{k}_{i}", "=&v", f"{op}f[{h}][{k}][{i}]"))
    outputs += [(n, "=&s", n) for n in ("iter", "off0", "saved_m0", "limit")]
    for op in ("a", "b"):
        for k in range(KS):
            outputs.append((f"{op}p{k}", "+v", f"{op}p[{k}]"))
    inputs = [(n, "s", n) for n in ("ar", "br", "lds", "tiles", "last", "parity")]
    for op in ("a", "b"):
        for h in range(2):
            for i in range(2):
                inputs.append((f"g{op}{h}_{i}", "v", f"g{op}[{h}][{i}]"))
    for op in ("a", "b"):
        for h in range(2):
            for slot in range(2):
                for i in range(2):
                    inputs.append((f"ld{op}{h}_{slot}_{i}", "s", f"ld{op}[{h}][{slot}][{i}]"))
    return outputs, inputs


def render():
    text = "// Generated by scripts/generate_hgemm_interleave_gfx950.py; do not edit.\nasm volatile(\n"
    for instruction in instructions():
        if instruction.startswith("v_mfma_f32_16x16x32_f16 "):
            text += '    PEAKGEMM_INTERLEAVE_MFMA " ' + instruction.split(" ", 1)[1] + '\\n\\t"\n'
        else:
            text += '    "' + instruction + '\\n\\t"\n'
    outputs, inputs = operands()
    for prefix, values in ((":", outputs), (":", inputs)):
        text += f"    {prefix} " + ",\n      ".join(f'[{n}] "{c}" ({v})' for n, c, v in values) + "\n"
    text += '    : "scc", "memory");\n'
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the checked-in include is stale")
    args = parser.parse_args()
    generated = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != generated:
            parser.error(f"{OUTPUT} is stale; run this script without --check")
        print("interleave schedule is up to date; both wave traversals have matching barriers")
    else:
        OUTPUT.write_text(generated)


if __name__ == "__main__":
    main()
