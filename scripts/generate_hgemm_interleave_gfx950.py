#!/usr/bin/env python3
"""Emit the fixed, phase-free gfx950 256x256x64 / 2x2-wave schedule.

All waves compute 00 -> 01 -> 10 -> 11. LDS reads and async global-to-LDS
instructions are interleaved with MFMA; the two K slots are unrolled together.
Only one schedule is supported, deliberately not an autotuner. The ordinary
barriers and vmcnt thresholds form a producer/reader lifetime contract; see
docs/hgemm_interleave_gfx950.md before changing either.
"""
import argparse
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / (
    "include/peak_gemm/kernel/detail/hgemm_interleave_gfx950.inc"
)
FM, FN, KS = 4, 4, 2
DMA_PER_HALF = 4


def load(operand, half, slot):
    return [
        f"ds_read_b128 %[{operand}{half}_{k}_{atom}], "
        f"%[{operand}p{k}] offset:{slot * 32768 + half * 16384 + atom * 2048}"
        for k in range(KS)
        for atom in range(FM if operand == "a" else FN)
    ]


def dma(operand, half, slot, second=False, word=None):
    # ga/gb include the fixed K lookahead and the logical half-row offset.
    # off1 is off0 + BK*sizeof(scalar_t), selecting the second tile in the pair.
    offset = "off1" if second else "off0"
    return [
        instruction
        for i in (range(DMA_PER_HALF) if word is None else [word])
        for instruction in (
            f"s_mov_b32 m0, %[ld{operand}{half}_{slot}_{i}]",
            f"buffer_load_dwordx4 %[g{operand}{half}_{i}], "
            f"%[{operand}r], %[{offset}] offen lds",
        )
    ]


def compute(quadrant, reads, slot, issue=None, waitcnt=None):
    """32 MFMA; front-pair independent LDS reads, then finish the MFMA list."""
    operations = []
    for step in range(FM * FN):
        m, n = (
            (step // FN, step % FN)
            if quadrant >= 2 else (step % FM, step // FM)
        )
        for k in range(KS):
            index = step * KS + k
            operations.append(
                f"v_mfma_f32_16x16x32_f16 %[c{quadrant}_{m}_{n}], "
                f"%[a{quadrant // 2}_{k}_{m}], %[b{quadrant % 2}_{k}_{n}], "
                f"%[c{quadrant}_{m}_{n}]"
            )
            if index < len(reads):
                operations.append(reads[index])
            if quadrant == 0 and index == 15:
                # Every wave retires its old LDS reads at this same barrier.
                # Slot0 also waits for next A0 (but leaves next B1/A1 in flight).
                operations += [
                    "s_waitcnt vmcnt(8) lgkmcnt(0)" if slot == 0
                    else "s_waitcnt lgkmcnt(0)",
                    "s_barrier",
                ]
            if issue:
                first = 16 if quadrant == 0 else 0 if quadrant == 3 else 8
                for word in range(DMA_PER_HALF):
                    if index == first + 2 * word:
                        operations += dma(*issue, word=word)
            if waitcnt is not None and index == 31:
                operations += [f"s_waitcnt vmcnt({waitcnt}) lgkmcnt(0)", "s_barrier"]
    assert len(reads) <= FM * FN * KS
    return operations


def pair(tail=False):
    result = ["s_add_u32 %[off1], %[off0], 128", "s_waitcnt lgkmcnt(0)"]
    # This A11 is not part of the prologue. It completes before its consumer.
    result += dma("a", 1, 1)
    result += compute(0, load("b", 1, 0), 0, None if tail else ("b", 0, 0, False))
    result += ["s_waitcnt lgkmcnt(0)"]
    result += compute(1, load("a", 1, 0), 0, None if tail else ("a", 0, 0, False))
    result += ["s_waitcnt lgkmcnt(0)"]
    result += compute(
        2, load("a", 0, 1), 0, None if tail else ("b", 1, 0, False),
        0 if tail else 12,
    )
    result += compute(3, load("b", 0, 1), 0, None if tail else ("a", 1, 0, True))
    result += ["s_waitcnt lgkmcnt(0)"]

    result += compute(0, load("b", 1, 1), 1, None if tail else ("b", 0, 1, True))
    result += ["s_waitcnt lgkmcnt(0)"]
    result += compute(1, load("a", 1, 1), 1, None if tail else ("a", 0, 1, True))
    result += ["s_waitcnt lgkmcnt(0)"]
    # The next pair's slot0 is ready, while slot1 B0/A0/B1 may remain in flight.
    # Its A0 readiness is checked at next pair's existing C00 barrier (vmcnt8).
    result += compute(2, [], 1, None if tail else ("b", 1, 1, True), 0 if tail else 12)
    result += compute(3, [] if tail else load("b", 0, 0) + load("a", 0, 0), 1)
    result += ["s_add_u32 %[iter], %[iter], 2", "s_add_u32 %[off0], %[off0], 256"]

    assert result.count("s_barrier") == 4
    assert sum(x.startswith("v_mfma") for x in result) == 256
    assert sum(x.startswith("buffer_load") for x in result) == (4 if tail else 32)
    assert sum(x.startswith("ds_read") for x in result) == (48 if tail else 64)
    assert not any(x.startswith("s_cbranch") for x in result)
    return result


def instructions():
    result = ["s_mov_b32 %[saved_m0], m0", "s_mov_b32 %[iter], 0", "s_mov_b32 %[off0], 0"]
    result += load("b", 0, 0) + load("a", 0, 0)
    result += [
        "s_sub_u32 %[limit], %[tiles], 2",
        "s_cmp_eq_u32 %[limit], 0",
        "s_cbranch_scc1 .Ltail_%=",
        ".Lloop_%=:",
    ]
    result += pair()
    result += ["s_cmp_lt_u32 %[iter], %[limit]", "s_cbranch_scc1 .Lloop_%=", ".Ltail_%=:"]
    result += pair(tail=True)
    result += [
        "s_waitcnt vmcnt(0) lgkmcnt(0)", "s_nop 15", "s_nop 15",
        "s_mov_b32 m0, %[saved_m0]",
    ]
    return result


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
        for half in range(2):
            for k in range(KS):
                for atom in range(count):
                    outputs.append((f"{op}{half}_{k}_{atom}", "=&v", f"{op}f[{half}][{k}][{atom}]"))
    outputs += [(n, "=&s", n) for n in ("iter", "off0", "saved_m0", "limit")]
    for op in ("a", "b"):
        for k in range(KS):
            outputs.append((f"{op}p{k}", "+v", f"{op}p[{k}]"))
    outputs.append(("off1", "=&s", "off1"))
    inputs = [(n, "s", n) for n in ("ar", "br", "lds", "tiles", "last")]
    for op in ("a", "b"):
        for half in range(2):
            for i in range(DMA_PER_HALF):
                inputs.append((f"g{op}{half}_{i}", "v", f"g{op}[{half}][{i}]"))
    for op in ("a", "b"):
        for half in range(2):
            for slot in range(2):
                for i in range(DMA_PER_HALF):
                    inputs.append((f"ld{op}{half}_{slot}_{i}", "s", f"ld{op}[{half}][{slot}][{i}]"))
    return outputs, inputs


def render():
    text = "// Generated by scripts/generate_hgemm_interleave_gfx950.py; do not edit.\nasm volatile(\n"
    for instruction in instructions():
        if instruction.startswith("v_mfma_f32_16x16x32_f16 "):
            text += '    PEAKGEMM_INTERLEAVE_MFMA " ' + instruction.split(" ", 1)[1] + '\\n\\t"\n'
        else:
            text += '    "' + instruction + '\\n\\t"\n'
    for values in operands():
        text += "    : " + ",\n      ".join(f'[{n}] "{c}" ({v})' for n, c, v in values) + "\n"
    return text + '    : "scc", "memory");\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the checked-in include is stale")
    args = parser.parse_args()
    generated = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != generated:
            parser.error(f"{OUTPUT} is stale; run this script without --check")
        print("interleave schedule is up to date; 2x2 waves, no phase offset")
    else:
        OUTPUT.write_text(generated)


if __name__ == "__main__":
    main()
