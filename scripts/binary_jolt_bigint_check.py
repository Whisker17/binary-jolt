#!/usr/bin/env python3
"""Check the ten fixed-modulus Xbigint classes: five prime slots, MULMOD and INVMOD."""

import argparse
import itertools
import json

# Slots 0 and 1 match SEC 2 v2 §2.4.1. The remaining rows are the published
# P-256 and BN254 constants.
MODULI = (
    ("secp256k1 p", 256, 2**256 - 2**32 - 977),
    ("secp256k1 n", 256, 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141),
    ("P-256 p", 256, 2**256 - 2**224 + 2**192 + 2**96 - 1),
    ("P-256 n", 256, 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551),
    ("BN254 p", 256, 0x30644E72E131A029B85045B68181585D97816A916871CA8D3C208C16D87CFD47),
)

# Per prime slot: the MULMOD and INVMOD quotient widths, their main-row D, and
# the common guard D.
DESIGN_TABLE = ((257, 256, 513, 512, 257),) * 4 + ((259, 256, 513, 512, 257),)


def class_row(slot, name, width, modulus, inverse):
    maximum = (1 << width) - 1
    if inverse:
        slack_bits = quotient_bits = width
        widths = dict(B=width, C=width)

        def main(row):
            return row["C"] * row["B"] - modulus * row["Q"] - 1

        dummy = dict(B=1, C=1)
    else:
        slack_bits = (modulus - 1).bit_length()
        quotient_bits = 2 * width - modulus.bit_length() + 1
        widths = dict(A=width, B=width, C=width)

        def main(row):
            return row["A"] * row["B"] - modulus * row["Q"] - row["C"]

        dummy = dict(A=0, B=0, C=0)
        assert (maximum * maximum // modulus).bit_length() <= quotient_bits

    widths.update(S=slack_bits, Q=quotient_bits)
    dummy.update(S=modulus - 1 - dummy["C"], Q=0)

    def guard(row):
        return modulus - 1 - row["C"] - row["S"]

    # Evaluate each relation directly at the vertices of its box. It is affine
    # in each individual view, so a vertex attains each extreme, and the
    # residuals at the vertices determine the relation.
    corners = [dict(zip(widths, row))
               for row in itertools.product(*((0, (1 << bits) - 1) for bits in widths.values()))]
    main_residuals, guard_residuals = ([evaluate(row) for row in corners] for evaluate in (main, guard))

    assert all(0 <= dummy[name] < 1 << bits for name, bits in widths.items())
    assert main(dummy) == guard(dummy) == 0
    main_interval, guard_interval = ((min(residuals), max(residuals))
                                     for residuals in (main_residuals, guard_residuals))
    main_d, guard_d = (max(map(abs, bounds)).bit_length()
                       for bounds in (main_interval, guard_interval))
    return dict(
        slot=slot, modulus_name=name, modulus=hex(modulus),
        modulus_words=[hex(modulus >> 64 * word & (1 << 64) - 1) for word in range(width // 64)],
        op="INVMOD" if inverse else "MULMOD", width=width,
        logical_bits=sum(widths.values()), advice_bits=slack_bits + quotient_bits,
        slack_bits=slack_bits, quotient_bits=quotient_bits,
        main_D=main_d, guard_D=guard_d, D=max(main_d, guard_d),
        main_interval=list(map(hex, main_interval)),
        guard_interval=list(map(hex, guard_interval)),
        dummy={view: hex(value) for view, value in dummy.items()},
        corners=[dict(views={view: hex(value) for view, value in row.items()},
                      main=hex(main_residual), guard=hex(guard_residual))
                 for row, main_residual, guard_residual
                 in zip(corners, main_residuals, guard_residuals)],
    )


def check():
    rows = []
    for slot, (name, width, modulus) in enumerate(MODULI):
        mul, inv = [class_row(slot, name, width, modulus, inverse)
                    for inverse in (False, True)]
        summary = (mul["quotient_bits"], inv["quotient_bits"], mul["main_D"],
                   inv["main_D"], mul["guard_D"])
        assert summary == DESIGN_TABLE[slot], (name, summary)
        assert mul["guard_D"] == inv["guard_D"]
        assert mul["advice_bits"] == 2 * width + 1 and inv["advice_bits"] == 2 * width
        rows.extend((mul, inv))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true",
                        help="emit exact bounds, dummies and vertex residuals as JSON")
    args = parser.parse_args()
    rows = check()
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("| Slot | Modulus | Op | w | S | Q | Main D | Guard D | D | Advice | Logical |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print("| {slot} | {modulus_name} | {op} | {width} | {slack_bits} |"
              " {quotient_bits} | {main_D} | {guard_D} | {D} | {advice_bits} | {logical_bits} |"
              .format(**row))

    print("\nExact signed bounds and dummies (hexadecimal)\n")
    for row in rows:
        dummy = ", ".join(f"{view}={value}" for view, value in row["dummy"].items())
        print(f'- {row["modulus_name"]} {row["op"]}: '
              f'main `[{", ".join(row["main_interval"])}]`, '
              f'guard `[{", ".join(row["guard_interval"])}]`, dummy `{dummy}`')


if __name__ == "__main__":
    main()
