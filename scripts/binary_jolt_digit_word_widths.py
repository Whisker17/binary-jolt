"""Digit-word form of the decoded cycle over the admitted layouts.

Every trace occupies sheet 0. The decoded row is narrow when
b + a + 9 + |q_V| <= 64.
"""
from binary_jolt_ra_layout import SPEC_DOMAIN, choose_layout


def main():
    for b_max, a_min, expected, expected_wide in ((28, 5, 784, 66), (28, 6, 756, 66),
                                                (27, 6, 729, 55)):
        layouts = [(b, a) for b in SPEC_DOMAIN.bytecode_exponents if b <= b_max
                   for a in SPEC_DOMAIN.ram_exponents if a >= a_min]
        assert len(layouts) == expected
        assert all(choose_layout(b, a).p_t == 1 for b, a in layouts)
        wide = sum(b + a > 49 for b, a in layouts)
        assert wide == expected_wide
        top = max(b + a for b, a in layouts)
        print(f"b <= {b_max}, a >= {a_min}: {len(layouts)} layouts, all width 8; "
              f"max b + a = {top}; {wide} wide, {len(layouts) - wide} narrow")
    layout = choose_layout(28, 32)
    assert not layout.gaps
    print(f"(28, 32): {layout.used} occupied columns, {28 + 32 + 15} digit bits")


if __name__ == "__main__":
    main()
