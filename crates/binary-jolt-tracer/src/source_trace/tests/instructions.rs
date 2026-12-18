use super::*;

#[test]
fn alu() {
    // x5 = -1 and x6 = 1: signed comparisons differ from unsigned, and
    // ADDW/SUBW truncate before sign extension (RV64I sections 4.2 and 4.3).
    let register_cases = [
        (0x33, 0, 0, 0),
        (0x33, 0, 0x20, 0xffff_ffff_ffff_fffe),
        (0x33, 1, 0, 0xffff_ffff_ffff_fffe),
        (0x33, 2, 0, 1),
        (0x33, 3, 0, 0),
        (0x33, 4, 0, 0xffff_ffff_ffff_fffe),
        (0x33, 5, 0, 0x7fff_ffff_ffff_ffff),
        (0x33, 5, 0x20, u64::MAX),
        (0x33, 6, 0, u64::MAX),
        (0x33, 7, 0, 1),
        (0x3b, 0, 0, 0),
        (0x3b, 0, 0x20, 0xffff_ffff_ffff_fffe),
        (0x3b, 1, 0, 0xffff_ffff_ffff_fffe),
        (0x3b, 5, 0, 0x7fff_ffff),
        (0x3b, 5, 0x20, u64::MAX),
    ];
    for (opcode, funct3, funct7, result) in register_cases {
        for (rd, pre) in [(7, 0), (5, u64::MAX), (6, 1), (0, 0)] {
            let mut f = Fixture::new();
            f.addi(5, 0, 0, 0, -1, u64::MAX);
            f.addi(6, 0, 0, 0, 1, 1);
            f.emit(
                r(opcode, funct3, funct7, rd, 5, 6),
                registers(
                    Some((5, u64::MAX)),
                    Some((6, 1)),
                    Some((rd, pre, if rd == 0 { 0 } else { result })),
                ),
                RamAccess::NoOp,
            );
            f.halt();
            f.complete();
        }
    }
    let immediate_cases = [
        (0x13, 0, -2, 0xffff_ffff_ffff_fffd),
        (0x13, 2, -2, 0),
        (0x13, 3, -2, 0),
        (0x13, 4, -2, 1),
        (0x13, 6, -2, u64::MAX),
        (0x13, 7, -2, 0xffff_ffff_ffff_fffe),
        (0x13, 1, 31, 0xffff_ffff_8000_0000),
        (0x13, 1, 32, 0xffff_ffff_0000_0000),
        (0x13, 1, 63, 0x8000_0000_0000_0000),
        (0x13, 5, 31, 0x1_ffff_ffff),
        (0x13, 5, 32, 0xffff_ffff),
        (0x13, 5, 63, 1),
        (0x13, 5, 0x41f, u64::MAX),
        (0x13, 5, 0x420, u64::MAX),
        (0x13, 5, 0x43f, u64::MAX),
        (0x1b, 0, -2, 0xffff_ffff_ffff_fffd),
        (0x1b, 1, 31, 0xffff_ffff_8000_0000),
        (0x1b, 5, 31, 1),
        (0x1b, 5, 0x41f, u64::MAX),
    ];
    for (opcode, funct3, immediate, result) in immediate_cases {
        for (rd, pre) in [(0, 0), (5, u64::MAX), (7, 0)] {
            let mut f = Fixture::new();
            f.addi(5, 0, 0, 0, -1, u64::MAX);
            f.emit(
                i(opcode, funct3, rd, 5, immediate),
                registers(
                    Some((5, u64::MAX)),
                    None,
                    Some((rd, pre, if rd == 0 { 0 } else { result })),
                ),
                RamAccess::NoOp,
            );
            f.halt();
            f.complete();
        }
    }
    for (shift, left, right, left_w, right_w) in [
        (
            31,
            0xffff_ffff_8000_0000,
            0x1_ffff_ffff,
            0xffff_ffff_8000_0000,
            1,
        ),
        (32, 0xffff_ffff_0000_0000, 0xffff_ffff, u64::MAX, u64::MAX),
        (63, 0x8000_0000_0000_0000, 1, 0xffff_ffff_8000_0000, 1),
        (64, u64::MAX, u64::MAX, u64::MAX, u64::MAX),
    ] {
        for (opcode, funct3, funct7, result) in [
            (0x33, 1, 0, left),
            (0x33, 5, 0, right),
            (0x33, 5, 0x20, u64::MAX),
            (0x3b, 1, 0, left_w),
            (0x3b, 5, 0, right_w),
            (0x3b, 5, 0x20, u64::MAX),
        ] {
            let mut f = Fixture::new();
            f.addi(5, 0, 0, 0, -1, u64::MAX);
            f.addi(6, 0, 0, 0, shift, shift as u64);
            f.emit(
                r(opcode, funct3, funct7, 7, 5, 6),
                registers(
                    Some((5, u64::MAX)),
                    Some((6, shift as u64)),
                    Some((7, 0, result)),
                ),
                RamAccess::NoOp,
            );
            f.halt();
            f.complete();
        }
    }
    for (opcode, funct3, funct7, result) in [
        (0x33, 0, 0, 6),
        (0x33, 0, 0x20, 0),
        (0x33, 1, 0, 24),
        (0x33, 2, 0, 0),
        (0x33, 3, 0, 0),
        (0x33, 4, 0, 0),
        (0x33, 5, 0, 0),
        (0x33, 5, 0x20, 0),
        (0x33, 6, 0, 3),
        (0x33, 7, 0, 3),
        (0x3b, 0, 0, 6),
        (0x3b, 0, 0x20, 0),
        (0x3b, 1, 0, 24),
        (0x3b, 5, 0, 0),
        (0x3b, 5, 0x20, 0),
    ] {
        let mut f = Fixture::new();
        f.addi(5, 0, 0, 0, 3, 3);
        f.emit(
            r(opcode, funct3, funct7, 5, 5, 5),
            registers(Some((5, 3)), Some((5, 3)), Some((5, 3, result))),
            RamAccess::NoOp,
        );
        f.halt();
        f.complete();
    }
    for (immediate, result) in [(1, 0xffff_ffff_8000_0000), (-1, 0x7fff_fffe)] {
        let mut f = Fixture::new();
        f.emit(
            0x8000_02b7,
            registers(None, None, Some((5, 0, 0xffff_ffff_8000_0000))),
            RamAccess::NoOp,
        );
        f.addi(
            5,
            5,
            0xffff_ffff_8000_0000,
            0xffff_ffff_8000_0000,
            -1,
            0xffff_ffff_7fff_ffff,
        );
        f.emit(
            i(0x1b, 0, 5, 5, immediate),
            registers(
                Some((5, 0xffff_ffff_7fff_ffff)),
                None,
                Some((5, 0xffff_ffff_7fff_ffff, result)),
            ),
            RamAccess::NoOp,
        );
        f.halt();
        f.complete();
    }
}

#[test]
fn upper() {
    let mut f = Fixture::new();
    for (word, value) in [
        (0x1234_52b7, 0x1234_5000),
        (0x8000_0337, 0xffff_ffff_8000_0000),
    ] {
        let rd = if word == 0x1234_52b7 { 5 } else { 6 };
        f.emit(
            word,
            registers(None, None, Some((rd, 0, value))),
            RamAccess::NoOp,
        );
    }
    f.emit(
        0x1234_5397,
        registers(None, None, Some((7, 0, 0x9234_5008))),
        RamAccess::NoOp,
    );
    f.emit(
        0x8000_0417,
        registers(None, None, Some((8, 0, 12))),
        RamAccess::NoOp,
    );
    f.halt();
    f.complete();
}

#[test]
fn branches() {
    for (left_imm, left, right_imm, right, cases) in [
        (
            -1,
            u64::MAX,
            1,
            1,
            [
                (0, false),
                (1, true),
                (4, true),
                (5, false),
                (6, false),
                (7, true),
            ],
        ),
        (
            0,
            0,
            -1,
            u64::MAX,
            [
                (0, false),
                (1, true),
                (4, false),
                (5, true),
                (6, true),
                (7, false),
            ],
        ),
        (
            1,
            1,
            1,
            1,
            [
                (0, true),
                (1, false),
                (4, false),
                (5, true),
                (6, false),
                (7, true),
            ],
        ),
    ] {
        for (funct3, taken) in cases {
            for backwards in [false, true] {
                let mut f = Fixture::new();
                f.addi(5, 0, 0, 0, left_imm, left);
                f.addi(6, 0, 0, 0, right_imm, right);
                if backwards {
                    f.emit_to(
                        j(0, 8),
                        registers(None, None, Some((0, 0, 0))),
                        RamAccess::NoOp,
                        ENTRY + 16,
                    );
                    f.words.push(HALT);
                    f.emit_to(
                        b(funct3, 5, 6, -4),
                        registers(Some((5, left)), Some((6, right)), None),
                        RamAccess::NoOp,
                        if taken { ENTRY + 12 } else { ENTRY + 20 },
                    );
                    if !taken {
                        f.halt();
                    }
                } else {
                    let pc = f.pc();
                    f.emit_to(
                        b(funct3, 5, 6, 8),
                        registers(Some((5, left)), Some((6, right)), None),
                        RamAccess::NoOp,
                        pc + if taken { 8 } else { 4 },
                    );
                    if taken {
                        f.words.push(i(0x13, 0, 7, 0, 99));
                    } else {
                        f.addi(7, 0, 0, 0, 99, 99);
                    }
                    f.halt();
                }
                f.complete();
            }
            let mut f = Fixture::new();
            f.addi(5, 0, 0, 0, left_imm, left);
            f.addi(6, 0, 0, 0, right_imm, right);
            let pc = f.pc();
            f.emit_to(
                b(funct3, 5, 6, 2),
                registers(Some((5, left)), Some((6, right)), None),
                RamAccess::NoOp,
                if taken { pc + 2 } else { pc + 4 },
            );
            f.halt();
            if taken {
                f.error(SourceTraceError::PcOutsideProgram { pc: pc + 2 });
            } else {
                f.complete();
            }
        }
    }
    for (funct3, taken) in [
        (0, true),
        (1, false),
        (4, false),
        (5, true),
        (6, false),
        (7, true),
    ] {
        let mut f = Fixture::new();
        f.addi(5, 0, 0, 0, -1, u64::MAX);
        let pc = f.pc();
        f.emit_to(
            b(funct3, 5, 5, 0),
            registers(Some((5, u64::MAX)), Some((5, u64::MAX)), None),
            RamAccess::NoOp,
            if taken { pc } else { pc + 4 },
        );
        f.halt();
        if taken {
            f.backend_error(SourceTraceError::EndedWithoutHalt { pc });
        } else {
            f.complete();
        }
    }
    for (funct3, taken) in [
        (0, false),
        (1, true),
        (4, true),
        (5, false),
        (6, false),
        (7, true),
    ] {
        let mut f = Fixture::new();
        f.emit(
            0x8000_02b7,
            registers(None, None, Some((5, 0, 0xffff_ffff_8000_0000))),
            RamAccess::NoOp,
        );
        f.emit(
            i(0x13, 1, 5, 5, 32),
            registers(
                Some((5, 0xffff_ffff_8000_0000)),
                None,
                Some((5, 0xffff_ffff_8000_0000, 0x8000_0000_0000_0000)),
            ),
            RamAccess::NoOp,
        );
        f.addi(6, 0, 0, 0, -1, u64::MAX);
        f.emit(
            i(0x13, 5, 6, 6, 1),
            registers(
                Some((6, u64::MAX)),
                None,
                Some((6, u64::MAX, 0x7fff_ffff_ffff_ffff)),
            ),
            RamAccess::NoOp,
        );
        f.emit_to(
            b(funct3, 5, 6, 8),
            registers(
                Some((5, 0x8000_0000_0000_0000)),
                Some((6, 0x7fff_ffff_ffff_ffff)),
                None,
            ),
            RamAccess::NoOp,
            if taken { ENTRY + 24 } else { ENTRY + 20 },
        );
        if taken {
            f.words.push(i(0x13, 0, 7, 0, 99));
        } else {
            f.addi(7, 0, 0, 0, 99, 99);
        }
        f.halt();
        f.complete();
    }
}

#[test]
fn jumps() {
    for rd in [0, 7] {
        let mut f = Fixture::new();
        f.emit_to(
            j(rd, 8),
            registers(
                None,
                None,
                Some((rd, 0, if rd == 0 { 0 } else { ENTRY + 4 })),
            ),
            RamAccess::NoOp,
            ENTRY + 8,
        );
        f.words.push(0x0000_0073);
        f.halt();
        f.complete();
    }
    for (rd, odd) in [(0, false), (5, false), (5, true)] {
        let mut f = Fixture::new();
        let target = ENTRY + 24;
        f.address(5, target + u64::from(odd));
        f.emit_to(
            i(0x67, 0, rd, 5, 0),
            registers(
                Some((5, target + u64::from(odd))),
                None,
                Some((
                    rd,
                    if rd == 5 { target + u64::from(odd) } else { 0 },
                    if rd == 0 { 0 } else { ENTRY + 20 },
                )),
            ),
            RamAccess::NoOp,
            target,
        );
        f.words.push(0x0000_0073);
        f.halt();
        f.complete();
    }
    let mut f = Fixture::new();
    f.words.extend([j(0, 2), HALT]);
    f.error(SourceTraceError::PcOutsideProgram { pc: ENTRY + 2 });
    let mut f = Fixture::new();
    f.address(5, ENTRY + 22);
    f.words.extend([i(0x67, 0, 0, 5, 0), HALT]);
    f.error(SourceTraceError::PcOutsideProgram { pc: ENTRY + 22 });
}
