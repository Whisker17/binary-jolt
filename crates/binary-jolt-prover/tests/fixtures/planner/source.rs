//! Executable RV64 instruction source for the mixed-family planner workload.

use super::{asm, fixture};
use binary_jolt_isa::INSTRUCTION_BYTES;

#[derive(Clone, Copy)]
pub enum Implementation {
    Families,
    Software,
}

/// The eight-byte public input is the iteration count. Each iteration adds 266
/// to the public output; filler inserts RV64I ADDIs to vary family density.
pub fn words(implementation: Implementation, filler: usize) -> Vec<u32> {
    let mut program = Emitter(vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::ld(22, 20, -24),
        asm::addi(23, 0, 0),
    ]);
    let empty = program.reserve();
    let start = program.0.len();
    program
        .0
        .extend([asm::addi(10, 0, -13), asm::addi(11, 0, 7)]);
    match implementation {
        Implementation::Families => program.0.extend([
            fixture::binary_word(0x33, 1, 0, 12, 10, 11), // MUL
            fixture::binary_word(0x33, 1, 1, 13, 10, 11), // MULH
            fixture::binary_word(0x33, 1, 4, 14, 10, 11), // DIV
            fixture::binary_word(0x33, 1, 6, 15, 10, 11), // REM
        ]),
        Implementation::Software => program.integer(),
    }
    program.0.push(asm::addi(16, 0, 13));
    match implementation {
        Implementation::Families => program.0.push(fixture::binary_word(0x33, 5, 1, 17, 16, 11)),
        Implementation::Software => program.carryless(),
    }
    program.0.extend([
        asm::addi(2, 0, 13),
        asm::addi(3, 0, 1),
        asm::addi(4, 0, 7),
        asm::addi(5, 0, 2),
    ]);
    match implementation {
        Implementation::Families => program.0.push(fixture::binary_word(0xb, 0x60, 0, 8, 2, 4)),
        Implementation::Software => program.gf128(),
    }
    for result in [12, 13, 14, 15, 17, 8, 9] {
        program.0.push(asm::add(23, 23, result));
    }
    program
        .0
        .extend(std::iter::repeat_n(asm::addi(0, 0, 0), filler));
    program.0.push(asm::addi(22, 22, -1));
    let again = program.reserve();
    program.branch(again, start, asm::bne, 22, 0);
    let finish = program.0.len();
    program.branch(empty, finish, asm::beq, 22, 0);
    program
        .0
        .extend([asm::sd(20, 23, -16), asm::jolt_success()]);
    program.0
}

struct Emitter(Vec<u32>);

impl Emitter {
    fn reserve(&mut self) -> usize {
        let index = self.0.len();
        self.0.push(asm::addi(0, 0, 0));
        index
    }

    fn branch(
        &mut self,
        from: usize,
        to: usize,
        instruction: fn(u8, u8, i32) -> u32,
        a: u8,
        b: u8,
    ) {
        self.0[from] = instruction(a, b, (to as i32 - from as i32) * INSTRUCTION_BYTES as i32);
    }

    fn integer(&mut self) {
        // Unsigned 128-bit shift/add, followed by the signed high-half correction.
        self.0.extend([
            asm::addi(2, 10, 0),
            asm::addi(3, 0, 0),
            asm::addi(4, 11, 0),
            asm::addi(12, 0, 0),
            asm::addi(13, 0, 0),
        ]);
        let start = self.0.len();
        self.0.push(asm::andi(6, 4, 1));
        let skip = self.reserve();
        self.0.extend([
            asm::addi(7, 12, 0),
            asm::add(12, 12, 2),
            asm::sltu(6, 12, 7),
            asm::add(13, 13, 3),
            asm::add(13, 13, 6),
        ]);
        let next = self.0.len();
        self.branch(skip, next, asm::beq, 6, 0);
        self.0.extend([
            asm::srli(6, 2, 63),
            asm::slli(3, 3, 1),
            asm::or(3, 3, 6),
            asm::slli(2, 2, 1),
            asm::srli(4, 4, 1),
        ]);
        let again = self.reserve();
        self.branch(again, start, asm::bne, 4, 0);
        self.0.extend([
            asm::srai(6, 10, 63),
            asm::and(6, 6, 11),
            asm::sub(13, 13, 6),
            asm::sub(15, 0, 10),
            asm::addi(14, 0, 0),
        ]);
        // Positive-magnitude division, then restore this workload's negative sign.
        let start = self.0.len();
        let finish = self.reserve();
        self.0.extend([asm::sub(15, 15, 11), asm::addi(14, 14, 1)]);
        let again = self.reserve();
        self.branch(again, start, asm::bgeu, 0, 0);
        let end = self.0.len();
        self.branch(finish, end, asm::bltu, 15, 11);
        self.0.extend([asm::sub(14, 0, 14), asm::sub(15, 0, 15)]);
    }

    fn carryless(&mut self) {
        self.0.extend([
            asm::addi(2, 16, 0),
            asm::addi(3, 11, 0),
            asm::addi(17, 0, 0),
        ]);
        let start = self.0.len();
        self.0.push(asm::andi(6, 3, 1));
        let skip = self.reserve();
        self.0.push(asm::xor(17, 17, 2));
        let next = self.0.len();
        self.branch(skip, next, asm::beq, 6, 0);
        self.0.extend([asm::slli(2, 2, 1), asm::srli(3, 3, 1)]);
        let again = self.reserve();
        self.branch(again, start, asm::bne, 3, 0);
    }

    fn gf128(&mut self) {
        // Little-endian polynomial basis modulo x^128 + x^7 + x^2 + x + 1.
        self.0.extend([asm::addi(8, 0, 0), asm::addi(9, 0, 0)]);
        let start = self.0.len();
        self.0.push(asm::andi(6, 4, 1));
        let skip = self.reserve();
        self.0.extend([asm::xor(8, 8, 2), asm::xor(9, 9, 3)]);
        let next = self.0.len();
        self.branch(skip, next, asm::beq, 6, 0);
        self.0.extend([
            asm::srli(6, 3, 63),
            asm::srli(7, 2, 63),
            asm::slli(3, 3, 1),
            asm::or(3, 3, 7),
            asm::slli(2, 2, 1),
        ]);
        let no_reduce = self.reserve();
        self.0.push(asm::xori(2, 2, 0x87));
        let next = self.0.len();
        self.branch(no_reduce, next, asm::beq, 6, 0);
        self.0.extend([
            asm::srli(4, 4, 1),
            asm::slli(7, 5, 63),
            asm::or(4, 4, 7),
            asm::srli(5, 5, 1),
            asm::or(6, 4, 5),
        ]);
        let again = self.reserve();
        self.branch(again, start, asm::bne, 6, 0);
    }
}
