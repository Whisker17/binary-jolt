use super::asm;
use binary_jolt_isa::PortCycle;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// Both invocations alias their A input and C output. The optional intervening
/// store makes the second invocation's first input differ from either snapshot.
pub fn guest(seed: i32, conflicting_store: bool) -> Vec<u8> {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::lui(18, 3),
        asm::add(10, 10, 18),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 0),
        asm::addi(22, 0, seed),
        asm::sd(10, 22, 0),
        asm::addi(22, 0, seed + 1),
        asm::sd(11, 22, 0),
        0xc200_200b,
    ];
    if conflicting_store {
        words.extend([asm::addi(22, 0, 29), asm::sd(10, 22, 0)]);
    }
    words.extend([0xc200_200b, asm::jolt_success()]);
    build_elf64(&words, &[], StrtabOrder::GnuLd)
}

/// Substitute the donor's pre-state and write deltas at the victim's cycle and addresses.
pub fn replace_prestate(victim: &mut PortCycle, donor: &PortCycle) {
    for (victim, donor) in victim.ports.iter_mut().zip(&donor.ports) {
        victim.pre_words.clone_from(&donor.pre_words);
        victim.xor_deltas.clone_from(&donor.xor_deltas);
    }
}
