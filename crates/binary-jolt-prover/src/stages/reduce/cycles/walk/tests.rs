#![expect(
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::panic,
    reason = "time both provers on a fixed narrow trace"
)]

use super::*;
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, WitnessTraceRef};
use binary_jolt_arith::{mirror_target, Bytecode, Configuration, CycleFacts};
use binary_jolt_isa::{decode_instruction, Profile};
use binary_jolt_kernels::chunk_mirror::{ChunkMirrorCore, MirrorDigits};
use binary_jolt_kernels::chunk_product::{
    bytecode_weight, AddressProductCore, BytecodeWeightPlan, ChunkWeight, ChunkWeightTerm, EqTerm,
};
use binary_jolt_verifier::points::eq_index;
use jolt_sumcheck::ProveRounds;
use std::time::Instant;

// keep: (a) an exempt bytecode column still participates in the shared address product.
#[test]
fn exempt_cycle_walk_matches_standalone() {
    compare_walk::<14>(4);
}

// keep: (c) a shifted equality crosses block boundaries in a non-power-of-two dictionary.
#[test]
fn repeated_cycle_blocks_match_standalone() {
    compare_walk::<15>(3);
}

fn compare_walk<const LOG_T: usize>(period: u32) {
    let layout =
        Layout::from_admitted_widths(3, 5, 0, Configuration::RV64I, &[1, 2], &[3, 2]).unwrap();
    let mut instructions = vec![0x0040_006f; period as usize];
    instructions[period as usize - 1] = if period == 4 {
        0xff5f_f06f
    } else {
        0xff9f_f06f
    };
    let program = instructions
        .into_iter()
        .enumerate()
        .map(|(i, word)| decode_instruction(word, 4 * i as u64, false, &Profile::RV64I).unwrap())
        .collect::<Vec<_>>();
    let bytecode =
        StaticBytecode::new(Arc::new(Bytecode::preprocess(&program, &layout).unwrap())).unwrap();
    let facts = (0..1 << LOG_T)
        .map(|i| CycleFacts {
            bytecode_index: i % period,
            next_pc: 4 * u64::from((i + 1) % period),
            ..CycleFacts::default()
        })
        .collect::<Vec<_>>();
    let witness = BinaryJoltWitness::from_facts(layout.clone(), bytecode, &facts, vec![]).unwrap();
    let WitnessTraceRef::Narrow(trace) = witness.trace() else {
        panic!("small loop")
    };
    let (zero, one, x) = (F128::from_raw(0), F128::from_raw(1), F128::from_raw(7));
    let relation = ChunkMirror::new(&layout, &[x; 3], &[x; 5], &[x; 64], vec![x; LOG_T]).unwrap();
    let mu = (0..relation.chunks().len())
        .map(|i| F128::from_raw(i as u128 + 3))
        .collect::<Vec<_>>();
    assert_eq!(mu.len(), 5);
    let mut terms = std::array::from_fn(|_| ChunkWeightTerm::Eq {
        coefficient: one,
        point: vec![zero; LOG_T],
    });
    let source = if period == 4 { zero } else { x };
    terms[0] = ChunkWeightTerm::Eq {
        coefficient: one,
        point: vec![source; LOG_T],
    };
    terms[4] = ChunkWeightTerm::Next {
        coefficient: one,
        point: vec![source; LOG_T],
    };
    let bc_claim = bytecode_weight(LOG_T, terms.clone())
        .unwrap()
        .into_iter()
        .zip(&facts)
        .map(|(weight, fact)| weight * eq_index(&[x; 3], fact.bytecode_index as usize).unwrap())
        .sum::<F128>();
    let lanes = || {
        let mut state = BinaryProofState::for_witness(trace).unwrap();
        let _ = state.prepare_source().unwrap();
        let chunks = |bank: &[Chunk]| {
            bank.iter()
                .map(|&c| (c, vec![x; c.bits() as usize]))
                .collect::<Vec<_>>()
        };
        let bc = chunks(layout.bytecode_ra());
        let ram = chunks(layout.ram_ra());
        let bytecode = BytecodeLane {
            group: state.take_bytecode_group().unwrap(),
            points: bc.iter().map(|(_, p)| p.clone()).collect(),
            weight: BytecodeWeightPlan::new(LOG_T, terms.clone()).unwrap(),
        };
        let memory = RamLane {
            group: state.take_ram_group().unwrap(),
            points: ram.iter().map(|(_, p)| p.clone()).collect(),
            terms: [one, x]
                .map(|coefficient| EqTerm {
                    coefficient,
                    point: vec![x; LOG_T],
                    claim: coefficient * eq_index(&[x; 5], 0).unwrap(),
                })
                .into(),
        };
        let _ = state.cycle_walk.bytecode(bytecode, &bc);
        let _ = state.cycle_walk.ram(memory, &ram);
        state
    };
    let mut state = lanes();
    let mut reference = lanes();
    let start = Instant::now();
    assert!(form(&mut state, &layout, &relation, &mu).unwrap().is_some());
    let mut walk = state.cycle_walk.owner.take().unwrap().walk;
    assert_eq!(matches!(walk, Walk::Repeated(_)), period == 3);
    let mut shared = start.elapsed();
    let start = Instant::now();
    let CycleWalkLanes { bytecode, ram } = reference.take_cycle_walk_lanes().unwrap();
    let mut bc = AddressProductCore::new(
        bytecode.group,
        bytecode.points,
        ChunkWeight::Bytecode(bytecode.weight),
    )
    .unwrap()
    .with_memory_policy(RetainedMemoryPolicy::Retain);
    let mut ram = AddressProductCore::new(ram.group, ram.points, ChunkWeight::EqTerms(ram.terms))
        .unwrap()
        .with_memory_policy(RetainedMemoryPolicy::Retain);
    let (chunks, points): (Vec<_>, Vec<_>) = relation.chunks().iter().cloned().unzip();
    let digits = MirrorDigits::from_committed_rows(&chunks, 1 << LOG_T, witness.bits()).unwrap();
    let mut mirror = ChunkMirrorCore::new(digits, &points, mu.clone(), relation.r_3())
        .unwrap()
        .with_memory_policy(RetainedMemoryPolicy::Retain);
    let mut standalone = start.elapsed();
    let mut bind = None;
    let mut claims = [
        bc_claim,
        (one + x) * eq_index(&[x; 5], 0).unwrap(),
        points
            .iter()
            .zip(mu)
            .map(|(p, m)| mirror_target(p) * m)
            .sum(),
    ];
    for round in 0..LOG_T {
        let start = Instant::now();
        let actual = walk.prove_round(bind, round, claims[0], claims[2]).unwrap();
        shared += start.elapsed();
        let start = Instant::now();
        let expected = [
            bc.prove_round(bind, round, claims[0]).unwrap(),
            ram.prove_round(bind, round, claims[1]).unwrap(),
            mirror.prove_round(bind, round, claims[2]).unwrap(),
        ];
        standalone += start.elapsed();
        let r = F128::from_raw(23 + round as u128);
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.coefficients(), b.coefficients());
        }
        claims = actual.map(|p| p.evaluate(r));
        bind = Some(r);
    }
    let r = bind.unwrap();
    let values = walk.finish_rounds(r).unwrap();
    bc.finish_rounds(r).unwrap();
    ram.finish_rounds(r).unwrap();
    mirror.finish_rounds(r).unwrap();
    assert_eq!(values.bytecode, bc.final_values().unwrap());
    assert_eq!(values.ram, ram.final_values().unwrap());
    assert_eq!(values.mirror, mirror.final_values().unwrap());
    println!("log T {LOG_T} setup and rounds: shared {shared:?}, standalone {standalone:?}");
}
