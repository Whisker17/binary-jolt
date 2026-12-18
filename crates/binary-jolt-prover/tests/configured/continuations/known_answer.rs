use super::super::continuation_gf::field_program;
use super::{collect_pad_chunks, prove, traced_fixture, zicclsm};
use crate::wire;
use binary_jolt_arith::{Addon, TraceExponent};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_verifier::{continuation::Continuation, program::ProgramMode, whir::WhirBits};

// keep: (d) pins bytecode round messages and the address opening at the partial PAD cut.
#[test]
fn field_pair_pad_bytecode_known_answer() {
    let configuration = zicclsm().with(Addon::Xgf128);
    let traced = field_program(configuration, 8);
    let statement = traced.statement.clone();
    let trace = TraceExponent::literal::<6>();
    let last = traced
        .execution
        .facts
        .iter()
        .position(|fact| fact.next_pc == traced.execution.final_pc())
        .unwrap();
    let facts = traced.execution.facts.get(..=last).unwrap();
    let cases = [
        (
            ProgramMode::Public,
            [
                &[
                    0x081c_d69d_669d_0b2c_a83f_8f9a_1f42_76e6,
                    0x9d0f_a4ed_20b0_9681_6955_0083_c5c6_21b9,
                ][..],
                &[
                    0xe996_f4ab_521e_75af_d005_462b_d318_d9d9,
                    0xf5ed_8678_947d_5ab7_fb4d_f55a_b42f_964f,
                    0xeebf_6389_6459_5f63_c251_d25b_dab6_5250,
                ][..],
            ],
            0xea8a_88d1_ef33_7e3e_ccbf_047f_61fd_339e,
        ),
        (
            ProgramMode::Committed,
            [
                &[
                    0xc999_1070_b729_dffd_0264_bef7_956a_9c13,
                    0x539e_c788_46bd_ed7c_8b17_5235_5e84_8691,
                ][..],
                &[
                    0xbe4b_11ba_6ed7_5052_c6c7_3720_af41_d870,
                    0xc690_3866_49ab_a06c_3e7d_2245_7741_beb3,
                    0xf826_c17f_962f_340e_99dc_513a_f78a_9179,
                ][..],
            ],
            0xeba5_dd53_0324_af39_5243_5cf2_d143_730a,
        ),
    ];
    let backend = BinaryJoltBackend::optimized();
    let mut observed = Vec::new();
    let mut expected = Vec::new();
    for (mode, [first, last], address) in cases {
        let (preprocessing, _) = traced_fixture::<WhirBits>(&traced, mode);
        let prepared = collect_pad_chunks(&preprocessing, &statement, trace, facts);
        let chunk = prepared.chunks.into_iter().next().unwrap();
        assert!(chunk
            .statement
            .continuation
            .as_ref()
            .and_then(Continuation::t_c)
            .is_some_and(|rows| rows < trace.cycles() as u64));
        assert_eq!(chunk.witness.final_pc(), traced.bytecode.pad_pc().unwrap());
        let (proof, items) = wire::capture(|| {
            prove(&preprocessing, &chunk.statement, &chunk.witness, &backend).unwrap()
        });
        let rounds: Vec<_> = wire::ranges(&items, "memory.bytecode", "fields").collect();
        assert_eq!(rounds.len(), 8);
        let coefficients = |index: usize| {
            wire::values(&proof, rounds.get(index).unwrap().clone())
                .into_iter()
                .map(|v| v.to_raw())
                .collect::<Vec<_>>()
        };
        let address_claim = wire::outputs(&proof, &items, "memory.bytecode")
            .first()
            .unwrap()
            .to_raw();
        observed.push((mode, [coefficients(0), coefficients(7)], address_claim));
        expected.push((mode, [first.to_vec(), last.to_vec()], address));
    }
    assert_eq!(observed, expected, "field-pair PAD bytecode messages");
}
