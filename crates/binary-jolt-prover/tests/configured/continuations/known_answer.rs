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
                    0xc32e_e071_97ed_5098_b3e9_8ad3_cfcf_3e6d,
                    0x7acd_6953_b2b9_0ffd_a268_06b4_21b4_faae,
                ][..],
                &[
                    0x94ba_4020_67fc_d803_724b_e835_4ae8_c47b,
                    0x9265_92f3_ae60_632e_785b_f6da_61df_ad96,
                    0x77a3_b7f8_810e_e5fc_057c_8f0e_a083_a70e,
                ][..],
            ],
            0xba45_25dc_8a6d_b818_b82b_4c60_0fd4_a508,
        ),
        (
            ProgramMode::Committed,
            [
                &[
                    0x7569_3b1e_c579_8ba9_3830_868a_9864_443d,
                    0x45df_df78_c284_4f07_1a97_2a7d_193a_2c39,
                ][..],
                &[
                    0x0f45_0394_41b8_1587_c9c9_c9e4_0b4a_426b,
                    0x56f4_a560_2778_bed0_7b8a_f2c1_d967_6b5d,
                    0x1c45_d16c_4f25_f8a1_136c_350f_263b_6bfd,
                ][..],
            ],
            0x0d6b_e8e2_dae9_a3f8_44c6_a234_583e_887e,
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
