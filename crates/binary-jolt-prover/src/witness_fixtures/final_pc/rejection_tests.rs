use super::*;

#[test]
fn hole_fetch_is_rejected_at_the_validity_constraint() {
    for configuration in CONFIGURATIONS {
        let (statement, valid_preprocessing, mut witness, mut program) =
            fixture_with_program(Some(256), ProgramMode::Committed, configuration);
        // The 259 text rows fit 2^9 rows in every profile.
        assert_eq!(witness.bytecode().configuration(), configuration);
        assert_eq!(witness.layout.log_K_bytecode(), 9);
        let mut proof = prove(
            &valid_preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        let cycle = 200;
        program.retain(|instruction| {
            instruction.row().address != RAM_START_ADDRESS as usize + 4 * cycle
        });
        let bytecode = Arc::new(Bytecode::preprocess(&program, &witness.layout).unwrap());
        assert!(bytecode.rows()[cycle].variant.is_none());
        assert_eq!(
            Codec::for_configuration(configuration, bytecode.lowest_address(), bytecode.pc_base())
                .encode(&bytecode.rows()[cycle])
                .unwrap(),
            [0; 4]
        );
        let preprocessing = ProverPreprocessing::<WhirBits>::new(
            Arc::clone(&bytecode),
            vec![],
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            RAM_START_ADDRESS,
        )
        .unwrap();
        witness.bytecode = StaticBytecode::new(bytecode).unwrap();
        assert_eq!(
            witness.layout.bytecode_index(&witness.bits[cycle]),
            cycle as u64
        );
        let reader = narrow(&witness).reader();
        assert!(reader.parts(cycle).is_err());
        assert_eq!(reader.trace_words_into(0, &mut [[0; 8]; 256]), Err(cycle));
        // Bypass only the honest replay/fetch guard; the canonical invalid-row
        // assembly retains ControlResidual[0] = 1 for the verifier's zero-check.
        let mut fetched = witness.bytecode().rows()[cycle];
        fetched.pc = witness.bytecode().pc_at_index(cycle).unwrap();
        fetched.fall_through_pc = fetched.pc + 4;
        assert_eq!(fetched.pc, RAM_START_ADDRESS + 4 * cycle as u64);
        assert_eq!(
            fetched.fall_through_pc,
            RAM_START_ADDRESS + 4 * (cycle + 1) as u64
        );
        let lanes: Vec<_> = (0..256)
            .map(|index| {
                if index == cycle {
                    LaneWitness::compute(
                        &witness.layout,
                        &fetched,
                        &witness
                            .cycle_words(index)
                            .unwrap()
                            .base_words(false, witness.layout.inc(&witness.bits[index])),
                        &witness.bits[index],
                    )
                } else {
                    narrow(&witness).reader().lane(index).unwrap()
                }
            })
            .collect();
        assert_eq!(lanes[cycle].control_residual() & 1, 1);
        assert!(!lanes[cycle].lane_values().holds());
        forge_hole_fetch_prefix(&statement, &preprocessing, &witness, &lanes, &mut proof);
        match verify_bytes(&preprocessing, &statement, &proof).unwrap_err() {
            BinaryJoltVerifierError::Batch { batch, source } => {
                assert_eq!(batch, "spartan.outer", "{configuration:?}");
                assert!(matches!(
                    *source,
                    BinaryJoltVerifierError::TerminalMismatch {
                        batch: "spartan.outer"
                    }
                ));
            }
            error => panic!(
                "{configuration:?}: expected the hole's validity constraint to reject, got {error}"
            ),
        }
    }
}
