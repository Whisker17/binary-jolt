use super::{
    admit_owned_with_base_in_pool, run_in_pool, AdmissionRows, Basis, IntegerAdmission,
    WitnessAdmission,
};
use crate::{
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    plane::{BinaryJoltWitness, TraceRef, WitnessTrace},
    prover::{advice::AdviceReplay, ProverPreprocessing},
};
use binary_jolt_pcs::release_large_slabs;
use binary_jolt_verifier::{
    advice::{AdviceError, CheckedAdvisedExecution},
    continuation::Continuation,
    statement::{CheckedInputs, Statement},
};
use rayon::ThreadPool;
use std::sync::Arc;

impl WitnessAdmission {
    /// Admits an owned narrow witness in place, reusing its `BitsRow` slab
    /// whenever the committed table height matches and the buffer is unique.
    pub(super) fn with_rows_owned<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: BinaryJoltWitness,
        storage: AdmissionRows,
        purpose: IntegerAdmission<'_>,
    ) -> Result<(CheckedInputs<'a, S>, BinaryJoltWitness, Self), BinaryJoltProverError> {
        Self::with_rows_owned_in_pool(preprocessing, statement, witness, storage, purpose, None)
    }

    fn with_rows_owned_in_pool<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        mut witness: BinaryJoltWitness,
        storage: AdmissionRows,
        purpose: IntegerAdmission<'_>,
        pool: Option<&ThreadPool>,
    ) -> Result<(CheckedInputs<'a, S>, BinaryJoltWitness, Self), BinaryJoltProverError> {
        let can_reuse_in_place = Arc::strong_count(witness.bits()) == 1;
        let ((checked, log_K_ram, _trace, mut family), selection, preallocated_rows) =
            admit_owned_with_base_in_pool(
                preprocessing,
                statement,
                &witness,
                purpose,
                storage,
                pool,
                can_reuse_in_place,
            )?;
        let original_layout = witness.layout.clone();
        let layout_changed = original_layout != *checked.layout();
        let cycles = witness.cycle_count();
        let native_rows = cycles << original_layout.log_sheets();
        let basis = Basis::of(preprocessing)?;

        if let Some(mut fam) = family.take() {
            let preserve_native_bits = matches!(storage, AdmissionRows::PreflightedNative)
                && !checked.layout().configuration().xbigint()
                && !layout_changed;
            if preserve_native_bits {
                let rows = {
                    let WitnessTrace::Narrow(packed) = &witness.trace else {
                        return Err(BinaryJoltProverError::OutputLayoutMismatch);
                    };
                    let trace = TraceRef::new(witness.view(), packed);
                    fam.committed_trace(trace, checked.families())?
                };
                let admission = Self {
                    statement: statement.clone(),
                    advice_digest: None,
                    witness: witness.id.clone(),
                    basis,
                    log_K_ram,
                    selection,
                    relaid: None,
                    family: Some((fam, rows)),
                    #[cfg(feature = "test-utils")]
                    recoded_from: None,
                };
                return Ok((checked, witness, admission));
            }
            let rows_needed = (1_usize << checked.families().log_T())
                << checked.families().placement().log_committed_sheets();
            let dest_native_rows = cycles << checked.layout().log_sheets();
            fam.detach_bigint_bits();
            let (mut owned, has_replayed_words, has_family_columns) = witness.bits.take_backing();
            let keep_supplied_native = !has_replayed_words && rows_needed > dest_native_rows;
            let saved_supplied = keep_supplied_native.then(|| Arc::clone(&owned));
            let rows = if let Some(base) = preallocated_rows {
                if let Some(slice) = Arc::get_mut(&mut owned) {
                    release_large_slabs(&mut [], &mut [slice]);
                }
                drop(owned);
                let families = checked.families();
                run_in_pool(pool, "witness admission commit", || {
                    fam.write_committed_rows_traced(base.rows, families, base.rectangles_clear)
                })??
            } else {
                let WitnessTrace::Narrow(packed) = &witness.trace else {
                    return Err(BinaryJoltProverError::OutputLayoutMismatch);
                };
                let trace = TraceRef::new(witness.view(), packed);
                let families = checked.families();
                run_in_pool(pool, "witness admission commit", || {
                    fam.committed_trace_owned(
                        trace,
                        owned,
                        has_replayed_words,
                        has_family_columns,
                        families,
                    )
                })??
            };
            let wrote_family =
                !fam.is_noop_for(checked.families()) || rows.len() > dest_native_rows;
            let mut recoded = false;
            let mut relaid_admission = None;
            if let Some(supplied) = saved_supplied {
                witness.bits.restore(supplied, false, false);
                if layout_changed {
                    let WitnessTrace::Narrow(packed) = &witness.trace else {
                        return Err(BinaryJoltProverError::OutputLayoutMismatch);
                    };
                    relaid_admission = TraceRef::new(witness.view(), packed)
                        .with_relayout_rows(checked.layout(), Arc::clone(&rows))?;
                }
            } else {
                if layout_changed {
                    let relaid = {
                        let WitnessTrace::Narrow(packed) = &witness.trace else {
                            return Err(BinaryJoltProverError::OutputLayoutMismatch);
                        };
                        TraceRef::new(witness.view(), packed)
                            .with_relayout_rows(checked.layout(), Arc::clone(&rows))?
                    };
                    if let Some(relaid) = relaid {
                        witness = relaid.into_witness(witness)?;
                        recoded = true;
                    }
                }
                witness.bits.restore(
                    Arc::clone(&rows),
                    has_replayed_words,
                    has_family_columns || wrote_family,
                );
                if !recoded {
                    witness.id = witness.id.renewed();
                }
                tracing::info!(target: "continuation.resources", owner = "witness_bits", bytes = 0usize);
            }
            fam.bind_bigint_witness(&witness);
            let admission = Self {
                statement: statement.clone(),
                advice_digest: None,
                witness: witness.id.clone(),
                basis,
                log_K_ram,
                selection,
                relaid: relaid_admission,
                family: Some((fam, rows)),
                #[cfg(feature = "test-utils")]
                recoded_from: recoded.then_some(original_layout),
            };
            return Ok((checked, witness, admission));
        }

        #[cfg(feature = "test-utils")]
        let mut recoded = false;
        if layout_changed {
            let (mut owned, has_replayed_words, has_family_columns) = witness.bits.take_backing();
            let relaid = {
                let WitnessTrace::Narrow(packed) = &witness.trace else {
                    return Err(BinaryJoltProverError::OutputLayoutMismatch);
                };
                let trace = TraceRef::new(witness.view(), packed);
                let rows = if owned.len() == cycles {
                    if let Some(slice) = Arc::get_mut(&mut owned) {
                        trace.recode_in_place(checked.layout(), slice, has_replayed_words)?;
                        owned
                    } else {
                        let borrowed = trace.with_borrowed_bits(
                            &owned,
                            native_rows,
                            has_replayed_words,
                            has_family_columns,
                        )?;
                        borrowed.native_rows(checked.layout(), cycles)?
                    }
                } else {
                    let borrowed = trace.with_borrowed_bits(
                        &owned,
                        native_rows,
                        has_replayed_words,
                        has_family_columns,
                    )?;
                    borrowed.native_rows(checked.layout(), cycles)?
                };
                trace.with_relayout_rows(checked.layout(), rows)?
            };
            if let Some(relaid) = relaid {
                witness = relaid.into_witness(witness)?;
                let (rows, _, _) = witness.bits.take_backing();
                witness.bits.restore(rows, has_replayed_words, false);
                #[cfg(feature = "test-utils")]
                {
                    recoded = true;
                }
            }
        }
        let admission = Self {
            statement: statement.clone(),
            advice_digest: None,
            witness: witness.id.clone(),
            basis,
            log_K_ram,
            selection,
            relaid: None,
            family: None,
            #[cfg(feature = "test-utils")]
            recoded_from: recoded.then_some(original_layout),
        };
        Ok((checked, witness, admission))
    }

    /// Admits an owned narrow witness directly for immediate proving, reusing
    /// its `BitsRow` allocation in place when unique.
    pub(crate) fn admit_for_prove<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: BinaryJoltWitness,
    ) -> Result<(CheckedInputs<'a, S>, BinaryJoltWitness, Self), BinaryJoltProverError> {
        Self::with_rows_owned(
            preprocessing,
            statement,
            witness,
            AdmissionRows::Supplied,
            IntegerAdmission::Full,
        )
    }

    pub(crate) fn admit_genesis_for_prove<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: BinaryJoltWitness,
        source: &AdviceReplay,
        context: &CheckedAdvisedExecution,
    ) -> Result<(CheckedInputs<'a, S>, BinaryJoltWitness, Self), BinaryJoltProverError> {
        let (checked, witness, mut admission) = Self::with_rows_owned(
            preprocessing,
            statement,
            witness,
            AdmissionRows::Supplied,
            IntegerAdmission::Untrusted(source),
        )?;
        admission.bind_genesis(source, context)?;
        Ok((checked, witness, admission))
    }

    pub(crate) fn admit_resident_genesis_for_prove<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
    ) -> Result<(CheckedInputs<'a, S>, BinaryJoltWitness, Self), BinaryJoltProverError> {
        if statement
            .continuation
            .as_ref()
            .is_some_and(Continuation::has_input)
        {
            return Err(AdviceError::Admission.into());
        }
        let (checked, witness, mut admission) = Self::with_rows_owned(
            preprocessing,
            statement,
            witness,
            AdmissionRows::Supplied,
            IntegerAdmission::ResidentGenesis(context.identity()),
        )?;
        admission.advice_digest = Some(*context.digest());
        Ok((checked, witness, admission))
    }

    pub(crate) fn admit_imported_for_prove<'a, S: BitsCommitmentProver>(
        preprocessing: &'a ProverPreprocessing<S>,
        statement: &'a Statement,
        witness: BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
    ) -> Result<(CheckedInputs<'a, S>, BinaryJoltWitness, Self), BinaryJoltProverError> {
        if !statement
            .continuation
            .as_ref()
            .is_some_and(Continuation::has_input)
        {
            return Err(AdviceError::Admission.into());
        }
        let (checked, witness, mut admission) = Self::with_rows_owned(
            preprocessing,
            statement,
            witness,
            AdmissionRows::Supplied,
            IntegerAdmission::Imported,
        )?;
        admission.advice_digest = Some(*context.digest());
        Ok((checked, witness, admission))
    }

    /// Reuses the ordinary producer admission and recodes one genesis trace in place.
    pub(crate) fn admit_genesis<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: BinaryJoltWitness,
        source: &AdviceReplay,
        context: &CheckedAdvisedExecution,
    ) -> Result<(BinaryJoltWitness, Self), BinaryJoltProverError> {
        let (_, witness, mut admission) = Self::with_rows_owned(
            preprocessing,
            statement,
            witness,
            AdmissionRows::PreflightedCommitted,
            IntegerAdmission::Untrusted(source),
        )?;
        admission.bind_genesis(source, context)?;
        Ok((witness, admission))
    }

    /// Admits a device-resident genesis chunk without requiring host advice replay rows.
    pub(crate) fn admit_resident_genesis<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
    ) -> Result<(BinaryJoltWitness, Self), BinaryJoltProverError> {
        if statement
            .continuation
            .as_ref()
            .is_some_and(Continuation::has_input)
        {
            return Err(AdviceError::Admission.into());
        }
        let (_, witness, mut admission) = Self::with_rows_owned(
            preprocessing,
            statement,
            witness,
            AdmissionRows::PreflightedCommitted,
            IntegerAdmission::ResidentGenesis(context.identity()),
        )?;
        admission.advice_digest = Some(*context.digest());
        Ok((witness, admission))
    }

    pub(crate) fn admit_imported<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: BinaryJoltWitness,
        context: &CheckedAdvisedExecution,
        pool: Option<&ThreadPool>,
    ) -> Result<(BinaryJoltWitness, Self), BinaryJoltProverError> {
        if !statement
            .continuation
            .as_ref()
            .is_some_and(Continuation::has_input)
        {
            return Err(AdviceError::Admission.into());
        }
        let (_, witness, mut admission) = Self::with_rows_owned_in_pool(
            preprocessing,
            statement,
            witness,
            AdmissionRows::PreflightedCommitted,
            IntegerAdmission::Imported,
            pool,
        )?;
        admission.advice_digest = Some(*context.digest());
        Ok((witness, admission))
    }

    /// Admits an opaque assembled streaming chunk, mutating its unique
    /// `BitsRow` slab in place for the committed family table.
    pub(crate) fn admit_assembled<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: BinaryJoltWitness,
        pool: Option<&ThreadPool>,
    ) -> Result<(BinaryJoltWitness, Self), BinaryJoltProverError> {
        let (_, witness, admission) = Self::with_rows_owned_in_pool(
            preprocessing,
            statement,
            witness,
            AdmissionRows::PreflightedCommitted,
            IntegerAdmission::Full,
            pool,
        )?;
        Ok((witness, admission))
    }

    /// Admits `witness`, reusing its `BitsRow` slab in place when unique and
    /// matching the committed height, and replaces its layout/trace when the
    /// selected layout differs. The admission binds the returned witness.
    pub(crate) fn admit<S: BitsCommitmentProver>(
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: BinaryJoltWitness,
        pool: Option<&ThreadPool>,
    ) -> Result<(BinaryJoltWitness, Self), BinaryJoltProverError> {
        let (_, witness, admission) = Self::with_rows_owned_in_pool(
            preprocessing,
            statement,
            witness,
            AdmissionRows::PreflightedNative,
            IntegerAdmission::Full,
            pool,
        )?;
        Ok((witness, admission))
    }

    fn recode(
        mut self,
        witness: BinaryJoltWitness,
    ) -> Result<(BinaryJoltWitness, Self), BinaryJoltProverError> {
        let Some(relaid) = self.relaid.take() else {
            return Ok((witness, self));
        };
        #[cfg(feature = "test-utils")]
        {
            self.recoded_from = Some(witness.layout.clone());
        }
        let witness = relaid.into_witness(witness)?;
        self.witness = witness.id.clone();
        Ok((witness, self))
    }

    /// Shares the committed table with the consumed CPU witness. BitZ reads
    /// native increments, flags and positions, which family placement preserves.
    pub(in crate::prover) fn share_family_rows(
        self,
        witness: BinaryJoltWitness,
    ) -> Result<(BinaryJoltWitness, Self), BinaryJoltProverError> {
        let Some((_, rows)) = self.family.as_ref() else {
            return Ok((witness, self));
        };
        if self.relaid.is_none() && Arc::ptr_eq(witness.bits(), rows) {
            return Ok((witness, self));
        }
        let cycles = witness.cycle_count();
        if rows.len() < cycles
            || (rows.len() > cycles
                && (witness.layout.log_sheets() != 0 || !witness.bits.has_replayed_words()))
        {
            return Ok((witness, self));
        }
        let rows = Arc::clone(rows);
        let (mut witness, mut admission) = self.recode(witness)?;
        witness.bits.replace_with_family(rows);
        witness.id = witness.id.renewed();
        admission.witness = witness.id.clone();
        if let Some((family, _)) = admission.family.as_mut() {
            family.bind_bigint_witness(&witness);
        }
        tracing::info!(target: "continuation.resources", owner = "witness_bits", bytes = 0usize);
        Ok((witness, admission))
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "fixture construction must succeed")]
mod tests {
    use super::*;
    use crate::backend::BinaryJoltBackend;
    use crate::key::StaticBytecode;
    use crate::prover::{prove, prove_owned, CpuBackend};
    use crate::test_programs::{program_words_fixture_with_facts, Program};
    use binary_jolt_arith::{
        Addon, BitsRow, Bytecode, Configuration, CycleFacts, Layout, TraceExponent,
    };
    use binary_jolt_isa::{decode_instruction, BinaryJoltExtension, Profile};
    use binary_jolt_verifier::{
        program::{MachineConfig, ProgramMode},
        verifier::{verify, ByteAdmission, Single, VerifyRequest},
        whir::WhirBits,
    };
    use common::constants::RAM_START_ADDRESS;
    use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};

    // keep: (c) owned admission reuses a unique BitsRow slab in place and falls back cleanly when shared
    #[test]
    fn owned_admission_reuses_unique_slab_and_preserves_shared_backing() {
        let configuration = Configuration::RV64I.with(Addon::M);
        // addi x1, x0, 7; addi x2, x0, 5; mul x3, x1, x2; jal x0, 0
        let words = vec![0x0070_0093, 0x0050_0113, 0x0220_81b3, 0x0000_006f];
        let (statement, pp, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::CountingLoop,
            8,
            words,
            7,
            ProgramMode::Public,
            configuration,
        );
        let (_, borrowed) = WitnessAdmission::new(&pp, &statement, &witness).unwrap();
        let expected_rows = Arc::clone(borrowed.family().unwrap().1.unwrap());

        let mut unique = witness.clone();
        let fresh_rows: Arc<[BitsRow]> = unique.bits().to_vec().into();
        let original_ptr = Arc::as_ptr(&fresh_rows);
        unique.bits.restore(fresh_rows, true, false);
        assert_eq!(Arc::strong_count(unique.bits()), 1);

        let (_, admitted_witness, owned_admission) =
            WitnessAdmission::admit_for_prove(&pp, &statement, unique).unwrap();
        let owned_rows = owned_admission.family().unwrap().1.unwrap();
        assert_eq!(Arc::as_ptr(owned_rows), original_ptr);
        assert!(Arc::ptr_eq(admitted_witness.bits(), owned_rows));
        assert_eq!(owned_rows.as_ref(), expected_rows.as_ref());

        let shared_witness = witness.clone();
        let external_hold = Arc::clone(shared_witness.bits());
        let snapshot = external_hold.to_vec();
        let (_, _, shared_admission) =
            WitnessAdmission::admit_for_prove(&pp, &statement, shared_witness).unwrap();
        let fallback_rows = shared_admission.family().unwrap().1.unwrap();
        assert!(!Arc::ptr_eq(&external_hold, fallback_rows));
        assert_eq!(external_hold.as_ref(), snapshot.as_slice());
        assert_eq!(fallback_rows.as_ref(), expected_rows.as_ref());
    }

    // keep: (b) two-source-sheet witnesses recode into a one-sheet destination on prove_owned in both public and committed modes
    #[test]
    fn prove_owned_recodes_two_source_sheets_into_one_destination_sheet() {
        let configuration = Configuration::RV64I.with(Addon::M);
        let profile = Profile::RV64I.with(BinaryJoltExtension::M);
        // addi x1, x0, 7; addi x2, x0, 5; mul x3, x1, x2; jolt_success
        let words = [0x0070_0093_u32, 0x0050_0113, 0x0220_81b3, 0x0000_305b];
        let memory_layout = MemoryLayout::try_new(&MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0,
            heap_size: 8 << 12,
            program_size: Some((words.len() as u64 * 4).next_multiple_of(8)),
        })
        .unwrap();
        let lowest_address = memory_layout.get_lowest_address();
        let two_sheet =
            Layout::from_admitted_widths(12, 12, lowest_address, configuration, &[6, 6], &[6, 6])
                .unwrap();
        assert_eq!(two_sheet.log_sheets(), 1);
        let instructions: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(i, &word)| {
                decode_instruction(word, RAM_START_ADDRESS + 4 * i as u64, false, &profile).unwrap()
            })
            .collect();
        let bytecode = Arc::new(Bytecode::preprocess(&instructions, &two_sheet).unwrap());
        let image: Vec<_> = words
            .chunks(2)
            .enumerate()
            .map(|(i, pair)| {
                (
                    4 + i as u64,
                    u64::from(pair[0]) | (u64::from(pair[1]) << 32),
                )
            })
            .collect();
        let mut facts = vec![
            CycleFacts {
                bytecode_index: 3,
                next_pc: RAM_START_ADDRESS + 12,
                ..CycleFacts::default()
            };
            1 << 10
        ];
        facts[0] = CycleFacts {
            bytecode_index: 0,
            rd_post_value: 7,
            next_pc: RAM_START_ADDRESS + 4,
            ..CycleFacts::default()
        };
        facts[1] = CycleFacts {
            bytecode_index: 1,
            rd_post_value: 5,
            next_pc: RAM_START_ADDRESS + 8,
            ..CycleFacts::default()
        };
        facts[2] = CycleFacts {
            bytecode_index: 2,
            rs1_value: 7,
            rs2_value: 5,
            rd_post_value: 35,
            next_pc: RAM_START_ADDRESS + 12,
            ..CycleFacts::default()
        };
        let statement = Statement {
            continuation: None,
            device: JoltDevice {
                inputs: vec![0x12, 0x34],
                memory_layout,
                ..JoltDevice::default()
            },
        };
        let backend = BinaryJoltBackend::optimized();
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let pp = ProverPreprocessing::<WhirBits>::new(
                Arc::clone(&bytecode),
                image.clone(),
                MachineConfig {
                    program: mode,
                    ..MachineConfig::default()
                },
                (),
                RAM_START_ADDRESS,
            )
            .unwrap();
            let initial_ram = pp.initial_ram(
                &CheckedInputs::of_statement(
                    &pp,
                    &statement,
                    TraceExponent::try_from(10_u64).unwrap(),
                    12,
                    RAM_START_ADDRESS + 12,
                )
                .unwrap(),
            );
            let witness = BinaryJoltWitness::from_facts(
                two_sheet.clone(),
                StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                &facts,
                initial_ram,
            )
            .unwrap();
            assert_eq!(witness.cycle_count(), 1024);
            assert_eq!(witness.bits().len(), 2048);
            let (checked, _) = WitnessAdmission::new(&pp, &statement, &witness).unwrap();
            assert_eq!(checked.layout().log_sheets(), 0);
            assert_eq!(checked.families().placement().log_committed_sheets(), 0);
            let borrowed = prove(&pp, &statement, &witness, &backend).unwrap();
            let owned =
                prove_owned(&pp, &statement, witness, &backend, &CpuBackend, |_| {}).unwrap();
            assert_eq!(owned, borrowed);
            verify(VerifyRequest::bytes(
                pp.verifier(),
                &statement,
                &owned,
                ByteAdmission::Integer,
                Single::default(),
            ))
            .unwrap();
        }
    }
}
