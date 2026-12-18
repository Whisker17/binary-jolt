//! Integer and Bigint share the prime, PIOP, auxiliary and exponent sessions.

use super::*;

impl AuxiliaryCommitted {
    pub fn send(&self, source: &AuxSource, out: &mut Output) -> Result<(), BinaryJoltProverError> {
        let bytes = match self {
            Self::Cpu(commitment, _)
            | Self::Resident { commitment, .. }
            | Self::Device { commitment, .. } => commitment,
        };
        let commitment = WhirCommitment::read_for(bytes, source.geometry(), AuxSource::OPENING)
            .filter(|root| root.parameters == source.parameters())
            .ok_or_else(shape)?;
        out.append("bitz.auxiliary", "digest", &commitment.root);
        if !commitment.samples.is_empty() {
            out.fields("bitz.auxiliary.samples", &commitment.samples);
        }
        Ok(())
    }
}

impl IntegerRun {
    /// Emit the verified arithmetic prefix before any shared Keccak rounds.
    pub fn send_prefix(
        out: &mut Output,
        prime_nonce: Option<u32>,
        piop: &PiopProof,
        auxiliary: Option<(&AuxiliaryCommitted, &AuxSource)>,
        partials: &[u128],
    ) -> Result<(), BinaryJoltProverError> {
        if let Some(nonce) = prime_nonce {
            out.append("integer.prime", "nonce", &u64::from(nonce).to_le_bytes());
        }
        out.send("integer.piop", &piop.to_bytes().map_err(error)?);
        if let Some((commitment, source)) = auxiliary {
            commitment.send(source, out)?;
        }
        for partial in partials {
            out.append("bitz.partial", "u128", &partial.to_le_bytes());
        }
        Ok(())
    }

    pub(crate) fn send_component(&self, out: &mut Output) -> Result<(), BinaryJoltProverError> {
        let RunPayload::Host(host) = &self.payload else {
            return Err(shape());
        };
        let Some(proof) = &host.arithmetic else {
            return Ok(());
        };
        Self::send_prefix(
            out,
            proof.prime_nonce,
            &proof.piop,
            host.auxiliary.as_ref().zip(host.auxiliary_source.as_ref()),
            &proof.partials,
        )?;
        out.send("bitz.exponent", &proof.exponent);
        out.fields("bitz.splits", &proof.splits);
        Ok(())
    }

    pub(crate) fn prove_with_backend<T: PreparedTranscript>(
        slot: &IntegerSlot,
        prepared: &PreparedInteger,
        proving: &(impl ProvingBackend + ?Sized),
        transcript: &mut T,
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::prove_with_backend_stream(
            slot,
            prepared,
            proving,
            transcript,
            None,
            #[cfg(not(target_os = "zkvm"))]
            chains,
        )
    }

    pub(crate) fn prove_with_backend_stream<T: PreparedTranscript>(
        slot: &IntegerSlot,
        prepared: &PreparedInteger,
        proving: &(impl ProvingBackend + ?Sized),
        transcript: &mut T,
        output: Option<&mut Output>,
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        if prepared.plan().is_none() {
            return tracing::info_span!("bitz.arithmetic").in_scope(|| Ok(Self::empty()));
        }
        let logical = match slot.built.take() {
            Some(BuiltWitness {
                logical,
                records: BuiltRecords::Native,
            }) => Some(logical),
            #[cfg(feature = "test-utils")]
            Some(BuiltWitness {
                logical,
                records: BuiltRecords::Supplied(records),
            }) => {
                let records: Arc<Witness> = Arc::from(records);
                let mut run = Self::prove_input(
                    logical,
                    records.as_ref(),
                    prepared,
                    proving,
                    (transcript, output),
                    #[cfg(not(target_os = "zkvm"))]
                    chains,
                )?;
                run.set_host_records(records);
                return Ok(run);
            }
            None => None,
        };
        let binary = slot
            .witness()
            .ok_or_else(|| error(WitnessError::MissingInput))?;
        let records = binary.integer_records().ok_or_else(shape)?;
        let mut run = match &binary.trace {
            WitnessTrace::Narrow(witness) => Self::prove_native(
                logical,
                records,
                &CycleReader::new(binary.view(), &witness.trace),
                prepared,
                proving,
                (transcript, output),
                #[cfg(not(target_os = "zkvm"))]
                chains,
            ),
            WitnessTrace::Wide(witness) => Self::prove_native(
                logical,
                records,
                &CycleReader::new(binary.view(), &witness.trace),
                prepared,
                proving,
                (transcript, output),
                #[cfg(not(target_os = "zkvm"))]
                chains,
            ),
        }?;
        run.set_host_records(Arc::new(binary.clone()));
        Ok(run)
    }

    fn prove_native<D: DigitWord, T: PreparedTranscript>(
        logical: Option<PackedLogical>,
        records: &IntegerRecords,
        reader: &CycleReader<'_, D>,
        prepared: &PreparedInteger,
        proving: &(impl ProvingBackend + ?Sized),
        (transcript, output): (&mut T, Option<&mut Output>),
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        let logical = if let Some(logical) = logical {
            logical
        } else {
            let layout = prepared.layout().ok_or_else(shape)?;
            tracing::info_span!("bitz.witness")
                .in_scope(|| build_prepared(records, reader, layout))
                .map_err(error)?
        };
        Self::prove_input(
            logical,
            &NativeRecords { records, reader },
            prepared,
            proving,
            (transcript, output),
            #[cfg(not(target_os = "zkvm"))]
            chains,
        )
    }

    #[tracing::instrument(skip_all, name = "bitz.arithmetic")]
    fn prove_input<T: PreparedTranscript>(
        logical: PackedLogical,
        records: &dyn RecordSource,
        prepared: &PreparedInteger,
        proving: &(impl ProvingBackend + ?Sized),
        (transcript, output): (&mut T, Option<&mut Output>),
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        if prepared.layout() != Some(logical.layout()) {
            return Err(shape());
        }
        let witness = PackedArithmeticView::new(&logical, records).map_err(error)?;
        Self::prove_arithmetic(
            &logical,
            (
                prepared.plan().ok_or_else(shape)?,
                prepared.version(),
                prepared.auxiliary(),
            ),
            |compiled, tables| Self::splits(compiled, &witness, tables),
            proving,
            (transcript, output),
            #[cfg(not(target_os = "zkvm"))]
            chains,
        )
    }

    pub(crate) fn prove_bigint_with_backend<S: BitsCommitmentScheme, T: PreparedTranscript>(
        checked: &CheckedInputs<'_, S>,
        rows: &[BigintRows; BIGINT_CLASSES],
        witness: &BinaryJoltWitness,
        proving: &(impl ProvingBackend + ?Sized),
        transcript: &mut T,
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::prove_bigint_with_backend_stream(
            checked,
            rows,
            witness,
            proving,
            transcript,
            None,
            #[cfg(not(target_os = "zkvm"))]
            chains,
        )
    }

    pub(crate) fn prove_bigint_with_backend_stream<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
    >(
        checked: &CheckedInputs<'_, S>,
        rows: &[BigintRows; BIGINT_CLASSES],
        witness: &BinaryJoltWitness,
        proving: &(impl ProvingBackend + ?Sized),
        transcript: &mut T,
        output: Option<&mut Output>,
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        let mut run = Self::prove_bigint_source(
            checked,
            rows,
            witness,
            proving,
            (transcript, output),
            #[cfg(not(target_os = "zkvm"))]
            chains,
        )?;
        if witness.integer_records().is_some() {
            run.set_host_records(Arc::new(witness.clone()));
        }
        Ok(run)
    }

    fn prove_bigint_source<S: BitsCommitmentScheme, T: PreparedTranscript>(
        checked: &CheckedInputs<'_, S>,
        rows: &[BigintRows; BIGINT_CLASSES],
        records: &dyn RecordSource,
        proving: &(impl ProvingBackend + ?Sized),
        (transcript, output): (&mut T, Option<&mut Output>),
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        let logical =
            PackedLogical::new_bigint(checked.bigint_layout().ok_or_else(shape)?, records, rows)
                .map_err(error)?;
        Self::prove_bigint_logical(
            &logical,
            (
                checked.bigint_plan().ok_or_else(shape)?,
                checked.bigint_auxiliary(),
            ),
            rows,
            records,
            proving,
            (transcript, output),
            #[cfg(not(target_os = "zkvm"))]
            chains,
        )
    }

    pub(crate) fn prove_bigint_logical<T: PreparedTranscript>(
        logical: &PackedLogical,
        (plan, source): (&BitzPlan, Option<&AuxSource>),
        rows: &[BigintRows; BIGINT_CLASSES],
        records: &dyn RecordSource,
        proving: &(impl ProvingBackend + ?Sized),
        (transcript, output): (&mut T, Option<&mut Output>),
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        Self::prove_arithmetic(
            logical,
            (plan, &BitzVersion::XBIGINT, source),
            |compiled, tables| {
                Self::split_values(
                    compiled,
                    |jobs| {
                        splits::evaluate_bigint(
                            jobs.iter().map(|&(ordinal, offset, omega)| {
                                (ordinal, offset * u64::BITS as usize, TableBits::Word, omega)
                            }),
                            rows,
                        )
                        .map_err(error)
                    },
                    |jobs| {
                        let mut sums = vec![F128::default(); jobs.len()];
                        let mut advice = Vec::new();
                        let mut m = Vec::new();
                        for (index, &(class, omega)) in jobs.iter().enumerate() {
                            if let PieceClass::BigintAdvice {
                                ordinal,
                                first_bit,
                                bits,
                            } = class
                            {
                                advice.push((index, (ordinal, first_bit as usize, bits, omega)));
                            } else {
                                m.push((index, (class, omega)));
                            }
                        }
                        let (indices, bigint_jobs): (Vec<_>, Vec<_>) = advice.into_iter().unzip();
                        for (index, value) in indices
                            .into_iter()
                            .zip(splits::evaluate_bigint(bigint_jobs, rows).map_err(error)?)
                        {
                            sums[index] = value;
                        }
                        if !m.is_empty() {
                            let (indices, m_jobs): (Vec<_>, Vec<_>) = m.into_iter().unzip();
                            let values =
                                splits::evaluate_batch(&m_jobs, records, logical).map_err(error)?;
                            for (index, value) in indices.into_iter().zip(values) {
                                sums[index] = value;
                            }
                        }
                        Ok(sums)
                    },
                    |terms| Self::cpu_auxiliary_splits(tables, terms),
                    false,
                )
            },
            proving,
            (transcript, output),
            #[cfg(not(target_os = "zkvm"))]
            chains,
        )
    }

    fn prove_arithmetic<T: PreparedTranscript>(
        logical: &PackedLogical,
        (plan, version, source): (&BitzPlan, &BitzVersion, Option<&AuxSource>),
        split: impl FnOnce(
            &CompiledLeaves,
            &BitzWitness<'_>,
        ) -> Result<Vec<F128>, BinaryJoltProverError>,
        proving: &(impl ProvingBackend + ?Sized),
        (transcript, mut output): (&mut T, Option<&mut Output>),
        #[cfg(not(target_os = "zkvm"))] chains: ChainInput<'_, '_>,
    ) -> Result<Self, BinaryJoltProverError> {
        let layout = logical.layout();
        let selected = tracing::info_span!("bitz.prime")
            .in_scope(|| prime::prove_planned(transcript, &plan.schedule, version))?;
        transcript.record_prime(selected.modulus.value());
        // A discarded prime trial advances neither the live transcript nor the wire.
        if let (Some(out), Some(nonce)) = (output.as_deref_mut(), selected.nonce) {
            out.append("integer.prime", "nonce", &u64::from(nonce).to_le_bytes());
        }
        selected
            .modulus
            .with_lease(|fq| {
                let pool = fq.lease_pool(rayon::current_num_threads()).map_err(error)?;
                let piop = tracing::info_span!("bitz.fq_piop")
                    .in_scope(|| {
                        transcript.with_integer_prover(|prime_transcript| {
                            piop::prove_packed(
                                &fq,
                                &pool,
                                logical,
                                prime_transcript,
                                output.as_deref_mut(),
                            )
                        })
                    })
                    .map_err(error)?;
                let tensor = query_tensor(&fq, layout, &piop.query).map_err(error)?;
                let input = PublicInput {
                    prime: fq,
                    tensor: &tensor.tensor,
                    target: tensor.target,
                    levels: &plan.schedule.levels,
                };
                let tables = tracing::info_span!("bitz.exponent_tables")
                    .in_scope(|| BitzWitness::new_with_source(&input, logical.words(), source))
                    .map_err(error)?;
                let committed = source
                    .map(|source| {
                        let rows = tables.rows().ok_or_else(shape)?;
                        let committed = tracing::info_span!("bitz.auxiliary_commit")
                            .in_scope(|| proving.commit_bitz_auxiliary(source, rows, transcript))?;
                        if let Some(out) = output.as_deref_mut() {
                            committed.send(source, out)?;
                        }
                        Ok::<_, BinaryJoltProverError>(committed)
                    })
                    .transpose()?;
                let finish =
                    |exponent: BitzProof, transcript: &mut T, output: Option<&mut Output>| {
                        BoundArithmetic::bind(
                            layout,
                            plan,
                            exponent,
                            |compiled| Ok((split(compiled, &tables)?, ())),
                            transcript,
                            output,
                        )
                    };
                let (bound, ()) = tracing::info_span!("bitz.exponent").in_scope(|| {
                    #[cfg(not(target_os = "zkvm"))]
                    if let Some(chains) = chains {
                        return exponent::prove_ticked(
                            &input, &tables, chains, transcript, output, finish,
                        );
                    }
                    let exponent =
                        exponent::prove_stream(&input, &tables, transcript, output.as_deref_mut())
                            .map_err(error)?;
                    finish(exponent, transcript, output)
                })?;
                bound.finish(
                    selected.nonce,
                    piop.proof,
                    tables.into_terminal_partials(),
                    committed,
                    source,
                )
            })
            .map_err(error)?
    }

    pub fn empty() -> Self {
        Self {
            payload: RunPayload::Host(Box::new(HostIntegerRun {
                normalized: NormalizedLeaves::default(),
                arithmetic: None,
                decoder: Vec::new(),
                records: None,
                auxiliary: None,
                auxiliary_source: None,
                pending: None,
                placed_outer: None,
                placed_outcomes: None,
            })),
        }
    }
}

#[cfg(all(test, feature = "test-utils", not(target_os = "zkvm")))]
#[expect(
    clippy::unwrap_used,
    reason = "the mixed arithmetic fixture and its stream must be admitted"
)]
mod tests {
    use super::*;
    use binary_jolt_arith::{Addon, Configuration, Layout};
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::{
        bitz::front::verify_prepared_stream,
        key::FamilyEntry,
        proof::stream::Stream,
        statement::FamilyDescriptor,
        transcript::{BinaryJoltTranscript, Integers128},
    };
    use jolt_transcript::{protocol_tag, prover_transcript, verifier_transcript, FieldTranscript};

    // keep: (d) The ordered front must bind the same splits and reach the same next draw.
    #[test]
    fn arithmetic_stream_binds_mixed_splits() {
        let configuration = Configuration::RV64I.with(Addon::M);
        let layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let witness = Witness {
            records: MOpcode::ALL.map(|opcode| {
                let count = match opcode {
                    MOpcode::MUL => 60,
                    MOpcode::DIV => 68,
                    _ => 0,
                };
                (0..count)
                    .map(|index| opcode.encode(index * 177, 7))
                    .collect()
            }),
        };
        let families = FamilyDescriptor::new(&layout, 12, &entries, &vec![0; entries.len()])
            .unwrap()
            .with_integer_counts(&witness.counts())
            .unwrap();
        let prepared = PreparedInteger::new(&families).unwrap();
        let built = BuiltWitness::supplied(prepared.layout().unwrap(), witness).unwrap();
        let slot = IntegerSlot {
            witness: None,
            built: RefCell::new(Some(built)),
        };
        let tag = protocol_tag(b"bitz-arithmetic-stream");
        let preamble = Integers128::new(&[123], 1).unwrap();
        let mut prover: BinaryJoltTranscript = prover_transcript::<LaneKeccak>(&tag, &preamble);
        let mut output = Output::logged();
        let run = IntegerRun::prove_with_backend_stream(
            &slot,
            &prepared,
            &CpuBackend,
            &mut prover,
            Some(&mut output),
            None,
        )
        .unwrap();
        let mut offset = 0;
        for item in output.items() {
            assert_eq!(item.range.start, offset);
            assert!(!item.range.is_empty());
            assert!(item.range.end.is_multiple_of(8));
            offset = item.range.end;
        }
        let bytes = output.into_bytes();
        assert_eq!(offset, bytes.len());
        let mut stream = Stream::new(&bytes, 0);
        let mut verifier = verifier_transcript::<LaneKeccak>(&tag, &preamble, &[]);
        let checked =
            verify_prepared_stream(&families, &prepared, &mut stream, &mut verifier, None).unwrap();
        stream.finish().unwrap();
        assert_eq!(run.host_normalized().unwrap(), &checked.normalized);
        let expected: F128 = prover.challenge().unwrap();
        let observed: F128 = verifier.challenge().unwrap();
        assert_eq!(expected, observed);
    }

    // keep: (d) P1 tail skip trims stored words and produces byte-identical exponent proofs.
    #[test]
    fn tail_skip_matches_zero_padded_exponent_proof_bytes() {
        use crate::bitz::exponent::BitzProveError;
        use binary_jolt_integer::Modulus;
        use binary_jolt_verifier::bitz::{plan::plan_bigint_records, tensor::CoefficientTensor};

        let mut m_witness = Witness::default();
        m_witness.records[MOpcode::MUL as usize] = (0..60)
            .map(|i| MOpcode::MUL.encode(i * 177 + 1, 7))
            .collect();
        m_witness.records[MOpcode::DIV as usize] = (0..68)
            .map(|i| MOpcode::DIV.encode(i * 97 + 3, 5))
            .collect();
        let m_layout = IntegerLayout::new(&m_witness.counts()).unwrap();
        let m_logical = PackedLogical::new(&m_layout, &m_witness).unwrap();
        let m_plan = plan_bigint_records(&m_witness.counts(), &[0; BIGINT_CLASSES], 20)
            .unwrap()
            .unwrap();

        let bi_layout = IntegerLayout::new_bigint(1).unwrap();
        let bi_class = bi_layout.bigint().unwrap().0;
        let mut bi_rows = BigintRows::fixture_classes();
        bi_rows[0].push(bi_class.dummy().logical_words()).unwrap();
        let bi_logical =
            PackedLogical::new_bigint(&bi_layout, &Witness::default(), &bi_rows).unwrap();
        assert_ne!(bi_class.logical_bits() % 64, 0);
        assert_eq!(
            bi_logical.words().len(),
            (bi_class.logical_bits() as usize).div_ceil(64)
        );
        let bi_counts = std::array::from_fn(|i| u64::from(i == 0));
        let bi_plan = plan_bigint_records(&[0; MOpcode::ALL.len()], &bi_counts, 20)
            .unwrap()
            .unwrap();

        let mut mixed_m = Witness::default();
        mixed_m.records[MOpcode::MUL as usize] = m_witness.records[MOpcode::MUL as usize].clone();
        let mixed_plan = plan_bigint_records(&mixed_m.counts(), &bi_counts, 20)
            .unwrap()
            .unwrap();
        let mixed_layout =
            IntegerLayout::from_bigint_plan(&mixed_m.counts(), &bi_counts, &mixed_plan.layout)
                .unwrap();
        let mixed_logical = PackedLogical::new_bigint(&mixed_layout, &mixed_m, &bi_rows).unwrap();

        for (logical, plan) in [
            (&m_logical, &m_plan),
            (&bi_logical, &bi_plan),
            (&mixed_logical, &mixed_plan),
        ] {
            let n = logical.layout().log_bits();
            let full_len = (1usize << n).div_ceil(64);
            assert!(logical.words().len() < full_len);
            let mut padded = logical.words().to_vec();
            padded.resize(full_len, 0);
            let source = AuxSource::new(&plan.schedule.levels, plan.schedule.aux.as_ref()).unwrap();
            Modulus::new((1 << 89) - 1)
                .unwrap()
                .with_lease(|fq| {
                    let factors: Vec<_> = (0..n)
                        .map(|i| [fq.from_canonical(3 + i as u128).unwrap(), fq.one()])
                        .collect();
                    let tensor = CoefficientTensor::new(factors);
                    let target = tensor
                        .table(&fq, 0..n)
                        .into_iter()
                        .enumerate()
                        .filter(|&(i, _)| (padded[i / 64] >> (i % 64)) & 1 != 0)
                        .fold(fq.zero(), |acc, (_, w)| fq.add(acc, w));
                    let input = PublicInput {
                        prime: fq,
                        tensor: &tensor,
                        target,
                        levels: &plan.schedule.levels,
                    };
                    let a = BitzWitness::new_with_source(&input, logical.words(), source.as_ref())
                        .unwrap();
                    let b = BitzWitness::new_with_source(&input, &padded, source.as_ref()).unwrap();
                    assert_eq!(a.terminal_partials(), b.terminal_partials());
                    assert_eq!(a.rows().as_deref(), b.rows().as_deref());
                    let tag = protocol_tag(b"bitz-tail-skip-parity");
                    let pre = Integers128::new(&[1], 1).unwrap();
                    let mut t1: BinaryJoltTranscript = prover_transcript::<LaneKeccak>(&tag, &pre);
                    let mut t2: BinaryJoltTranscript = prover_transcript::<LaneKeccak>(&tag, &pre);
                    let p1 = exponent::prove(&input, &a, &mut t1).unwrap();
                    let p2 = exponent::prove(&input, &b, &mut t2).unwrap();
                    assert_eq!((p1.bytes, p1.claims), (p2.bytes, p2.claims));
                    let bad = vec![0; full_len + 1];
                    assert!(matches!(
                        BitzWitness::new_with_source(&input, &bad, source.as_ref()),
                        Err(BitzProveError::Bits { .. })
                    ));
                })
                .unwrap();
        }
    }
}
