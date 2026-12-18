use super::*;

impl IntegerRun {
    /// Replay the placed writer's nonce and draws once, before the joint outer batch.
    pub fn with_placed_outer(
        mut self,
        prepared: PlacedGeometry<'_>,
        nonce: Option<u64>,
        replay: &mut impl PreparedTranscript,
    ) -> Result<Self, BinaryJoltProverError> {
        self.validate_front(Some(prepared.plan), prepared.auxiliary)?;
        let geometry = prepared.sparse;
        let host = self.host_mut()?;
        if host.placed_outer.is_some() || host.records.is_some() || geometry.members().is_empty() {
            return Err(shape());
        }
        let proof = host.arithmetic.as_mut().ok_or_else(shape)?;
        if proof.prologue_nonce.is_some() || !proof.sparse_endpoints.is_empty() {
            return Err(shape());
        }
        let prologue = SparsePrologue::verify(
            prepared.layout,
            geometry,
            host.decoder.iter(),
            nonce,
            replay,
        )
        .map_err(error)?;
        proof.prologue_nonce = nonce;
        host.decoder.clear();
        host.placed_outer = Some(prologue);
        host.placed_outcomes = Some(PlacedOutcomes::default());
        Ok(self)
    }

    #[cfg(feature = "test-utils")]
    pub fn fixture_bind_outer(
        &mut self,
        nonce: Option<u64>,
        prologue: SparsePrologue,
        transcript: &mut impl PreparedTranscript,
    ) -> Result<Option<Box<dyn HostedProver>>, BinaryJoltProverError> {
        let host = self.host_mut()?;
        host.arithmetic.as_mut().ok_or_else(shape)?.prologue_nonce = nonce;
        host.placed_outer = Some(prologue);
        self.auxiliary_member(transcript)
    }

    #[cfg(feature = "test-utils")]
    pub fn fixture_finish_outer(
        &mut self,
        outcomes: Vec<HostedOutcome>,
    ) -> Result<(), BinaryJoltProverError> {
        let prologue = self.host_mut()?.placed_outer.take().ok_or_else(shape)?;
        let (sparse, auxiliary) = if outcomes.is_empty() {
            (&[][..], &[][..])
        } else {
            outcomes
                .split_at_checked(prologue.members().len())
                .ok_or_else(shape)?
        };
        self.finish_outer(Some(prologue), sparse, auxiliary)
    }

    #[cfg(feature = "test-utils")]
    pub fn fixture_arithmetic(&self) -> Result<&ArithmeticProof, BinaryJoltProverError> {
        let RunPayload::Host(host) = &self.payload else {
            return Err(shape());
        };
        host.arithmetic.as_ref().ok_or_else(shape)
    }

    #[cfg(feature = "test-utils")]
    pub fn fixture_auxiliary(
        self,
        transcript: &mut impl PreparedTranscript,
    ) -> Result<FixtureAuxiliary, BinaryJoltProverError> {
        let member = self.auxiliary_member(transcript)?.ok_or_else(shape)?;
        let RunPayload::Host(host) = self.payload else {
            return Err(shape());
        };
        let (commitment, state) = match host.auxiliary.ok_or_else(shape)? {
            AuxiliaryCommitted::Cpu(commitment, state) => (commitment, state as BitzAuxiliaryState),
            AuxiliaryCommitted::Device {
                commitment, state, ..
            }
            | AuxiliaryCommitted::Resident {
                commitment, state, ..
            } => (commitment, state),
        };
        Ok(FixtureAuxiliary {
            commitment,
            state,
            member,
        })
    }

    pub fn placed_decoder(&self) -> &[BoundPiece] {
        match &self.payload {
            RunPayload::Host(host) => &host.decoder,
            RunPayload::Resident(_) => &[],
        }
    }

    pub fn placed_outer(&self) -> Option<(&SparsePrologue, PlacedOutcomes)> {
        let RunPayload::Host(host) = &self.payload else {
            return None;
        };
        Some((host.placed_outer.as_ref()?, host.placed_outcomes.clone()?))
    }

    pub fn placed_auxiliary(
        &self,
        transcript: &mut impl PreparedTranscript,
    ) -> Result<Option<PlacedAuxiliary<'_>>, BinaryJoltProverError> {
        let RunPayload::Host(host) = &self.payload else {
            return Err(shape());
        };
        let Some(committed) = &host.auxiliary else {
            return Ok(None);
        };
        let AuxiliaryCommitted::Resident {
            commitment, state, ..
        } = committed
        else {
            return Err(shape());
        };
        let source = self.checked_source(commitment)?;
        let claims = &host.normalized.auxiliary;
        let (_, gammas, input) = ReductionPlan::draw(source, claims, transcript).map_err(error)?;
        Ok(Some(PlacedAuxiliary {
            source,
            claims,
            state,
            gammas,
            input,
        }))
    }

    pub(crate) fn outer_members<T: PreparedTranscript>(
        &mut self,
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<OuterMembers, BinaryJoltProverError> {
        self.validate_auxiliary(false)?;
        let host = self.host_mut()?;
        let Some(arithmetic) = host.arithmetic.as_mut() else {
            return Ok(OuterMembers {
                prologue: None,
                sparse: Vec::new(),
                auxiliary: None,
            });
        };
        if let Some(prologue) = host.placed_outer.take() {
            if let Some(nonce) = arithmetic.prologue_nonce {
                wire.append("bitz.sparse", "nonce", &nonce.to_le_bytes());
            }
            return Ok(OuterMembers {
                prologue: Some(prologue),
                sparse: Vec::new(),
                auxiliary: None,
            });
        }
        let geometry = checked.sparse_geometry().ok_or_else(shape)?;
        let layout = checked
            .bigint_layout()
            .or_else(|| checked.prepared_integer().ok()?.layout())
            .ok_or_else(shape)?;
        let (nonce, prologue) =
            sparse::prologue(layout, geometry, &host.decoder, transcript).map_err(error)?;
        arithmetic.prologue_nonce = nonce;
        if let Some(nonce) = nonce {
            wire.append("bitz.sparse", "nonce", &nonce.to_le_bytes());
        }
        let sparse = sparse::members(&prologue, host.records.as_ref()).map_err(error)?;
        host.records = None;
        host.decoder.clear();
        Ok(OuterMembers {
            prologue: Some(prologue),
            sparse,
            auxiliary: self.auxiliary_member(transcript)?,
        })
    }

    fn checked_source(&self, commitment: &[u8]) -> Result<&AuxSource, BinaryJoltProverError> {
        let RunPayload::Host(host) = &self.payload else {
            return Err(shape());
        };
        let source = host.auxiliary_source.as_ref().ok_or_else(shape)?;
        WhirCommitment::read_for(commitment, source.geometry(), AuxSource::OPENING)
            .filter(|root| root.parameters == source.parameters())
            .map(|_| source)
            .ok_or_else(shape)
    }

    pub(crate) fn auxiliary_member<T: PreparedTranscript>(
        &self,
        transcript: &mut T,
    ) -> Result<Option<Box<dyn HostedProver>>, BinaryJoltProverError> {
        let RunPayload::Host(host) = &self.payload else {
            return Err(shape());
        };
        let Some(committed) = &host.auxiliary else {
            return Ok(None);
        };
        let claims = &host.normalized.auxiliary;
        let member = match committed {
            AuxiliaryCommitted::Cpu(_, committed) => {
                committed.member(claims, transcript).map_err(error)?
            }
            AuxiliaryCommitted::Device {
                commitment, rows, ..
            } => auxiliary::member_for_rows(
                self.checked_source(commitment)?,
                Arc::clone(rows),
                claims,
                transcript,
            )
            .map_err(error)?,
            AuxiliaryCommitted::Resident {
                commitment, member, ..
            } => {
                let source = self.checked_source(commitment)?;
                let (_, gammas, input) =
                    ReductionPlan::draw(source, claims, transcript).map_err(error)?;
                member(source, claims, &gammas, input)?
            }
        };
        Ok(Some(member))
    }

    pub(crate) fn finish_outer(
        &mut self,
        prologue: Option<SparsePrologue>,
        sparse: &[HostedOutcome],
        auxiliary: &[HostedOutcome],
    ) -> Result<(), BinaryJoltProverError> {
        let _ = self.host_mut()?;
        let Some(prologue) = prologue else {
            return if sparse.is_empty() && auxiliary.is_empty() {
                Ok(())
            } else {
                Err(shape())
            };
        };
        if let Some(published) = self.host_mut()?.placed_outcomes.take() {
            if !sparse.is_empty() || !auxiliary.is_empty() {
                return Err(shape());
            }
            let outcomes = Arc::try_unwrap(published)
                .map_err(|_| shape())?
                .into_inner()
                .ok_or_else(shape)?;
            let (sparse, auxiliary) = outcomes
                .split_at_checked(prologue.members().len())
                .ok_or_else(shape)?;
            return self.finish_members(prologue, sparse, auxiliary, |o| {
                (&o.point, &o.output_claims)
            });
        }
        self.finish_members(prologue, sparse, auxiliary, |o| {
            (&o.point, &o.output_claims)
        })
    }

    fn finish_members<M>(
        &mut self,
        prologue: SparsePrologue,
        sparse: &[M],
        auxiliary: &[M],
        fields: impl Fn(&M) -> (&[F128], &[F128]),
    ) -> Result<(), BinaryJoltProverError> {
        let host = self.host_mut()?;
        let arithmetic = host.arithmetic.as_mut().ok_or_else(shape)?;
        if sparse.len() != prologue.members().len() {
            return Err(shape());
        }
        arithmetic.sparse_endpoints = prologue
            .members()
            .iter()
            .zip(sparse)
            .map(|(member, outcome)| member.endpoint_shape().from_values(fields(outcome).1))
            .collect::<Result<Vec<_>, _>>()
            .map_err(BinaryJoltVerifierError::from)?;
        let endpoints = prologue
            .register(
                sparse.iter().map(|outcome| fields(outcome).0),
                &arithmetic.sparse_endpoints,
            )
            .map_err(error)?;
        host.normalized.append_sparse(endpoints).map_err(error)?;
        match (host.auxiliary.take(), auxiliary) {
            (None, []) => {}
            (Some(committed), [outcome]) => {
                let (point, claims) = fields(outcome);
                let partials = claims.try_into().map_err(|_| shape())?;
                let (column, row) = point
                    .split_at_checked(LOG_SHEET_COLUMNS)
                    .ok_or_else(shape)?;
                let claim = ColumnsClaim::new(column.to_vec(), row.to_vec(), partials);
                let (commitment, pending) = match committed {
                    AuxiliaryCommitted::Cpu(commitment, committed) => (
                        commitment,
                        AuxiliaryPending::Cpu(Box::new(committed.into_pending(claim))),
                    ),
                    AuxiliaryCommitted::Device {
                        commitment, state, ..
                    }
                    | AuxiliaryCommitted::Resident {
                        commitment, state, ..
                    } => (commitment, AuxiliaryPending::Device(state, Box::new(claim))),
                };
                arithmetic.auxiliary = Some(AuxiliaryProof {
                    commitment,
                    partials,
                    opening: Vec::new(),
                });
                host.pending = Some(pending);
            }
            _ => return Err(shape()),
        }
        Ok(())
    }

    #[tracing::instrument(skip_all, name = "bitz.auxiliary_open")]
    pub fn open_stream<T: PreparedTranscript>(
        self,
        proving: &impl ProvingBackend,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), BinaryJoltProverError> {
        self.validate_auxiliary(true)?;
        let RunPayload::Host(host) = self.payload else {
            return Err(shape());
        };
        match host.pending {
            None => Ok(()),
            Some(AuxiliaryPending::Cpu(pending)) => {
                auxiliary::open_stream(*pending, transcript, wire).map_err(error)
            }
            Some(AuxiliaryPending::Device(state, claim)) => {
                auxiliary::open_stream_with(transcript, wire, |transcript, wire| {
                    proving.open_bitz_auxiliary_stream(state, &claim, transcript, wire)
                })
            }
        }
    }

    #[tracing::instrument(skip_all, name = "bitz.auxiliary_open")]
    pub fn open<T: PreparedTranscript>(
        self,
        proving: &impl ProvingBackend,
        transcript: &mut T,
    ) -> Result<Option<ArithmeticProof>, BinaryJoltProverError> {
        self.validate_auxiliary(true)?;
        let RunPayload::Host(mut host) = self.payload else {
            return Err(shape());
        };
        if let Some(pending) = host.pending.take() {
            let opening = match pending {
                AuxiliaryPending::Cpu(pending) => {
                    auxiliary::open(*pending, transcript).map_err(error)?
                }
                AuxiliaryPending::Device(state, claim) => {
                    let source = host.auxiliary_source.as_ref().ok_or_else(shape)?;
                    let opening = proving.open_bitz_auxiliary(state, &claim, transcript)?;
                    let _ = WhirOpeningProof::read_for(
                        &opening,
                        source.geometry(),
                        source.parameters(),
                        AuxSource::OPENING,
                    )
                    .ok_or_else(shape)?;
                    opening
                }
            };
            host.arithmetic
                .as_mut()
                .and_then(|proof| proof.auxiliary.as_mut())
                .ok_or_else(shape)?
                .opening = opening;
        }
        Ok(host.arithmetic)
    }

    #[tracing::instrument(skip_all, name = "bitz.bridge_splits")]
    pub(in crate::bitz) fn splits(
        compiled: &CompiledLeaves,
        witness: &PackedArithmeticView<'_>,
        tables: &BitzWitness<'_>,
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        Self::split_values(
            compiled,
            Self::no_offsets,
            |jobs| splits::evaluate_batch(jobs, witness.records, witness.logical).map_err(error),
            |terms| Self::cpu_auxiliary_splits(tables, terms),
            false,
        )
    }

    pub(super) fn cpu_auxiliary_splits(
        tables: &BitzWitness<'_>,
        terms: &[&TensorTerm],
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        Self::group_auxiliary_splits(terms, |table, terms| {
            evaluate_terms(tables.table(table).ok_or_else(shape)?, terms).map_err(error)
        })
    }

    pub(super) fn group_auxiliary_splits(
        terms: &[&TensorTerm],
        evaluate: impl Fn(usize, &[&TensorTerm]) -> Result<Vec<F128>, BinaryJoltProverError>,
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        let mut groups: Vec<(usize, Vec<(usize, &TensorTerm)>)> = Vec::new();
        for (index, &term) in terms.iter().enumerate() {
            if let Some((_, jobs)) = groups.iter_mut().find(|(table, _)| *table == term.table) {
                jobs.push((index, term));
            } else {
                groups.push((term.table, vec![(index, term)]));
            }
        }
        let mut values = vec![F128::default(); terms.len()];
        for (table, jobs) in groups {
            let (indices, terms): (Vec<_>, Vec<_>) = jobs.into_iter().unzip();
            let sums = evaluate(table, &terms)?;
            if sums.len() != indices.len() {
                return Err(shape());
            }
            for (index, value) in indices.into_iter().zip(sums) {
                values[index] = value;
            }
        }
        Ok(values)
    }

    /// Runs the two M projections in transcript order on a single device stream.
    pub fn device_splits(
        compiled: &CompiledLeaves,
        native: impl FnOnce(&[(PieceClass, &Omega)]) -> Result<Vec<F128>, BinaryJoltProverError> + Send,
        auxiliary: impl FnOnce(&[&TensorTerm]) -> Result<Vec<F128>, BinaryJoltProverError>,
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        Self::split_values(compiled, Self::no_offsets, native, auxiliary, false)
    }

    pub(super) fn split_values(
        compiled: &CompiledLeaves,
        offset_values: impl FnOnce(&[(usize, usize, &Omega)]) -> Result<Vec<F128>, BinaryJoltProverError>
            + Send,
        original_values: impl FnOnce(&[(PieceClass, &Omega)]) -> Result<Vec<F128>, BinaryJoltProverError>
            + Send,
        auxiliary_values: impl FnOnce(&[&TensorTerm]) -> Result<Vec<F128>, BinaryJoltProverError>,
        overlap_auxiliary: bool,
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        let pieces: Vec<_> = compiled
            .claims()
            .iter()
            .filter(|claim| claim.pieces().len() > 1)
            .flat_map(|claim| claim.pieces())
            .collect();
        let mut values = vec![F128::default(); pieces.len()];
        let mut original_indices = Vec::new();
        let mut original = Vec::new();
        let mut offset_indices = Vec::new();
        let mut offsets = Vec::new();
        let mut auxiliary_indices = Vec::new();
        let mut auxiliary = Vec::new();
        for (index, piece) in pieces.into_iter().enumerate() {
            match &piece.weight {
                PieceWeight::Original(omega) => {
                    original_indices.push(index);
                    original.push((piece.class, omega));
                }
                PieceWeight::Offsets(weights) => {
                    let PieceClass::BigintNative { ordinal, .. } = piece.class else {
                        return Err(shape());
                    };
                    for (offset, omega) in weights {
                        offset_indices.push(index);
                        offsets.push((ordinal, *offset, omega));
                    }
                }
                PieceWeight::Auxiliary(terms) => {
                    for term in terms {
                        auxiliary_indices.push(index);
                        auxiliary.push(term);
                    }
                }
            }
        }
        let overlap = overlap_auxiliary && !auxiliary.is_empty() && !original.is_empty();
        let original_span = tracing::info_span!("bitz.bridge_splits.native");
        let evaluate_native = || {
            original_span.in_scope(|| {
                let sums = original_values(&original)?;
                if sums.len() != original_indices.len() {
                    return Err(shape());
                }
                let offset_sums = if offsets.is_empty() {
                    Vec::new()
                } else {
                    offset_values(&offsets)?
                };
                if offset_sums.len() != offset_indices.len() {
                    return Err(shape());
                }
                Ok((sums, offset_sums))
            })
        };
        let evaluate_auxiliary = || {
            let _span = tracing::info_span!("bitz.bridge_splits.auxiliary").entered();
            if auxiliary.is_empty() {
                return Ok(());
            }
            let sums = auxiliary_values(&auxiliary)?;
            if sums.len() != auxiliary_indices.len() {
                return Err(shape());
            }
            for (index, value) in auxiliary_indices.into_iter().zip(sums) {
                values[index] += value;
            }
            Ok(())
        };
        let (sums, offset_sums) = if overlap {
            let mut native = None;
            // Keep CUDA submissions and their tracing on the caller's thread.
            let aux = rayon::in_place_scope(|scope| {
                scope.spawn(|_| native = Some(evaluate_native()));
                evaluate_auxiliary()
            });
            let native = native.ok_or_else(shape)??;
            aux?;
            native
        } else {
            let native = evaluate_native()?;
            evaluate_auxiliary()?;
            native
        };
        for (index, sum) in original_indices.into_iter().zip(sums) {
            values[index] = sum;
        }
        for (index, sum) in offset_indices.into_iter().zip(offset_sums) {
            values[index] += sum;
        }
        Ok(values)
    }

    pub(super) fn no_offsets(
        _: &[(usize, usize, &Omega)],
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        Err(shape())
    }
}
