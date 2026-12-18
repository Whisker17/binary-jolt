use super::*;

impl<'a> Body<'a> {
    pub(super) fn first(
        &mut self,
        first: FirstRound,
        rows: OpeningRows<'a>,
        observer: &mut impl FnMut(Event),
    ) {
        observer(Event::Released(ReleasePoint::FirstPass));
        self.record = Some(RoundRecord::Scalar(first.coefficients()));
        self.fold = Fold::First(first, rows);
    }

    pub(super) fn first_affine(
        &mut self,
        first: FirstAffine,
        rows: OpeningRows<'a>,
        observer: &mut impl FnMut(Event),
    ) {
        observer(Event::Released(ReleasePoint::FirstPass));
        self.record = Some(RoundRecord::Affine(first.record()));
        self.fold = Fold::FirstAffine(first, rows);
    }

    /// Sends level 0's fold to the backend that holds the rows; the backend
    /// answers with the first round's record.
    pub(super) fn fold_backend<E>(
        &mut self,
        left: (&[F128], F128),
        right: Option<(&[F128], F128, F128)>,
        samples: (&[F128], F128),
        rows: usize,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        let Some(Current::BackendOracle { oracle_binding }) = &self.oracle else {
            return Err(invalid(0).into());
        };
        let level = self.level()?;
        let request = LevelFold::new(&self.table, self.context.schedule(), 0, 0)?;
        let rounds = request.remaining();
        let form = if rounds == 0 {
            FoldForm::Scalar
        } else {
            level.kind.fold_form()
        };
        if Some(request.input_len()) != rows.checked_mul(2)
            || (form == FoldForm::Scalar && rounds != 0 && !samples.0.is_empty())
        {
            return Err(invalid(0).into());
        }
        let fold = measure::run(observer, Phase::BridgeTables, || {
            let _site = measure::site("bridge_tables", 0, None);
            LevelZeroFold::new(
                oracle_binding.clone(),
                left,
                right,
                samples,
                level,
                request.input_len(),
                engine.compact_bridges(),
            )
        })?;
        {
            let _site = measure::site("bridge_pass", 0, None);
            match form {
                FoldForm::Scalar if self.batch_windows && rounds != 0 => {
                    self.fold = Fold::Pending(AffineLevelInput::Zero(fold));
                }
                FoldForm::Affine => self.start_backend(AffineLevelInput::Zero(fold), engine)?,
                FoldForm::Scalar => {
                    let record = engine.begin_level_zero_scalar(fold)?;
                    if record.is_some() != (rounds != 0) {
                        return Err(invalid(0).into());
                    }
                    self.record = record.map(RoundRecord::Scalar);
                    self.fold = Fold::Backend(rounds);
                }
            }
        }
        observer(Event::Start(Phase::LaterRounds));
        self.later_rounds = true;
        Ok(())
    }

    pub(super) fn start_backend<E>(
        &mut self,
        input: AffineLevelInput,
        engine: &mut HostEngine<'a, E>,
    ) -> Result<(), PcsExecutionError<E>> {
        if self.batch_windows {
            self.fold = Fold::Pending(input);
            return Ok(());
        }
        let level = self.level()?;
        if level.kind.fold_form() == FoldForm::Scalar {
            let rounds = level.k;
            let record = engine.begin_scalar_level(input)?;
            if record.is_some() != (rounds != 0) {
                return Err(invalid(self.level).into());
            }
            self.record = record.map(RoundRecord::Scalar);
            self.fold = Fold::Backend(rounds);
            return Ok(());
        }
        let (rounds, record) = match input {
            AffineLevelInput::Zero(request) => {
                (request.rounds(), engine.begin_level_zero(request)?)
            }
            AffineLevelInput::Induced(request) => (request.rounds(), engine.begin_level(request)?),
            AffineLevelInput::Joined(request) => (request.rounds(), engine.begin_join(request)?),
        };
        self.record = Some(RoundRecord::Affine(record));
        self.fold = Fold::Backend(rounds);
        Ok(())
    }

    pub(in crate::open) fn take_batch(&mut self) -> Option<AffineLevelInput> {
        match std::mem::replace(&mut self.fold, Fold::Backend(0)) {
            Fold::Pending(input) => Some(input),
            fold => {
                self.fold = fold;
                None
            }
        }
    }

    pub(in crate::open) fn pending_closing(&self) -> bool {
        matches!(self.fold, Fold::Closing)
    }

    pub(in crate::open) fn record_batch(
        &mut self,
        kind: WindowKind,
        records: RunRecords,
    ) -> Result<(), WhirError> {
        let level = self.level()?;
        let bits = match kind {
            WindowKind::Closing => &self.context.schedule().parameters().closing_grind_bits,
            WindowKind::Level(form) if form == level.kind.fold_form() => &level.fold_grind_bits,
            WindowKind::Level(_) => return Err(invalid(self.level)),
        };
        let width = match kind {
            WindowKind::Level(form) => form.slots(),
            WindowKind::Closing => 2,
        };
        if records.computed.len() != bits.len() * width
            || records.nonces.len() != bits.iter().flatten().count()
        {
            return Err(invalid(self.level));
        }
        let mut supplied = records.nonces.into_iter();
        let nonces = bits
            .iter()
            .map(|bits| {
                bits.map(|_| {
                    supplied
                        .next()
                        .flatten()
                        .and_then(|nonce| u32::try_from(nonce).ok())
                        .ok_or(WhirError::Transcript)
                })
                .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        match kind {
            WindowKind::Closing => {
                self.closing_rounds
                    .extend_from_slice(records.computed.as_chunks::<2>().0);
                self.closing_nonces = nonces;
                self.fold = Fold::Idle;
            }
            WindowKind::Level(form) => {
                self.nonces = nonces;
                match form {
                    FoldForm::Affine => self.rounds.extend(
                        records
                            .computed
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(RoundRecord::Affine),
                    ),
                    FoldForm::Scalar => self.rounds.extend(
                        records
                            .computed
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .copied()
                            .map(RoundRecord::Scalar),
                    ),
                }
            }
        }
        Ok(())
    }

    pub(in crate::open) fn begin<E>(
        &mut self,
        index: usize,
        batch: Option<(u32, Option<u32>, Nonce)>,
        inputs: Inputs<'_>,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        self.level = index;
        if let Some((lambda, gamma, grind)) = batch {
            self.batch_nonce = nonce(inputs, grind)?;
            let previous = self
                .context
                .schedule()
                .levels()
                .get(index.checked_sub(1).ok_or_else(|| invalid(index))?)
                .ok_or_else(|| invalid(index))?;
            let samples = weights(inputs, &self.points, gamma, previous.c)?;
            let plan = InductionPlan::new(
                &self.table,
                ClaimWeights {
                    samples,
                    lambda: value(inputs, lambda)?,
                    previous,
                    positions: &self.positions,
                },
            )?;
            let _site = measure::site("induction", index, None);
            if self.numeric.is_none() && self.kept.is_some() {
                let level = self.level()?;
                let request = LevelInduction::new(index, plan, level)?;
                return self.begin_kept(request, engine, observer);
            }
            self.numeric
                .as_mut()
                .ok_or_else(|| invalid(index))?
                .induce(plan, observer)?;
            observer(Event::Released(ReleasePoint::Induction(index)));
        }
        if matches!(self.fold, Fold::Idle) {
            self.start_rounds(0, None, observer)?;
        }
        Ok(())
    }

    fn start_rounds(
        &mut self,
        completed: usize,
        scalar_coefficients: Option<[F128; 2]>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), WhirError> {
        let index = self.level;
        let request = LevelFold::new(&self.table, self.context.schedule(), index, completed)?;
        observer(Event::Start(Phase::LaterRounds));
        self.later_rounds = true;
        let _site = measure::site("fold", index, None);
        let numeric = self.numeric.as_mut().ok_or_else(|| invalid(index))?;
        numeric.check_input(request)?;
        if request.remaining() == 0 {
            return Ok(());
        }
        if request.level().kind.fold_form() == FoldForm::Affine {
            let (fold, record) = numeric.dense.start_affine_level(
                request.level().c,
                request.remaining(),
                request.boundary(),
            )?;
            self.fold = Fold::Affine(fold);
            self.record = Some(RoundRecord::Affine(record));
        } else {
            let (fold, record) = numeric.dense.start_scalar_level(
                request.remaining(),
                request.boundary(),
                scalar_coefficients,
            )?;
            self.fold = Fold::Scalar(fold);
            self.record = Some(RoundRecord::Scalar(record));
        }
        Ok(())
    }

    pub(in crate::open) fn round(&self) -> Result<RoundRecord, WhirError> {
        self.record.ok_or_else(|| invalid(self.level))
    }

    pub(in crate::open) fn bind<E>(
        &mut self,
        draws: ValueRange,
        grind: Nonce,
        inputs: Inputs<'_>,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        let level = self.level;
        let round = self.round()?;
        self.rounds.push(round);
        self.nonces.push(nonce(inputs, grind)?);
        let challenges = values(inputs, draws)?;
        let a = challenges.first().copied().ok_or_else(|| invalid(level))?;
        let _site = measure::site("fold", level, Some(self.rounds.len() - 1));
        match &mut self.fold {
            Fold::First(_, _) => {
                let Fold::First(first, owner) = std::mem::replace(&mut self.fold, Fold::Idle)
                else {
                    return Err(invalid(level).into());
                };
                let shape = self.level()?;
                let next_scalar_round = shape.k > 1 && shape.kind.fold_form() == FoldForm::Scalar;
                let (folded, coefficients) =
                    measure::run(observer, Phase::BridgeFirstFold, || {
                        if next_scalar_round {
                            first
                                .fold_with_coefficients(owner.as_ref(), a)
                                .map(|(folded, coefficients)| (folded, Some(coefficients)))
                        } else {
                            first.fold(owner.as_ref(), a).map(|folded| (folded, None))
                        }
                    })?;
                observer(Event::Released(ReleasePoint::FirstFold));
                drop(owner);
                self.numeric = Some(HostNumeric::new(folded)?);
                self.record = None;
                self.start_rounds(1, coefficients, observer)?;
            }
            Fold::FirstAffine(_, _) => {
                let Fold::FirstAffine(first, owner) = std::mem::replace(&mut self.fold, Fold::Idle)
                else {
                    return Err(invalid(level).into());
                };
                let b = challenges.get(1).copied().ok_or_else(|| invalid(level))?;
                let single_round = self.level()?.k == 1;
                if single_round {
                    let (folded, carry) = measure::run(observer, Phase::BridgeFirstFold, || {
                        first.fold(owner.as_ref(), [a, b])
                    })?;
                    observer(Event::Released(ReleasePoint::FirstFold));
                    drop(owner);
                    self.numeric = Some(HostNumeric::new(folded)?);
                    self.record = None;
                    self.overflow = carry.into_vec();
                    self.start_rounds(1, None, observer)?;
                } else {
                    let release = level + 1 < self.context.schedule().levels().len();
                    let (dense, carry, affine_level, next_record) =
                        measure::run(observer, Phase::BridgeFirstFold, || {
                            first.fold_into_level(owner.as_ref(), [a, b], release)
                        })?;
                    observer(Event::Released(ReleasePoint::FirstFold));
                    drop(owner);
                    self.numeric = Some(HostNumeric::from_dense(dense));
                    self.carry_overflow = Some(carry);
                    observer(Event::Start(Phase::LaterRounds));
                    self.later_rounds = true;
                    self.fold = Fold::Affine(affine_level);
                    self.record = Some(RoundRecord::Affine(next_record));
                }
            }
            Fold::Scalar(fold) => {
                let numeric = self.numeric.as_mut().ok_or_else(|| invalid(level))?;
                self.record = fold
                    .bind_round(&mut numeric.dense, a)?
                    .map(RoundRecord::Scalar);
            }
            Fold::Affine(fold) => {
                let b = challenges.get(1).copied().ok_or_else(|| invalid(level))?;
                let numeric = self.numeric.as_mut().ok_or_else(|| invalid(level))?;
                self.record = fold
                    .bind_round(&mut numeric.dense, AffineResponse { a, b })?
                    .map(RoundRecord::Affine);
                if let Some(carry) = &mut self.carry_overflow {
                    carry.fold([a, b])?;
                }
            }
            Fold::Backend(remaining) => {
                *remaining = remaining.checked_sub(1).ok_or_else(|| invalid(level))?;
                let record = match round.form() {
                    FoldForm::Affine => {
                        let b = challenges.get(1).copied().ok_or_else(|| invalid(level))?;
                        engine.bind_level_zero([a, b])?.map(RoundRecord::Affine)
                    }
                    FoldForm::Scalar => engine.bind_level_zero_scalar(a)?.map(RoundRecord::Scalar),
                };
                if record.is_some() != (*remaining != 0) {
                    return Err(invalid(level).into());
                }
                self.record = record;
            }
            Fold::Idle | Fold::Closing | Fold::Pending(_) => return Err(invalid(level).into()),
        }
        Ok(())
    }

    pub(in crate::open) fn closing_round(&mut self) -> Result<[F128; 2], WhirError> {
        let _site = measure::site(
            "final_tail",
            self.context.schedule().levels().len(),
            Some(self.closing_rounds.len()),
        );
        let record = if let Some(numeric) = &self.numeric {
            closing::coefficients(&numeric.dense)?
        } else {
            let Some(RoundRecord::Scalar(record)) = self.record.take() else {
                return Err(invalid(self.level));
            };
            record
        };
        self.closing_rounds.push(record);
        Ok(record)
    }

    pub(in crate::open) fn closing_bind<E>(
        &mut self,
        challenge: F128,
        nonce: Option<u32>,
        engine: &mut HostEngine<'a, E>,
    ) -> Result<(), PcsExecutionError<E>> {
        if let Some(numeric) = &mut self.numeric {
            closing::fold(&mut numeric.dense, challenge)?;
        } else {
            let next = engine.bind_level_zero_scalar(challenge)?;
            if next.is_some() != (self.closing_rounds.len() < self.context.schedule().res()) {
                return Err(invalid(self.level).into());
            }
            self.record = next.map(RoundRecord::Scalar);
        }
        self.closing_nonces.push(nonce);
        Ok(())
    }
}
