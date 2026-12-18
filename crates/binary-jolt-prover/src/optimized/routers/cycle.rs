use super::*;

/// One member descriptor of the owned five-shape `RoutersCycleCore` group,
/// whose finish extracts the word claims. Variant coefficients alone are
/// checked against the relation's derived terms.
#[derive(Default)]
pub struct RouterCycleVariantPrepare;

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RouterCycleVariant<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RouterCycleVariantPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RouterCycleVariant<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RouterCycleVariant<F128>>>,
        KernelError<F128>,
    > {
        prepare_cycle::<Self, D>(session, witness, inputs)
    }
}

impl CycleAdapter for RouterCycleVariantPrepare {
    type Relation = RouterCycleVariant<F128>;
    const ROUTER: Router = Router::Variant;
    const VALIDATES_DERIVED: bool = true;

    fn points(relation: &Self::Relation) -> (&[F128], &[F128]) {
        (relation.r_1(), relation.x())
    }

    fn sends_advice(relation: &Self::Relation) -> bool {
        relation.sends_advice()
    }

    fn output(
        finished: &RouterFinished,
        source: F128,
        factors: &FactorValues<'_>,
        _additive: Option<F128>,
        advice: Option<F128>,
        _inc: bool,
    ) -> Result<RouterCycleVariantOutputClaims<F128>, SumcheckKernelError<F128>> {
        let terms = &finished.variant_terms;
        let rs1_value = finished.word(SourceWord::Rs1Value)?;
        let rs2_value = finished.word(SourceWord::Rs2Value)?;
        let rd_pre_value = finished.word(SourceWord::RdPreValue)?;
        let imm = finished.word(SourceWord::Imm)?;
        let fall_through_pc = finished.word(SourceWord::FallThroughPC)?;
        let pc_plus_imm = finished.word(SourceWord::PCPlusImm)?;
        let pc = finished.word(SourceWord::PC)?;
        let next_pc = finished.word(SourceWord::NextPC)?;
        let mut variant_bits = terms
            .words
            .iter()
            .try_fold(source + terms.one, |sum, term| {
                Ok::<_, SumcheckKernelError<F128>>(
                    sum + finished.word(term.word)? * term.coefficient,
                )
            })?;
        for (weight, value) in terms
            .count_weights
            .into_iter()
            .zip(finished.straddle_counts)
        {
            if let Some(value) = value {
                variant_bits += weight * value;
            }
        }
        let [straddle_load, straddle_store] = finished.straddle_counts;
        // The capture opening is the delayed words' share of the source-list sum.
        let mut capture = None;
        for term in &terms.words {
            if matches!(term.word, SourceWord::PrevAddress | SourceWord::PrevFT2) {
                *capture.get_or_insert(F128::from_raw(0)) +=
                    finished.word(term.word)? * term.coefficient;
            }
        }
        Ok(RouterCycleVariantOutputClaims {
            rs1_value,
            rs2_value,
            rd_pre_value,
            imm,
            fall_through_pc,
            pc_plus_imm,
            pc,
            next_pc,
            variant_bits,
            variant: factor_value(factors, Factor::Variant)?,
            capture,
            advice,
            straddle_load,
            straddle_store,
        })
    }

    fn validate(
        finished: &RouterFinished,
        relation: &Self::Relation,
        input_points: &RouterCycleVariantInputClaims<Vec<F128>>,
        output_points: &RouterCycleVariantOutputClaims<Vec<F128>>,
        challenges: &NoChallenges<F128>,
    ) -> Result<(), SumcheckKernelError<F128>> {
        let terms = &finished.variant_terms;
        // The delayed words' weights enter through the capture opening, which
        // carries no derived term.
        for (term, got) in terms
            .words
            .iter()
            .filter(|term| !matches!(term.word, SourceWord::PrevAddress | SourceWord::PrevFT2))
            .map(|term| (RouterCycleDerived::WordWeight(term.slot), term.coefficient))
            .chain(std::iter::once((RouterCycleDerived::OneWeight, terms.one)))
        {
            let id = DerivedId::RouterCycle(Router::Variant, term);
            let expected =
                relation.derive_output_term(&id, input_points, output_points, challenges)?;
            if got != expected {
                return Err(SumcheckKernelError::DerivedTableDrift {
                    id: id.into(),
                    expected,
                    got,
                });
            }
        }
        Ok(())
    }
}

/// One member descriptor of the owned five-shape `RoutersCycleCore` group,
/// whose finish extracts the word claims. Variant coefficients alone are
/// checked against the relation's derived terms.
#[derive(Default)]
pub struct RouterCycleShiftPrepare;

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RouterCycleShift<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RouterCycleShiftPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RouterCycleShift<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RouterCycleShift<F128>>>,
        KernelError<F128>,
    > {
        prepare_cycle::<Self, D>(session, witness, inputs)
    }
}

impl CycleAdapter for RouterCycleShiftPrepare {
    type Relation = RouterCycleShift<F128>;
    const ROUTER: Router = Router::Shift;

    fn points(relation: &Self::Relation) -> (&[F128], &[F128]) {
        (relation.r_1(), relation.x())
    }

    fn output(
        finished: &RouterFinished,
        _source: F128,
        factors: &FactorValues<'_>,
        _additive: Option<F128>,
        _advice: Option<F128>,
        _inc: bool,
    ) -> Result<RouterCycleShiftOutputClaims<F128>, SumcheckKernelError<F128>> {
        Ok(RouterCycleShiftOutputClaims {
            rs2_value: finished.word(SourceWord::Rs2Value)?,
            shift_kind: factor_value(factors, Factor::ShiftKind)?,
            pos_ra_0: factor_value(factors, Factor::Pos(0))?,
            pos_ra_1: factor_value(factors, Factor::Pos(1))?,
        })
    }
}

/// One member descriptor of the owned five-shape `RoutersCycleCore` group,
/// whose finish extracts the word claims. Variant coefficients alone are
/// checked against the relation's derived terms.
#[derive(Default)]
pub struct RouterCycleMemoryPrepare;

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RouterCycleMemory<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RouterCycleMemoryPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RouterCycleMemory<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RouterCycleMemory<F128>>>,
        KernelError<F128>,
    > {
        prepare_cycle::<Self, D>(session, witness, inputs)
    }
}

impl CycleAdapter for RouterCycleMemoryPrepare {
    type Relation = RouterCycleMemory<F128>;
    const ROUTER: Router = Router::Memory;

    fn points(relation: &Self::Relation) -> (&[F128], &[F128]) {
        (relation.r_1(), relation.x())
    }

    fn sends_inc(relation: &Self::Relation) -> bool {
        relation.sends_inc()
    }

    fn output(
        finished: &RouterFinished,
        _source: F128,
        factors: &FactorValues<'_>,
        _additive: Option<F128>,
        _advice: Option<F128>,
        inc: bool,
    ) -> Result<RouterCycleMemoryOutputClaims<F128>, SumcheckKernelError<F128>> {
        Ok(RouterCycleMemoryOutputClaims {
            ram_read_value: finished.word(SourceWord::RamReadValue)?,
            rd_pre_value: finished.word(SourceWord::RdPreValue)?,
            access_kind: factor_value(factors, Factor::AccessKind)?,
            pos_ra_0: factor_value(factors, Factor::Pos(0))?,
            inc: inc.then(|| finished.word(SourceWord::Inc)).transpose()?,
        })
    }
}

/// One member descriptor of the owned five-shape `RoutersCycleCore` group,
/// whose finish extracts the word claims. Variant coefficients alone are
/// checked against the relation's derived terms.
#[derive(Default)]
pub struct RouterCycleComparePrepare;

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RouterCycleCompare<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RouterCycleComparePrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RouterCycleCompare<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RouterCycleCompare<F128>>>,
        KernelError<F128>,
    > {
        prepare_cycle::<Self, D>(session, witness, inputs)
    }
}

impl CycleAdapter for RouterCycleComparePrepare {
    type Relation = RouterCycleCompare<F128>;
    const ROUTER: Router = Router::Compare;

    fn points(relation: &Self::Relation) -> (&[F128], &[F128]) {
        (relation.r_1(), relation.x())
    }

    fn output(
        finished: &RouterFinished,
        _source: F128,
        factors: &FactorValues<'_>,
        _additive: Option<F128>,
        _advice: Option<F128>,
        _inc: bool,
    ) -> Result<RouterCycleCompareOutputClaims<F128>, SumcheckKernelError<F128>> {
        Ok(RouterCycleCompareOutputClaims {
            rs1_value: finished.word(SourceWord::Rs1Value)?,
            rs2_value: finished.word(SourceWord::Rs2Value)?,
            imm: finished.word(SourceWord::Imm)?,
            key_kind: factor_value(factors, Factor::KeyKind)?,
            pos_ra_0: factor_value(factors, Factor::Pos(0))?,
            pos_ra_1: factor_value(factors, Factor::Pos(1))?,
        })
    }
}

/// One member descriptor of the owned five-shape `RoutersCycleCore` group,
/// whose finish extracts the word claims. Variant coefficients alone are
/// checked against the relation's derived terms.
#[derive(Default)]
pub struct RouterCycleBranchPrepare;

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RouterCycleBranch<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RouterCycleBranchPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RouterCycleBranch<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RouterCycleBranch<F128>>>,
        KernelError<F128>,
    > {
        prepare_cycle::<Self, D>(session, witness, inputs)
    }
}

impl CycleAdapter for RouterCycleBranchPrepare {
    type Relation = RouterCycleBranch<F128>;
    const ROUTER: Router = Router::Branch;

    fn points(relation: &Self::Relation) -> (&[F128], &[F128]) {
        (relation.r_1(), relation.x())
    }

    fn output(
        finished: &RouterFinished,
        _source: F128,
        factors: &FactorValues<'_>,
        additive: Option<F128>,
        _advice: Option<F128>,
        _inc: bool,
    ) -> Result<RouterCycleBranchOutputClaims<F128>, SumcheckKernelError<F128>> {
        Ok(RouterCycleBranchOutputClaims {
            fall_through_pc: finished.word(SourceWord::FallThroughPC)?,
            pc_plus_imm: finished.word(SourceWord::PCPlusImm)?,
            branch: factor_value(factors, Factor::Branch)?,
            should_branch: factor_value(factors, Factor::ShouldBranch)?,
            exit: additive,
        })
    }
}
