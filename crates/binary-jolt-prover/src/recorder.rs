//! Native output claims absorb separately in the symbolic relation's output order.
use binary_jolt_transcript::{
    schedule::Output,
    sumcheck::{append_scheduled_round, BINARY_ROUND_ENCODING},
};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    grind_round, ClearSumcheckRecorder, CompressedSumcheckProof, RecordedSumcheck, RoundEncoding,
    SumcheckError, SumcheckRecorder,
};
use jolt_transcript::{FieldTranscript, ProverTranscript, Transcript};
use jolt_verifier::VerifierError;
use std::ops::Range;

/// The default binds every claim. An audited stage can restrict input
/// absorbs to the wire ranges and exclude already bound output cells.
#[derive(Default)]
pub struct ClaimLayout {
    inputs: Vec<Range<usize>>,
    wire_only: bool,
    derived: Vec<Range<usize>>,
    skip: Vec<Range<usize>>,
}

/// How the prover binds a claim at its position in the batch.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ClaimBinding {
    Skip,
    Absorb,
    Send,
}

impl ClaimLayout {
    pub(crate) fn derived_inputs() -> Self {
        Self {
            wire_only: true,
            ..Self::default()
        }
    }

    pub(crate) fn send_inputs(mut self, range: Range<usize>) -> Self {
        self.inputs.push(range);
        self
    }

    pub(crate) fn derived_outputs(mut self, range: Range<usize>) -> Self {
        self.derived.push(range);
        self
    }

    pub fn skip_outputs(mut self, range: Range<usize>) -> Self {
        self.skip.push(range);
        self
    }

    pub fn input(&self, index: usize) -> ClaimBinding {
        if self.inputs.iter().any(|range| range.contains(&index)) {
            ClaimBinding::Send
        } else if self.wire_only {
            ClaimBinding::Skip
        } else {
            ClaimBinding::Absorb
        }
    }

    pub fn output(&self, index: usize) -> ClaimBinding {
        if self.skip.iter().any(|range| range.contains(&index)) {
            ClaimBinding::Skip
        } else if self.derived.iter().any(|range| range.contains(&index)) {
            ClaimBinding::Absorb
        } else {
            ClaimBinding::Send
        }
    }
}

#[derive(Default)]
pub struct ClaimRecorder {
    inner: ClearSumcheckRecorder<F128>,
    layout: ClaimLayout,
}

impl ClaimRecorder {
    pub fn derived_inputs() -> Self {
        Self::with_layout(ClaimLayout::derived_inputs())
    }

    pub(crate) fn with_layout(layout: ClaimLayout) -> Self {
        Self {
            layout,
            ..Self::default()
        }
    }

    pub fn skip_outputs(mut self, range: Range<usize>) -> Self {
        self.layout = self.layout.skip_outputs(range);
        self
    }
}

impl SumcheckRecorder<F128> for ClaimRecorder {
    type Proof = CompressedSumcheckProof<F128>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
        for (index, claim) in claims.iter().enumerate() {
            if self.layout.input(index) != ClaimBinding::Skip {
                transcript.append(claim);
            }
        }
    }

    fn absorb_round<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.absorb_round_with_encoding(polynomial, degree, BINARY_ROUND_ENCODING, transcript)
    }

    fn absorb_round_with_encoding<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.inner
            .absorb_round_with_encoding(polynomial, degree, encoding, transcript)
    }

    fn finish<T>(
        self,
        outputs: &[F128],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        for (index, output) in outputs.iter().enumerate() {
            if self.layout.output(index) != ClaimBinding::Skip {
                transcript.append(output);
            }
        }
        self.inner.finish(&[], transcript)
    }
}

/// Sends one batch at its transcript calls. Input claims are derived unless
/// selected, and output claims are sent unless the verifier recomputes them.
pub struct StreamRecorder<'a> {
    output: &'a mut Output,
    label: &'static str,
    layout: ClaimLayout,
    round: usize,
    coefficients: Vec<F128>,
    nonce: Vec<u64>,
}

impl<'a> StreamRecorder<'a> {
    pub fn new(output: &'a mut Output, label: &'static str) -> Self {
        Self {
            output,
            label,
            layout: ClaimLayout::default(),
            round: 0,
            coefficients: Vec::new(),
            nonce: Vec::new(),
        }
    }

    pub(crate) fn with_layout(mut self, layout: ClaimLayout) -> Self {
        self.layout = layout;
        self
    }

    pub fn derived_inputs(mut self) -> Self {
        self.layout.wire_only = true;
        self
    }

    pub fn send_inputs(mut self, range: Range<usize>) -> Self {
        self.layout.inputs.push(range);
        self
    }

    pub fn derived_outputs(mut self, range: Range<usize>) -> Self {
        self.layout = self.layout.derived_outputs(range);
        self
    }

    pub fn skip_outputs(mut self, range: Range<usize>) -> Self {
        self.layout.skip.push(range);
        self
    }

    fn send_claim(&mut self, binding: ClaimBinding, kind: &'static str, claim: F128) {
        if binding == ClaimBinding::Send {
            self.output
                .append(self.label, kind, &claim.to_raw().to_le_bytes());
        }
    }

    pub(crate) fn send_input(&mut self, index: usize, claim: F128) {
        self.send_claim(self.layout.input(index), "input", claim);
    }

    pub(crate) fn send_exit(&mut self, value: F128) {
        self.output
            .append(self.label, "exit", &value.to_raw().to_le_bytes());
    }
}

impl SumcheckRecorder<F128> for StreamRecorder<'_> {
    type Proof = CompressedSumcheckProof<F128>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
        for (index, claim) in claims.iter().enumerate() {
            let binding = self.layout.input(index);
            if binding != ClaimBinding::Skip {
                self.send_claim(binding, "input", *claim);
                transcript.append(claim);
            }
        }
    }

    fn absorb_round<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        self.absorb_round_with_encoding(polynomial, degree, BINARY_ROUND_ENCODING, transcript)
    }

    fn absorb_round_with_encoding<T>(
        &mut self,
        polynomial: &UnivariatePoly<F128>,
        degree: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        if degree == 0 || !matches!(encoding, RoundEncoding::ScheduledWidth) {
            return Err(SumcheckError::backend(
                VerifierError::StageClaimSumcheckFailed {
                    stage: self.label.to_owned(),
                    reason: "expected a nonempty scheduled round".to_owned(),
                },
            ));
        }
        let terms = polynomial.coefficients();
        if let Some(got) = terms
            .iter()
            .rposition(|c| *c != F128::default())
            .filter(|&i| i > degree)
        {
            return Err(SumcheckError::DegreeBoundExceeded { got, max: degree });
        }
        // The preceding claim determines the linear term, even for degree one.
        self.coefficients.clear();
        self.coefficients
            .try_reserve_exact(degree)
            .map_err(|_| SumcheckError::DegreeOverflow { degree })?;
        self.coefficients
            .push(terms.first().copied().unwrap_or_default());
        self.coefficients
            .extend(terms.iter().skip(2).take(degree - 1).copied());
        self.coefficients.resize(degree, F128::default());
        self.output.fields(self.label, &self.coefficients);
        append_scheduled_round(transcript, &self.coefficients);

        self.nonce.clear();
        grind_round::<F128, _>(degree, self.round, &mut self.nonce, transcript)?;
        if let Some(word) = self.nonce.first() {
            self.output.append(self.label, "nonce", &word.to_le_bytes());
        }
        self.round += 1;
        Ok(transcript.challenge()?)
    }

    fn finish<T>(
        mut self,
        outputs: &[F128],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>>
    where
        T: FieldTranscript<F128> + ProverTranscript,
    {
        for (index, claim) in outputs.iter().enumerate() {
            let binding = self.layout.output(index);
            if binding != ClaimBinding::Skip {
                self.send_claim(binding, "output", *claim);
                transcript.append(claim);
            }
        }
        // The upstream driver requires a recording even when every round has been sent.
        ClearSumcheckRecorder::new().finish(&[], transcript)
    }
}
