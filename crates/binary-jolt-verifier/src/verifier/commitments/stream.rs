//! The trace, arithmetic fronts and two initial batches share one verifier cursor.

use super::{bind_trace, commitment_geometry, TraceCommitment};
use crate::{
    advice::CheckedAdvisedExecution,
    bitz::{
        auxiliary::AuxPending,
        bigint::reads::advice_claims_with_plan,
        bridge::{
            bigint::RegisteredBigint,
            coverage::{RegisteredCoverage, RegisteredProduct},
            ports::OffsetGather,
            slots::{self, Prefix},
            straddle::{Straddles, ValuePoint},
        },
        front::{self, FrontError, IntegerFront},
        plan::BitzVersion,
    },
    commitment::{BitsCommitmentScheme, BitsGeometry},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::StreamPhases,
    proof::{
        stream::{Channel, ProofChannel},
        ExecutionStream, Header,
    },
    stages::{
        link::{keccak::framework::KeccakChain, keccak_port::link::LinkGeometry},
        reduce::cycles::family::TensorClaim,
        router::slots::Output as RouterOutput,
        spartan::lane::Output as SpartanOutput,
    },
    statement::CheckedInputs,
    transcript::SessionTranscript,
    verifier::{outer::verify_outer_with_products, reduce::in_batch},
    whir::WhirVerifierState,
};

type Read<T> = Result<T, BinaryJoltVerifierError>;

/// Intermediate obligations of the running verifier. The cycle and opening
/// stages still have to discharge them before a receipt can be issued.
pub struct RouterSession<'a, 'wire, T, V> {
    pub channel: ProofChannel<'wire, T>,
    pub phases: StreamPhases,
    pub trace: V,
    pub log_rows: usize,
    pub genesis: Option<WhirVerifierState>,
    pub auxiliary: Option<AuxPending>,
    pub arithmetic_claims: Option<Vec<TensorClaim>>,
    pub bigint_claims: Option<Vec<TensorClaim>>,
    pub bigint: Option<RegisteredBigint>,
    pub coverage: Option<RegisteredCoverage>,
    pub products: Vec<RegisteredProduct>,
    pub keccak: Option<KeccakChain<'a>>,
    pub hash: Option<[OffsetGather; 2]>,
    pub straddles: Straddles,
    pub outer: SpartanOutput,
    pub slots: RouterOutput,
    pub prefix: Option<Prefix>,
}

pub fn read_router<'a, 'wire, S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &'a CheckedInputs<'_, S>,
    header: &Header<'wire>,
    common: Option<&CheckedAdvisedExecution>,
    geometry: &'a [LinkGeometry],
) -> Read<RouterSession<'a, 'wire, T, S::VerifierState>> {
    read_body(checked, header.execution_stream(), common, geometry)
}

pub(in crate::verifier) fn read_body<'a, 'wire, S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &'a CheckedInputs<'_, S>,
    body: ExecutionStream<'_, 'wire>,
    common: Option<&CheckedAdvisedExecution>,
    geometry: &'a [LinkGeometry],
) -> Read<RouterSession<'a, 'wire, T, S::VerifierState>> {
    let log_rows = commitment_geometry(checked)?;
    let set = body.parameter_set;
    let mut stream = body.stream;
    let TraceCommitment {
        transcript,
        state,
        advice_state,
    } = bind_trace(checked, set, body.advice, common, log_rows, || {
        #[cfg(any(test, feature = "test-utils"))]
        crate::proof::header_probe::record_scheme_read();
        S::read_stream_commitment(
            &mut stream,
            BitsGeometry { log_rows },
            checked.trace_opening(),
            set,
        )
    })?;
    let mut channel = Channel { stream, transcript };
    let mut phases = StreamPhases::new(checked.phase_plan()?);
    let families = checked.families();
    let tables = families.keccak_ports();
    let mut keccak = if tables.is_empty() {
        None
    } else {
        Some(KeccakChain::from_layout(tables, geometry)?)
    };
    let plan = checked.chains()?;
    let chains = keccak
        .as_mut()
        .filter(|_| plan.has_shared_ticks())
        .map(|chain| (plan, chain, &mut phases));
    let config = checked.layout().configuration();
    let (mut front, shape) = if config.xbigint() {
        let shape = checked.bigint_arithmetic();
        let front = shape
            .map(|shape| {
                front::verify_arithmetic_stream(
                    shape,
                    &BitzVersion::XBIGINT,
                    &mut channel.stream,
                    &mut channel.transcript,
                    chains,
                )
            })
            .transpose()?;
        (front, shape)
    } else if config.m() {
        let prepared = checked.prepared_integer()?;
        let front = front::verify_prepared_stream(
            families,
            prepared,
            &mut channel.stream,
            &mut channel.transcript,
            chains,
        )?;
        (Some(front), prepared.arithmetic())
    } else {
        (None, None)
    };
    let (bigint, bigint_claims) = if families.has_bigint_records() {
        let front = front.as_ref().ok_or(FrontError::Shape)?;
        let placement = families.bigint_placement().ok_or(FrontError::Shape)?;
        let claims = advice_claims_with_plan(
            checked.bigint_layout().ok_or(FrontError::Shape)?,
            &front.normalized,
            placement,
            checked.bigint_advice.as_deref(),
        )
        .map_err(FrontError::from)?;
        let registered = phases.with(
            &mut channel.stream,
            &mut channel.transcript,
            |t, vectors| {
                RegisteredBigint::register(placement, &front.normalized.bigint_native, (t, vectors))
            },
        )?;
        (Some(registered), Some(claims))
    } else {
        (None, None)
    };
    let hash = if let Some(chain) = &mut keccak {
        chain
            .verify_native_stream(&mut channel.transcript, &mut phases, &mut channel.stream)
            .map_err(|error| in_batch(error, "prepare_hosts"))?;
        Some(chain.register_ram(&mut channel.transcript)?)
    } else {
        None
    };
    record!(stage("spartan.outer"));
    let (outer, auxiliary, product) = verify_outer_with_products(
        checked.log_T(),
        front.as_mut().zip(shape),
        checked.records()?,
        &mut channel,
        &mut phases,
    )
    .map_err(|error| {
        record!(sync(&channel.transcript));
        // The arithmetic prologue and auxiliary endpoint share the outer stream.
        if matches!(error, BinaryJoltVerifierError::Integer(_)) {
            error
        } else {
            in_batch(error, "spartan.outer")
        }
    })?;
    let (coverage, arithmetic_claims) =
        register_integer(checked, front.as_ref(), &mut channel, &mut phases)?;
    let mut gathers = coverage
        .as_ref()
        .map_or_else(Vec::new, |c| c.gathers().to_vec());
    let products = product
        .iter()
        .map(|endpoint| {
            phases.with(&mut channel.stream, &mut channel.transcript, |t, v| {
                RegisteredProduct::register(checked.records()?, endpoint, (t, v))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    for registered in &products {
        gathers.extend_from_slice(registered.gathers());
    }
    if let Some(registered) = &bigint {
        gathers.extend(registered.prefix_claims());
    }
    if let Some(hash) = &hash {
        gathers.extend(hash.iter().map(OffsetGather::prefix_claim));
    }
    let mut straddles = Straddles::default();
    for geometry in checked
        .port_families()
        .families()
        .iter()
        .filter(|g| g.family.lowering.straddle_family().is_some())
    {
        let point = phases.with(&mut channel.stream, &mut channel.transcript, |t, v| {
            ValuePoint::draw(geometry, checked.records()?, t, v)
        })?;
        let values = channel.stream.vector(3 + point.slot)?;
        let registration = phases.with(&mut channel.stream, &mut channel.transcript, |t, v| {
            point.register(geometry, &values, t, v)
        })?;
        gathers.push(registration.trace.clone());
        gathers.push(registration.ram.prefix_claim());
        straddles.0.push(registration);
    }
    let providers = tables.len()
        + families
            .bigint_placement()
            .map_or(0, |p| p.ported().count());
    record!(stage("router.slots"));
    let (slots, prefix) = slots::verify_stream(checked, &mut channel, &outer, &gathers, providers)
        .map_err(|error| {
            record!(sync(&channel.transcript));
            in_batch(error, "router.slots")
        })?;
    Ok(RouterSession {
        channel,
        phases,
        trace: state,
        log_rows,
        genesis: advice_state,
        auxiliary,
        arithmetic_claims,
        bigint_claims,
        bigint,
        coverage,
        products,
        keccak,
        hash,
        straddles,
        outer,
        slots,
        prefix,
    })
}

fn register_integer<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    front: Option<&IntegerFront>,
    channel: &mut ProofChannel<'_, T>,
    phases: &mut StreamPhases,
) -> Read<(Option<RegisteredCoverage>, Option<Vec<TensorClaim>>)> {
    if !checked.layout().configuration().m() {
        return Ok((None, None));
    }
    let placement = checked
        .families()
        .integer_placement()
        .ok_or(FrontError::Shape)?;
    let claims = front
        .map(|front| front::advice_claims(placement, &front.normalized))
        .transpose()?;
    let endpoints = front.map_or(&[][..], |front| front.normalized.native.as_slice());
    let registered = phases.with(
        &mut channel.stream,
        &mut channel.transcript,
        |t, vectors| RegisteredCoverage::register(placement, endpoints, (t, vectors)),
    )?;
    let sources = checked.prepared_integer()?.composition().sources();
    if !registered
        .gathers()
        .iter()
        .map(|gather| gather.source)
        .eq(sources.iter().copied())
    {
        return Err(ProofDecodeError::ProofShape.into());
    }
    // An enabled but empty M table has no cycle gather. The router still
    // checks the advice coverage equation with a zero M contribution.
    let coverage = checked
        .families()
        .has_integer_records()
        .then_some(registered);
    Ok((coverage, claims))
}
