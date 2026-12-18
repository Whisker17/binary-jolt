//! Cycle links and the single gather share the native cycle point.

use crate::{
    bitz::bridge::{
        bigint::{increment_claim, BigintCycleValues, RegisteredBigint},
        bigint_record::BigintRecordReduction,
        claims::PendingCycleClaim,
        coverage::{RecordReduction, RegisteredProduct},
        gather::{CycleGather, CYCLE_DEGREE},
        ports::{OffsetGather, PortPrefix},
        reads::ReadPlan,
        straddle::{Bound, Straddles},
    },
    commitment::BitsCommitmentScheme,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    proof::{CycleInputs, LinkPresence, RouterCycleValues},
    stages::{
        hosted::{self, HostInput, HostedMember},
        reduce::cycles::bits_reduction::BitsColumnClaim,
        router::cycles::{
            ports::check_port_advice_coverage,
            verify::{self, Inputs, Output},
        },
    },
    statement::{CheckedInputs, FamilyDescriptor},
    transcript::SessionTranscript,
    verifier::{
        bigint::{merge_columns, JoinedCycle},
        reduce::in_batch,
        RouterSession,
    },
};
use binary_jolt_arith::FamilyKind;
use jolt_field::F128;
use jolt_verifier::VerifierError;

const STAGE: &str = "router.cycles";
type Read<T> = Result<T, BinaryJoltVerifierError>;

pub struct CycleSession {
    pub output: Output,
    pub values: RouterCycleValues,
    pub integer: Vec<RecordReduction>,
    pub(super) products: Vec<(Vec<F128>, F128)>,
    pub bigint: Vec<BigintRecordReduction>,
    pub bigint_values: Option<BigintCycleValues>,
    pub columns: Option<BitsColumnClaim<F128>>,
    pending: Pending,
    bound: Bound,
}

#[derive(Default)]
struct Pending {
    integer: Option<PendingCycleClaim>,
    products: Vec<PendingCycleClaim>,
    bigint: Option<PendingCycleClaim>,
    hash: Option<PendingCycleClaim>,
    scalar: Option<PendingCycleClaim>,
}

impl Pending {
    fn split<T, V>(router: &RouterSession<'_, '_, T, V>) -> Read<Self> {
        let Some(prefix) = &router.prefix else {
            return Ok(Self::default());
        };
        let pending = &prefix.pending;
        let n = router.coverage.as_ref().map_or(0, |m| m.gathers().len());
        let b = router.bigint.as_ref().map_or(0, |b| b.gathers().len());
        let (integer, rest) = pending
            .alphas
            .split_at_checked(n)
            .ok_or(ProofDecodeError::ProofShape)?;
        let g: usize = router.products.iter().map(|p| p.gathers().len()).sum();
        let (mut binary, rest) = rest
            .split_at_checked(g)
            .ok_or(ProofDecodeError::ProofShape)?;
        let (bigint, rest) = rest
            .split_at_checked(b)
            .ok_or(ProofDecodeError::ProofShape)?;
        let (hash, scalar) = rest
            .split_at_checked(router.hash.as_ref().map_or(0, |h| h.len()))
            .ok_or(ProofDecodeError::ProofShape)?;
        let residual = prefix.port_exit.trace(pending.residual);
        if scalar.len() != 2 * router.straddles.0.len()
            || (scalar.is_empty() && n + g + b == 0 && residual != F128::default())
        {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let part = |alphas: &[F128], residual| {
            (!alphas.is_empty()).then(|| PendingCycleClaim {
                r_bit: pending.r_bit.clone(),
                alphas: alphas.to_vec(),
                residual,
            })
        };
        let mut products = Vec::with_capacity(router.products.len());
        for product in &router.products {
            let alphas = binary
                .split_off(..product.gathers().len())
                .ok_or(ProofDecodeError::ProofShape)?;
            let share = if b == 0 && binary.is_empty() {
                residual
            } else {
                F128::default()
            };
            products.push(part(alphas, share).ok_or(ProofDecodeError::ProofShape)?);
        }
        Ok(Self {
            products,
            integer: part(
                integer,
                if b + g == 0 {
                    residual
                } else {
                    F128::default()
                },
            ),
            bigint: part(bigint, residual),
            hash: part(hash, F128::default()),
            scalar: part(
                &scalar.iter().step_by(2).copied().collect::<Vec<_>>(),
                if n + g + b == 0 {
                    residual
                } else {
                    F128::default()
                },
            ),
        })
    }

    fn check_gathers(&self, integer: bool, bigint: bool) -> Result<(), ProofDecodeError> {
        if (integer && self.integer.is_none()) || (bigint && self.bigint.is_none()) {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(())
    }

    fn claim(&self) -> Option<F128> {
        self.bigint
            .as_ref()
            .or(self.products.last())
            .or(self.integer.as_ref())
            .or(self.scalar.as_ref())
            .map(|p| p.residual)
    }
}

impl CycleSession {
    pub(crate) fn port_prefix<'a>(
        &'a self,
        bigint: Option<&'a RegisteredBigint>,
        hash: Option<&'a [OffsetGather; 2]>,
        straddles: &'a Straddles,
        deltas: &[F128],
        families: &FamilyDescriptor,
    ) -> Read<Option<PortPrefix<'a>>> {
        let placement = families.bigint_placement();
        let providers = placement.map_or(0, |p| p.ported().count());
        let (bigint_deltas, hash_deltas) = deltas
            .split_at_checked(providers)
            .ok_or(ProofDecodeError::ProofShape)?;
        let bigint = placement
            .zip(bigint)
            .zip(self.pending.bigint.as_ref())
            .map(|((placement, registered), pending)| {
                registered.port_prefix(placement, pending, bigint_deltas)
            })
            .transpose()?
            .flatten();
        let hash = hash
            .zip(self.pending.hash.as_ref())
            .map(|(hash, pending)| {
                PortPrefix::new(
                    families
                        .keccak_ports()
                        .iter()
                        .map(|table| table.shape.gather_geometry()),
                    hash.iter().zip(pending.alphas.iter().copied()),
                    &pending.r_bit,
                    hash_deltas,
                )
            })
            .transpose()?
            .flatten();
        let scalar = self
            .pending
            .scalar
            .as_ref()
            .map(|p| {
                straddles.prefix(
                    &p.r_bit,
                    *p.alphas.first().ok_or(ProofDecodeError::ProofShape)?,
                    &self.bound,
                )
            })
            .transpose()?
            .flatten();
        Ok(PortPrefix::join(PortPrefix::join(bigint, hash), scalar))
    }
}

struct CycleBatch {
    output: Output,
    values: RouterCycleValues,
    bigint_values: Option<BigintCycleValues>,
    weights: Vec<F128>,
    reads: Vec<F128>,
    products: Vec<(Vec<F128>, Vec<F128>, ReadPlan)>,
    scalar_fields: Vec<F128>,
}

impl<T: SessionTranscript, V> RouterSession<'_, '_, T, V> {
    fn cycle_batch<S: BitsCommitmentScheme>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
        pending: &Pending,
        plan: Option<&ReadPlan>,
    ) -> Read<CycleBatch> {
        pending.check_gathers(
            self.coverage.is_some() || plan.is_some(),
            self.bigint.is_some(),
        )?;
        let Inputs {
            batch,
            claims,
            points: input_points,
        } = verify::from_upstream(checked, &self.outer, &self.slots).map_err(|error| {
            VerifierError::StageClaimSumcheckFailed {
                stage: STAGE.to_owned(),
                reason: error.to_string(),
            }
        })?;
        let families = checked.families();
        let port_links = checked.port_links();
        let r_bit = self.slots.x.get(..6).ok_or(ProofDecodeError::ProofShape)?;
        let channel = &mut self.channel;
        let (challenges, ports, straddle_draws) =
            self.phases
                .with(&mut channel.stream, &mut channel.transcript, |t, v| {
                    verify::draw_links(checked, &batch, t, v)
                })?;
        let inputs = CycleInputs::read(
            &mut channel.stream,
            LinkPresence::of_families(families),
            port_links,
        )?;
        let degrees = vec![CYCLE_DEGREE; checked.log_T()];
        let hosts: Vec<_> = inputs
            .ports()
            .iter()
            .copied()
            .map(|claim| HostInput::new(&degrees, claim))
            .chain(
                pending
                    .claim()
                    .map(|claim| HostInput::derived(&degrees, claim)),
            )
            .chain(
                inputs
                    .straddle()
                    .into_iter()
                    .flatten()
                    .map(|claim| HostInput::new(&degrees, claim)),
            )
            .collect();
        let rounds = hosted::reduce_stream(
            STAGE,
            &batch.geometry()?,
            &batch.native_claims(&claims, &challenges)?,
            &hosts,
            channel,
        )?;
        let points = batch.derive_opening_points(rounds.native_point(), &input_points)?;
        let mut outputs =
            inputs.read_native(&mut channel.stream, checked.layout().configuration())?;
        outputs.read_ports(&mut channel.stream, port_links)?;
        let weights = channel
            .stream
            .vector(self.coverage.as_ref().map_or(0, |m| m.gathers().len()))?;
        let reads = channel.stream.vector(plan.map_or(0, |p| p.len()))?;
        if self.products.len() != pending.products.len() {
            return Err(ProofDecodeError::ProofShape.into());
        }
        let mut reflected = None;
        let mut products = Vec::with_capacity(self.products.len());
        for product in &self.products {
            let plan = ReadPlan::new(product.gathers().iter().map(|g| g.source), checked.layout())?;
            let weights = channel.stream.vector(product.gathers().len())?;
            let reads = channel.stream.vector(plan.len())?;
            if product.family() == FamilyKind::GfMultiply {
                reflected = Some(channel.stream.values::<3>()?);
            }
            products.push((weights, reads, plan));
        }
        let bigint_values = self
            .bigint
            .as_ref()
            .map(|_| -> Read<_> {
                let fields = channel
                    .stream
                    .vector(BigintCycleValues::field_count(families)?)?;
                Ok(BigintCycleValues::from_fields(&fields, families)?)
            })
            .transpose()?;
        let scalar_plan = self.straddles.plan();
        let traces = self.straddles.traces();
        let scalar_fields = channel.stream.vector(traces.len() + scalar_plan.len())?;
        let values = outputs.read_straddle(&mut channel.stream)?;
        let port_members =
            port_links.members(&ports, &values.ports, &values, checked.log_T(), r_bit)?;
        let integer = self
            .coverage
            .as_ref()
            .zip(pending.integer.as_ref())
            .zip(plan)
            .map(|((m, p), plan)| {
                CycleGather::new(
                    checked.log_T(),
                    p,
                    m.gathers(),
                    &values,
                    (&weights, &reads, plan),
                )
            })
            .transpose()?;
        let bigint = self
            .bigint
            .as_ref()
            .zip(pending.bigint.as_ref())
            .zip(bigint_values.as_ref())
            .map(|((b, p), cycle)| b.cycle_member(families, p, cycle, &values))
            .transpose()?;
        let binary = self
            .products
            .iter()
            .zip(&pending.products)
            .zip(&products)
            .map(|((reg, p), (w, r, plan))| {
                CycleGather::with_reflected(
                    checked.log_T(),
                    p,
                    reg.gathers(),
                    &values,
                    (w, r, plan),
                    reflected.filter(|_| reg.family() == FamilyKind::GfMultiply),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let scalar = pending
            .scalar
            .as_ref()
            .map(|p| {
                let (weights, reads) = scalar_fields.split_at(traces.len());
                CycleGather::new(
                    checked.log_T(),
                    p,
                    &traces,
                    &values,
                    (weights, reads, &scalar_plan),
                )
            })
            .transpose()?;
        let gather = JoinedCycle::new(
            integer
                .iter()
                .chain(&binary)
                .map(|m| m as &dyn HostedMember)
                .chain(bigint.iter().map(|m| m as &dyn HostedMember))
                .chain(scalar.iter().map(|m| m as &dyn HostedMember)),
        );
        let mut straddle_members = Vec::new();
        let straddle = if let Some(cells) = &values.straddle {
            let draws = straddle_draws.ok_or(ProofDecodeError::ProofShape)?;
            straddle_members = cells.members(&draws, checked.log_T())?;
            Some((draws, cells.clone()))
        } else {
            None
        };
        let members: Vec<&dyn HostedMember> = port_members
            .iter()
            .map(|m| m as &dyn HostedMember)
            .chain(gather.as_ref().map(|m| m as &dyn HostedMember))
            .chain(straddle_members.iter().map(|m| m as &dyn HostedMember))
            .collect();
        let claims = verify::expand_for_batch(&values, &batch);
        batch.validate_output_claims(&claims)?;
        let endpoints = batch.check_outputs(
            &input_points,
            &claims,
            &points,
            &challenges,
            &rounds,
            &members,
        )?;
        if endpoints.len() != members.len() {
            return Err(ProofDecodeError::ProofShape.into());
        }
        hosted::append_outputs(
            &mut channel.transcript,
            &batch.opening_values(&claims),
            &members,
        );
        let output = Output {
            claims,
            points,
            straddle,
            ports,
            port_inc_link: values.ports.inc_link,
            reflected,
        };
        let r_3 = output.r_3();
        if gather.is_some()
            && endpoints
                .get(port_members.len())
                .is_none_or(|e| e.point != r_3)
        {
            return Err(ProofDecodeError::ProofShape.into());
        }
        Ok(CycleBatch {
            output,
            values,
            bigint_values,
            weights,
            reads,
            products,
            scalar_fields,
        })
    }

    pub fn read_cycles<S: BitsCommitmentScheme>(
        &mut self,
        checked: &CheckedInputs<'_, S>,
    ) -> Read<CycleSession> {
        let pending = Pending::split(self)?;
        let plan = self
            .coverage
            .as_ref()
            .map(|_| checked.prepared_integer().map(|i| i.read_plan()))
            .transpose()?;
        let CycleBatch {
            output,
            values,
            bigint_values,
            weights,
            reads,
            products: product_reads,
            scalar_fields,
        } = self
            .cycle_batch(checked, &pending, plan)
            .map_err(|error| in_batch(error, STAGE))?;
        let families = checked.families();
        let r_bit = self.slots.x.get(..6).ok_or(ProofDecodeError::ProofShape)?;
        let r_3 = output.r_3();
        let channel = &mut self.channel;
        let bound = self
            .straddles
            .bind(&scalar_fields, &mut channel.transcript)?;
        let mut columns = None;
        let mut bigint = Vec::new();
        let classes = families.bigint_placement().zip(bigint_values.as_ref());
        if let Some(((placement, cycle), registered)) = classes.zip(self.bigint.as_ref()) {
            bigint = self
                .phases
                .with(&mut channel.stream, &mut channel.transcript, |t, v| {
                    registered.prepare(placement, cycle, r_bit, r_3, (t, v))
                })?;
            columns = merge_columns(
                columns,
                increment_claim(cycle.inc, families, r_bit, &mut channel.transcript)?,
            );
        }
        let mut residual = None;
        let mut products = Vec::with_capacity(product_reads.len());
        for (weights, reads, plan) in product_reads {
            let [count] = channel.stream.values()?;
            residual = Some(RegisteredProduct::residual(
                residual.as_ref().unwrap_or(&values),
                count,
                &mut channel.transcript,
            )?);
            columns = merge_columns(
                columns,
                plan.column_claim(&reads, r_bit, &mut channel.transcript)?,
            );
            products.push((weights, count));
        }
        let remaining = residual.as_ref().unwrap_or(&values);
        let integer = if let Some((m, plan)) = self.coverage.as_ref().zip(plan) {
            let coverage = m.read_coverage(channel, (remaining, classes))?;
            let reductions =
                self.phases
                    .with(&mut channel.stream, &mut channel.transcript, |t, v| {
                        m.prepare(&weights, coverage, r_bit, r_3, (t, v))
                    })?;
            columns = merge_columns(
                columns,
                plan.column_claim(&reads, r_bit, &mut channel.transcript)?,
            );
            reductions
        } else {
            check_port_advice_coverage(remaining, F128::default(), classes)
                .map_err(|error| in_batch(error.into(), STAGE))?;
            Vec::new()
        };
        Ok(CycleSession {
            output,
            values,
            integer,
            products,
            bigint,
            bigint_values,
            columns,
            pending,
            bound,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (e) An absent prefix must not silently remove a required cycle gather.
    #[test]
    fn missing_cycle_gather_claim_fails_closed() {
        let pending = Pending::default();
        for (integer, bigint) in [(true, false), (false, true), (true, true)] {
            assert!(matches!(
                pending.check_gathers(integer, bigint),
                Err(ProofDecodeError::ProofShape)
            ));
        }
        assert!(pending.check_gathers(false, false).is_ok());
    }
}
