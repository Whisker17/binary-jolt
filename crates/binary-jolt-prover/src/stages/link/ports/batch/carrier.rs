//! A port member with its bound target and, for its family's first member,
//! the family's endpoint fields.

use super::super::{port, port_error, PortProver};
#[cfg(not(target_os = "zkvm"))]
use crate::stages::hosted::device::PortReplaySpec;
use crate::stages::hosted::device::{
    missing_completion, DeviceCompletion, HostedDeviceSpec, PortCarrierSpec, PortSendSpec,
    PortTableSpec, SymbolicPortFamily,
};
use crate::stages::hosted::HostedProver;
use crate::stages::link::RecordPrepareError;
use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
use binary_jolt_verifier::stages::reduce::ports::{
    EndpointField, Functional, PortEndpoint, PortError, PortFamily, PortPoints, PortReads,
};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

/// What a family's first member needs to value its fields.
pub(super) struct FamilySend {
    pub family: PortFamily,
    pub points: PortPoints,
    pub mirror: Vec<Vec<MirrorCoefficients>>,
    /// The family table of each read functional.
    pub opened: BTreeMap<Functional, usize>,
    /// Semantic source and lane window of each shared family table.
    pub tables: Vec<PortTableSpec>,
    pub endpoint: Arc<OnceLock<PortEndpoint>>,
    #[cfg(not(target_os = "zkvm"))]
    pub replay: Option<PortReplaySpec>,
}

impl FamilySend {
    fn fields(&self, lane: &[F128]) -> Result<Vec<EndpointField>, PortError> {
        let reads = PortReads::compile(&self.family, &self.points, lane, Some(&self.mirror))?;
        self.family.endpoint_from_reads(&reads)
    }

    /// Each field's linear part at the family endpoint `(ℓ*, g*)`. A field
    /// is its functionals' common linear part, so it is the table of any of
    /// them at the endpoint plus that functional's constant.
    fn endpoint(&self, member: &PortProver) -> Result<PortEndpoint, RecordPrepareError> {
        let family = &self.family;
        let point = member.challenges()?;
        let (lane, record) = (point.split_at_checked(family.lane_bits())).ok_or(port(
            PortError::Geometry("an endpoint shorter than its lanes"),
        ))?;
        let fields = self.fields(lane).map_err(port)?;
        let values = (fields.iter())
            .map(|field| {
                let (table, constant) = (field.functionals.iter())
                    .find_map(|(functional, constant)| {
                        Some((*self.opened.get(functional)?, *constant))
                    })
                    .ok_or_else(|| port_error("a sent field without a table"))?;
                Ok(member.table_endpoint(table)? + constant)
            })
            .collect::<Result<_, RecordPrepareError>>()?;
        Ok(PortEndpoint {
            fields,
            values,
            record: record.to_vec(),
        })
    }
}

/// Host CPU prover or device-only symbolic member view inside [`Carrier`].
pub(super) enum CarrierBody {
    Host(PortProver),
    Symbolic {
        family: Arc<SymbolicPortFamily>,
        member: usize,
    },
}

/// A port member claiming its family's bound target. Only the family's
/// first member sends outputs, the family's fields at its endpoint; the
/// others send nothing.
pub(super) struct Carrier {
    pub body: CarrierBody,
    /// The member's target from the family's bound values.
    pub input: F128,
    pub send: Option<FamilySend>,
    pub family_code: Option<u16>,
}

impl ProveRounds<F128> for Carrier {
    fn num_rounds(&self) -> usize {
        match &self.body {
            CarrierBody::Host(inner) => inner.num_rounds(),
            CarrierBody::Symbolic { family, member } => {
                family.lanes() + family.records() - family.members()[*member].offset
            }
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let _span =
            tracing::info_span!("mext.ports.round", family = self.family_code, round).entered();
        match &mut self.body {
            CarrierBody::Host(inner) => inner.prove_round(bind, round, previous_claim),
            CarrierBody::Symbolic { .. } => Err(SumcheckError::backend(port_error(
                "resident port carrier requires device projection",
            ))),
        }
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let _span = tracing::info_span!("mext.ports.finish", family = self.family_code).entered();
        match &mut self.body {
            CarrierBody::Host(inner) => inner.finish_rounds(bind),
            CarrierBody::Symbolic { .. } => Err(SumcheckError::backend(port_error(
                "resident port carrier requires device projection",
            ))),
        }
    }
}

impl HostedProver for Carrier {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        let send = self.send.as_ref().map(|send| PortSendSpec {
            family: &send.family,
            points: &send.points,
            mirror: &send.mirror,
            opened: &send.opened,
            #[cfg(not(target_os = "zkvm"))]
            replay: send.replay.as_ref(),
            tables: &send.tables,
        });
        match &self.body {
            CarrierBody::Host(inner) => Some(HostedDeviceSpec::PortCarrier(PortCarrierSpec {
                relation: inner.relation(),
                kernel: Some(inner.device_port()?.kernel),
                symbolic: None,
                send,
            })),
            CarrierBody::Symbolic { family, member } => {
                let spec = family.member_spec(*member)?;
                Some(HostedDeviceSpec::PortCarrier(PortCarrierSpec {
                    relation: family.members().get(*member)?.relation,
                    kernel: None,
                    symbolic: Some(spec),
                    send,
                }))
            }
        }
    }

    fn complete_from_device(
        &self,
        point: &[F128],
        wire: &[F128],
        completion: DeviceCompletion,
    ) -> Result<(), SumcheckError<F128>> {
        if !matches!(completion, DeviceCompletion::Wire) {
            return Err(missing_completion("port endpoint state"));
        }
        let Some(send) = &self.send else {
            return if wire.is_empty() {
                Ok(())
            } else {
                Err(missing_completion("port sending member"))
            };
        };
        let (lane, record) = point
            .split_at_checked(send.family.lane_bits())
            .ok_or_else(|| missing_completion("port endpoint point"))?;
        let fields = send.fields(lane).map_err(SumcheckError::backend)?;
        if fields.len() != wire.len() {
            return Err(missing_completion("port endpoint wire fields"));
        }
        send.endpoint
            .set(PortEndpoint {
                fields,
                values: wire.to_vec(),
                record: record.to_vec(),
            })
            .map_err(|_| SumcheckError::backend(PortError::Geometry("a family sends once")))
    }

    fn degrees(&self) -> &[usize] {
        match &self.body {
            CarrierBody::Host(inner) => inner.degrees(),
            CarrierBody::Symbolic { family, member } => &family.members()[*member].degrees,
        }
    }

    fn serial_group(/* hotpath-ok: one parallel pass */ &self) -> Option<&RoundGroupKey> {
        match &self.body {
            CarrierBody::Host(inner) => inner.serial_group(),
            CarrierBody::Symbolic { family, .. } => Some(family.identity()),
        }
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let CarrierBody::Host(inner) = &self.body else {
            return Err(SumcheckError::backend(port_error(
                "resident port carrier requires device completion",
            )));
        };
        let Some(send) = &self.send else {
            return Ok(Vec::new());
        };
        let endpoint = send.endpoint(inner).map_err(SumcheckError::backend)?;
        let values = endpoint.values.clone();
        send.endpoint
            .set(endpoint)
            .map_err(|_| SumcheckError::backend(PortError::Geometry("a family sends once")))?;
        Ok(values)
    }
}
