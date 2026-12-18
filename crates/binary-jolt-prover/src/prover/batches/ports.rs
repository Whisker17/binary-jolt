//! Port members of a key with occupied port families: each family's
//! committed records, and the bound values the RAM batches left, read through
//! the verifier's [`PortBatchInputs`].

use super::FamilyInput;
use crate::bitz::bridge::bigint::port_weight_tables;
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::family::{BigintRecordSource, FamilyWitness};
use crate::plane::BinaryWitnessView;
use crate::prover::bigint::ports::port_classes;
use crate::stages::hosted::device::PortReplaySpec;
use crate::stages::link::keccak::port_record::port_records;
use crate::stages::link::ports::{
    prepare_ports_factored_with_replay, FactoredPortWeights, FamilyPortRecords, PreparedPortInput,
    PreparedPorts,
};
use crate::stages::router::cycles::{PortLinkRecord, PortLinkRecords};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{straddle::Family, MemoryFamily};
use binary_jolt_isa::PortCall;
use binary_jolt_verifier::bitz::bridge::ports::{PortPrefix, PortProvider, PortView, PortWeights};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorChallenges;
use binary_jolt_verifier::stages::memory::read::Output as ReadOutput;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::stages::memory::value::Output as ValueOutput;
use binary_jolt_verifier::stages::reduce::ports::{
    late_links, FlavourLowering, LateInputs, PortBatchInputs, PortFamilies, Selector,
};
use binary_jolt_verifier::stages::router::cycles::Output as RouterOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::F128;
use std::sync::Arc;

/// Non-trivial record cubes (`log_records > 0`) stay factored end-to-end so large
/// pushed columns never materialize dense `ports × lanes × 2^m` host banks.
const DENSE_HOST_WEIGHT_LOG_CAP: usize = 0;

enum PushedTable {
    Empty,
    Dense([Vec<Vec<F128>>; 2]),
    Factored(FactoredPortWeights),
}

impl PushedTable {
    fn from_weights(weights: &PortWeights<'_>) -> Result<Self, BinaryJoltProverError> {
        let (_, _, log_records) = weights.geometry();
        if log_records > DENSE_HOST_WEIGHT_LOG_CAP {
            Ok(Self::Factored(FactoredPortWeights::from_port_weights(
                weights,
            )?))
        } else {
            Ok(Self::Dense([
                port_weight_tables(weights, PortView::In)?,
                port_weight_tables(weights, PortView::Out)?,
            ]))
        }
    }

    fn factored(&self) -> Option<&FactoredPortWeights> {
        match self {
            Self::Factored(factored) => Some(factored),
            Self::Empty | Self::Dense(_) => None,
        }
    }

    #[inline]
    fn evaluate(&self, port: usize, view: PortView, row: usize) -> F128 {
        match self {
            Self::Empty => F128::default(),
            Self::Dense(tables) => tables
                .get(view.index())
                .and_then(|ports| ports.get(port))
                .and_then(|table| table.get(row))
                .copied()
                .unwrap_or_default(),
            Self::Factored(factored) => factored.evaluate_row(port, view, row),
        }
    }
}

/// Prepares the Bytecode port members over every occupied family in key order: the Keccak
/// table's padded records, then each Xbigint class's traced calls, each
/// family's late link from `late` after its members. `None`
/// without touching the transcript when no family is occupied.
pub(super) fn prepare<S: BitsCommitmentScheme, T: PreparedTranscript>(
    checked: &CheckedInputs<'_, S>,
    (family, resident_ports): (Option<&FamilyInput<'_>>, bool),
    outputs: (&ReadOutput, &ValueOutput),
    prefix: Option<&PortPrefix<'_>>,
    (r_bit, late, router): (&[F128], LateInputs<'_>, &RouterOutput),
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Option<PreparedPorts>, BinaryJoltProverError> {
    let ports = checked.port_families();
    if ports.is_empty() {
        return Ok(None);
    }
    let _span = tracing::info_span!("rv64i.reduce.ports").entered();
    let PortBatchInputs {
        fields,
        mut points,
        bounds,
    } = PortBatchInputs::new(checked, outputs, prefix, (r_bit, Some(router)))?;
    points.r_3 = late.class_point(checked.port_links());
    let replay = PortReplaySpec {
        before_ports: transcript
            .integer_prover_transcript()
            .duplex_sponge_state
            .clone(),
        late_values: late.values.clone(),
        keccak_addresses: late.keccak_addresses.to_vec(),
        has_prefix: prefix.is_some(),
    };
    let late =
        late_links(ports, checked.port_links(), late).map_err(BinaryJoltVerifierError::from)?;
    let links: Vec<_> = late
        .iter()
        .map(|link| link.as_ref().map(|link| link.family()))
        .collect();
    let records = if resident_ports {
        resident_family_records(ports)?
    } else {
        let family_input = family.ok_or_else(shape)?;
        family_records_for_input(checked, family_input)?
    };
    let weights = ports
        .families()
        .iter()
        .zip(&records)
        .map(|(geometry, records)| {
            if matches!(records, FamilyPortRecords::Resident { .. }) {
                return Ok(PushedTable::Empty);
            }
            let Some(weights) = prefix.and_then(|prefix| prefix.weights(geometry.id)) else {
                return Ok(PushedTable::Empty);
            };
            PushedTable::from_weights(weights)
        })
        .collect::<Result<Vec<_>, BinaryJoltProverError>>()?;
    let factored: Vec<_> = weights.iter().map(PushedTable::factored).collect();
    let pushed: Vec<_> = weights
        .iter()
        .map(|table| move |port: usize, view: PortView, row: usize| table.evaluate(port, view, row))
        .collect();
    let witnesses: Vec<_> = (records.into_iter().zip(bounds).zip(&pushed))
        .map(|((records, bound), pushed)| PreparedPortInput {
            records,
            bound,
            pushed,
        })
        .collect();
    prepare_ports_factored_with_replay(
        ports,
        &witnesses,
        &factored,
        &links,
        (&points, fields),
        replay,
        transcript,
        vectors,
    )
}

fn resident_family_records(
    ports: &PortFamilies,
) -> Result<Vec<FamilyPortRecords>, BinaryJoltProverError> {
    ports
        .families()
        .iter()
        .map(|geometry| {
            let shift = u32::try_from(geometry.family.records).map_err(|_| shape())?;
            let calls = 1usize.checked_shl(shift).ok_or_else(shape)?;
            let live = match &geometry.family.selector {
                Selector::Tiles(tiles) => usize::try_from(tiles.live()).map_err(|_| shape())?,
                Selector::Flags => {
                    let cap = geometry.capacity().map_err(BinaryJoltVerifierError::from)?;
                    usize::try_from(cap).map_err(|_| shape())?.min(calls)
                }
            };
            Ok(FamilyPortRecords::Resident { live })
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn family_records<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    witness: &FamilyWitness,
) -> Result<Vec<FamilyPortRecords>, BinaryJoltProverError> {
    family_records_inner(checked, witness, false)
}

fn family_records_for_input<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    family: &FamilyInput<'_>,
) -> Result<Vec<FamilyPortRecords>, BinaryJoltProverError> {
    family_records_inner(checked, family.witness, family.resident_bigint().is_some())
}

fn family_records_inner<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    witness: &FamilyWitness,
    force_resident_bigint: bool,
) -> Result<Vec<FamilyPortRecords>, BinaryJoltProverError> {
    let mut bigint = None;
    let classes = checked
        .families()
        .bigint_placement()
        .map(port_classes)
        .transpose()?;
    let families = checked.port_families().families();
    let mut records = Vec::with_capacity(families.len());
    for geometry in families {
        let family_records = match geometry.kind() {
            Ok(MemoryFamily::Keccak) => {
                let partition = keccak_partition(geometry.id)?;
                let keccak = witness.keccak_port_records(partition).ok_or_else(shape)?;
                let calls = 1usize << geometry.family.records;
                let trimmed = if keccak.len() <= calls {
                    let live = keccak
                        .iter()
                        .rposition(|record| {
                            record.flags.iter().any(|&flag| flag)
                                || record.cycle != 0
                                || record.bases.iter().any(|&base| base != 0)
                                || record.increment.iter().any(|&word| word != 0)
                        })
                        .map_or(0, |last| last + 1);
                    &keccak[..live]
                } else {
                    keccak
                };
                FamilyPortRecords::Host(port_records(partition, trimmed)?.into())
            }
            Ok(MemoryFamily::Bigint) => {
                let [FlavourLowering {
                    call: PortCall::Bigint(flavour),
                    ..
                }] = geometry.family.lowering.flavours()
                else {
                    return Err(shape());
                };
                let classes = classes.as_ref().ok_or_else(shape)?;
                let ordinal = usize::from(flavour.index());
                let placed = classes.get(ordinal).copied().flatten().ok_or_else(shape)?;
                if force_resident_bigint
                    || matches!(
                        witness.bigint_source(),
                        Some(BigintRecordSource::Resident(_))
                    )
                {
                    FamilyPortRecords::Resident { live: placed.live }
                } else {
                    if bigint.is_none() {
                        let traced = witness.bigint_records().ok_or_else(shape)?;
                        bigint = Some(traced.port_records(classes)?);
                    }
                    let class = (bigint.as_mut())
                        .and_then(|groups| groups.get_mut(ordinal))
                        .ok_or_else(shape)?;
                    FamilyPortRecords::Host(std::mem::take(class).into())
                }
            }
            Err(error) => {
                let family = geometry
                    .family
                    .lowering
                    .straddle_family()
                    .ok_or(error)
                    .map_err(BinaryJoltVerifierError::from)?;
                let records = Family::ALL
                    .into_iter()
                    .zip(&witness.straddles)
                    .find_map(|(kind, records)| (kind == family).then_some(records))
                    .ok_or_else(shape)?;
                FamilyPortRecords::Host(Arc::clone(records))
            }
        };
        records.push(family_records);
    }
    Ok(records)
}

/// Each port link's `(flavour, σ(g))` records (or resident device markers), flag
/// families then classes, and the `ADVICE` cycles that flag links read. Empty for a
/// key without port links.
pub(in crate::prover) fn link_records<'a, S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    family: Option<&FamilyInput<'_>>,
    witness: BinaryWitnessView<'a>,
) -> Result<(Vec<PortLinkRecords>, &'a [usize]), BinaryJoltProverError> {
    let links = checked.port_links();
    if links.is_empty() {
        return Ok((Vec::new(), &[]));
    }
    let mut records = Vec::with_capacity(links.flags.len() + links.classes.len());
    for link in &links.flags {
        let family = family.map(|input| input.witness).ok_or_else(shape)?;
        let partition = keccak_partition(link.family)?;
        let keccak = family.keccak_port_records(partition).ok_or_else(shape)?;
        records.push(PortLinkRecords::Host(
            keccak
                .iter()
                .map(|record| PortLinkRecord {
                    flavour: record.flags.iter().position(|&flag| flag),
                    cycle: record.cycle,
                })
                .collect(),
        ));
    }
    if !links.classes.is_empty() {
        let family_input = family.ok_or_else(shape)?;
        let placement = checked.families().bigint_placement().ok_or_else(shape)?;
        let classes = port_classes(placement)?;
        for link in &links.classes {
            let ordinal = link
                .family
                .checked_sub(PortProvider::Bigint(0).family())
                .ok_or_else(shape)?;
            let placed = classes.get(ordinal).copied().flatten().ok_or_else(shape)?;
            if let Some(resident) = family_input.resident_bigint() {
                records.push(PortLinkRecords::Resident {
                    family_id: link.family,
                    bridge: Arc::clone(resident.bridge()),
                });
            } else {
                let bigint = family_input.witness.bigint_records().ok_or_else(shape)?;
                let cycles = bigint.pointers.get(ordinal).ok_or_else(shape)?;
                if cycles.len() != placed.live {
                    return Err(shape());
                }
                records.push(PortLinkRecords::Host(
                    cycles
                        .iter()
                        .map(|&cycle| PortLinkRecord {
                            flavour: Some(0),
                            cycle,
                        })
                        .collect(),
                ));
            }
        }
    }
    let advice = if links.flags.is_empty() {
        &[]
    } else {
        witness.precompile_cycles().ok_or_else(shape)?.advice()
    };
    Ok((records, advice))
}

fn keccak_partition(family: usize) -> Result<KeccakPartition, BinaryJoltProverError> {
    KeccakPartition::ALL
        .into_iter()
        .find(|&partition| RamPortPlan::keccak_family(partition) == family)
        .ok_or_else(shape)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test fixtures panic on invalid setup"
)]
mod tests {
    use super::*;
    use crate::key::StaticBytecode;
    use crate::plane::{BinaryJoltWitness, WitnessTraceRef};
    use crate::stages::hosted::device::{DeviceCompletion, DeviceMemberTerminal};
    use crate::stages::hosted::HostedProver;
    use crate::state::{
        BinaryProofState, Host, HostMembers, MemberGroup, PublishHosted, TakeHosted,
        TakeHostedOutcomes,
    };
    use binary_jolt_arith::{Bytecode, Configuration, CycleFacts, Layout};
    use binary_jolt_isa::{decode_instruction, Profile};
    use jolt_kernels::ApplyState;
    use jolt_poly::UnivariatePoly;
    use jolt_sumcheck::{ProveRounds, SumcheckError};

    struct DummyPortMember(u128);

    impl ProveRounds<F128> for DummyPortMember {
        fn num_rounds(&self) -> usize {
            1
        }
        fn prove_round(
            &mut self,
            _: Option<F128>,
            _: usize,
            _: F128,
        ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
            Ok(UnivariatePoly::new(vec![F128::from_raw(self.0)]))
        }
        fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
            Ok(())
        }
    }

    impl HostedProver for DummyPortMember {
        fn degrees(&self) -> &[usize] {
            &[16]
        }
        fn input_claim(&self) -> F128 {
            F128::from_raw(self.0)
        }
        fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
            Ok(Vec::new())
        }
    }

    // keep: (a) Bytecode host queue preserves MemberGroup::Ports partition across HostMembers, TakeHosted, PublishHosted::from_device and TakeHostedOutcomes
    #[test]
    fn bytecode_ports_queue_preserves_group_partition() {
        let layout =
            Layout::from_admitted_widths(3, 5, 0, Configuration::RV64I, &[1, 2], &[3, 2]).unwrap();
        let program: Vec<_> = [0x0040_006f, 0x0040_006f, 0x0040_006f, 0xff5f_f06f]
            .into_iter()
            .enumerate()
            .map(|(i, w)| decode_instruction(w, 4 * i as u64, false, &Profile::RV64I).unwrap())
            .collect();
        let bytecode =
            StaticBytecode::new(Arc::new(Bytecode::preprocess(&program, &layout).unwrap()))
                .unwrap();
        let facts: Vec<_> = (0..4)
            .map(|i| CycleFacts {
                bytecode_index: i,
                next_pc: 4 * u64::from((i + 1) % 4),
                ..CycleFacts::default()
            })
            .collect();
        let witness = BinaryJoltWitness::from_facts(layout, bytecode, &facts, vec![]).unwrap();
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            panic!("expected narrow trace");
        };
        let mut state = BinaryProofState::for_witness(trace).unwrap();
        state.apply_state(HostMembers {
            group: MemberGroup::Binary,
            members: vec![Box::new(DummyPortMember(10))],
        });
        state.apply_state(HostMembers {
            group: MemberGroup::Ports,
            members: vec![Box::new(DummyPortMember(20)), Box::new(DummyPortMember(30))],
        });
        let taken = state.apply_state(TakeHosted(Host::Bytecode)).unwrap();
        assert_eq!(taken.len(), 3);
        let terminals: Vec<_> = (0..3)
            .map(|i| DeviceMemberTerminal {
                coefficient: F128::from_raw(1),
                final_claim: F128::from_raw(100 + i as u128),
                output_claims: Vec::new(),
                completion: DeviceCompletion::Wire,
            })
            .collect();
        let publish = PublishHosted::from_device(
            Host::Bytecode,
            taken,
            &[F128::from_raw(7)],
            terminals,
            None,
        )
        .unwrap();
        state.apply_state(publish).unwrap();
        let port_outcomes = state.apply_state(TakeHostedOutcomes(MemberGroup::Ports));
        assert_eq!(port_outcomes.len(), 2);
        assert_eq!(port_outcomes[0].final_claim, F128::from_raw(101));
        assert_eq!(port_outcomes[1].final_claim, F128::from_raw(102));
    }
}
