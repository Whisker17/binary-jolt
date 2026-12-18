use super::{failure, FamilyWitness, TraceCalls};
use crate::error::BinaryJoltProverError;
use crate::stages::link::binary::BinaryRecordTable;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::{FamilyKind, Layout};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::link::binary as binary_records;
use binary_jolt_verifier::stages::link::keccak_port::{
    KeccakPortError, KeccakPortRecord, KeccakPortShape,
};
use binary_jolt_verifier::statement::FamilyDescriptor;
use rayon::prelude::*;
use std::borrow::Cow;
#[cfg(all(test, feature = "test-utils"))]
use std::cell::Cell;
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(all(test, feature = "test-utils"))]
std::thread_local! {
    pub(crate) static TABLE_BUILDS: Cell<usize> = const { Cell::new(0) };
}

impl FamilyWitness {
    /// Prepare the declared binary and Keccak records for committed placement.
    pub fn new(
        calls: &TraceCalls,
        descriptor: &FamilyDescriptor,
    ) -> Result<Option<Self>, BinaryJoltProverError> {
        if descriptor.first_present().is_none() && !descriptor.has_integer_records() {
            return Ok(None);
        }
        #[cfg(all(test, feature = "test-utils"))]
        TABLE_BUILDS.set(TABLE_BUILDS.get() + 1);
        let binary = binary_tables(&calls.records, descriptor)?;
        let mut keccak_port = [None, None];
        for family in descriptor.keccak_ports() {
            let records = calls
                .place_keccak(&family.shape, descriptor.layout())
                .map_err(failure)?;
            keccak_port[family.shape.partition().index()] = Some(Arc::from(records));
        }
        for &(_, flavour) in &calls.keccak_calls {
            if keccak_port[KeccakPartition::of(flavour).index()].is_none() {
                return Err(failure("Keccak records declared absent"));
            }
        }
        Ok(Some(Self {
            integer: None,
            bigint: None,
            binary,
            keccak_port,
            straddles: Default::default(),
            straddle_reads: Default::default(),
            straddle_witness: None,
        }))
    }
}

/// The descriptor's binary record tables over `records`, in shape order.
pub(crate) fn binary_tables(
    records: &ExecutionRecords,
    descriptor: &FamilyDescriptor,
) -> Result<Vec<BinaryRecordTable>, BinaryJoltProverError> {
    let shapes = binary_records::shapes(descriptor).map_err(BinaryJoltVerifierError::from)?;
    if shapes.is_empty() {
        return Ok(Vec::new());
    }
    let entries = descriptor.records().map_err(failure)?;
    shapes
        .iter()
        .map(|shape| {
            let gf = shape.is_gf();
            let kind = if gf {
                FamilyKind::GfMultiply
            } else {
                FamilyKind::CarrylessMultiply
            };
            Ok(match &entries {
                Cow::Borrowed(entries) => {
                    let tiles = entries.class_tiles(kind).map_err(failure)?;
                    if gf {
                        BinaryRecordTable::gf_tiled(&records.gf, shape, &tiles)?
                    } else {
                        BinaryRecordTable::carryless_tiled(&records.carryless, shape, &tiles)?
                    }
                }
                Cow::Owned(_) if gf => BinaryRecordTable::gf(&records.gf, shape)?,
                Cow::Owned(_) => BinaryRecordTable::carryless(&records.carryless, shape)?,
            })
        })
        .collect()
}

impl TraceCalls {
    fn place_keccak(
        &self,
        shape: &KeccakPortShape,
        layout: &Layout,
    ) -> Result<Vec<KeccakPortRecord>, KeccakPortError> {
        let capacity =
            usize::try_from(shape.capacity()).map_err(|_| KeccakPortError::RecordAllocation {
                records: shape.record_bits(),
            })?;
        let matched: Vec<_> = self
            .records
            .keccak
            .iter()
            .filter(|record| record.flavour().map(KeccakPartition::of) == Some(shape.partition()))
            .collect();
        if matched.len() > capacity {
            return Err(KeccakPortError::Excess {
                calls: matched.len(),
                records: capacity,
            });
        }
        shape.check_layout(layout)?;
        let mut placed = shape.allocate_records()?;
        if matched.len() < 1024 {
            for record in matched {
                placed.push(KeccakPortRecord::place(record, shape, layout)?);
            }
            placed.resize(capacity, shape.dead().clone());
        } else {
            let dead = shape.dead();
            let first_error: Mutex<Option<(usize, KeccakPortError)>> = Mutex::new(None);
            placed.par_extend((0..capacity).into_par_iter().map(|index| {
                let Some(&record) = matched.get(index) else {
                    return dead.clone();
                };
                KeccakPortRecord::place(record, shape, layout).unwrap_or_else(|error| {
                    let mut slot = first_error.lock().unwrap_or_else(PoisonError::into_inner);
                    if slot.as_ref().is_none_or(|(prev, _)| index < *prev) {
                        *slot = Some((index, error));
                    }
                    dead.clone()
                })
            }));
            if let Some((_, error)) = first_error
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner)
            {
                return Err(error);
            }
        }
        Ok(placed)
    }
}
