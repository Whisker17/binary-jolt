//! Plan the device arena shared by the cuts of one continuation execution.

pub(crate) mod bridge;
mod host_control;
mod release_stream;
pub use crate::backend::advised_whir::AdvisedWhirSession;
pub use host_control::AdvisedWhirPlan;
pub use release_stream::{ReleaseOracles, ReleaseStream, StrictReleaseStreamPlan, WorkingCut};
#[cfg(test)]
mod queries;

use std::error::Error;

#[cfg(test)]
use binary_jolt_arith::Bytecode;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_verifier::{
    admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK,
    bitz::prepared::PreparedInteger,
    commitment::{BitsGeometry, StaticGeometry},
    hash_suite::HashSuite,
    statement::FamilyDescriptor,
    whir::params::{ParameterSet, TraceOpening},
};

use crate::device::ExpandCapacity;
use crate::CapabilityMiss;
#[cfg(test)]
use crate::{
    device::whir, fits, ContinuationCapacity, ContinuationCut, ContinuationPlanError, Shape,
};
#[cfg(test)]
use binary_jolt_verifier::advice::AdviceRegion;

#[cfg(test)]
use self::bridge::IntegerBridgeCapacity;

pub const SNAPSHOT_SLOTS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpansionCounts {
    pub tape_words: usize,
    pub patches: usize,
}

fn native_records(families: &FamilyDescriptor) -> bool {
    families.first_present().is_none() && !families.has_bigint_records()
}

impl ExpansionCounts {
    /// Bounds the input built by `ExpandInput` for canonical source-traced RV64IM rows.
    pub fn native_rv64im_bound(
        families: &FamilyDescriptor,
        admitted_rows: usize,
        terminal: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let configuration = families.layout().configuration();
        let cycles = 1_usize << families.log_T();
        if configuration == RV64IM_ZICCLSM_XKECCAK && !native_records(families) {
            return Err(CapabilityMiss::ZicclsmControl { configuration }.into());
        }
        if !native_records(families)
            || (configuration != Configuration::RV64I.with(Addon::M)
                && configuration != RV64IM_ZICCLSM_XKECCAK)
            || admitted_rows > cycles
        {
            return Err("invalid native RV64IM expansion geometry".into());
        }
        Ok(Self::base_allowance(families, admitted_rows, terminal))
    }

    fn base_allowance(families: &FamilyDescriptor, admitted_rows: usize, terminal: bool) -> Self {
        let (tape_words, patches) =
            ExpandCapacity::canonical_counts(1_usize << families.log_T(), admitted_rows, terminal);
        Self {
            tape_words,
            patches,
        }
    }

    pub fn fits(self, capacity: Self) -> bool {
        self.tape_words <= capacity.tape_words && self.patches <= capacity.patches
    }
}

/// One cut's admitted retained rows and prepared integer geometry.
pub struct AdvisedCut {
    families: FamilyDescriptor,
    integer: Option<PreparedInteger>,
    snapshot: Option<u8>,
}

impl AdvisedCut {
    pub fn new(families: &FamilyDescriptor, snapshot: Option<u8>) -> Result<Self, Box<dyn Error>> {
        let use_integer =
            families.has_integer_records() && !families.layout().configuration().xbigint();
        Ok(Self {
            families: families.clone(),
            integer: use_integer
                .then(|| PreparedInteger::new(families))
                .transpose()?,
            snapshot,
        })
    }

    pub fn log_rows(&self) -> usize {
        self.families.placement().log_rows()
    }

    pub fn record_domain(&self) -> Option<u32> {
        self.families
            .integer_placement()
            .and_then(|placement| placement.log_records())
    }

    pub fn auxiliary_log_rows(&self) -> Option<usize> {
        self.integer
            .as_ref()?
            .auxiliary()
            .map(|source| source.geometry().log_rows)
    }
}

fn trace_commits(
    cuts: &[AdvisedCut],
    statics: StaticGeometry,
    parameters: ParameterSet,
    suite: HashSuite,
) -> Result<Vec<CheckedCommitShape>, Box<dyn Error>> {
    let opening = TraceOpening::Committed { statics };
    cuts.iter()
        .map(|cut| {
            Ok(CheckedCommitShape::trace(
                BitsGeometry {
                    log_rows: cut.log_rows(),
                },
                parameters,
                opening,
            )?
            .with_hash_suite(suite))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()
}

#[cfg(test)]
pub(crate) fn continuation_fixture(
    log_t: u8,
    statics: StaticGeometry,
    suite: HashSuite,
    advice: Option<AdviceRegion>,
    bytecode: &Bytecode,
    cuts: &[AdvisedCut],
    expand: ExpandCapacity,
) -> Result<Shape, Box<dyn Error>> {
    let commits = trace_commits(cuts, statics, ParameterSet::default(), suite)?;
    let bridges = cuts
        .iter()
        .map(
            |cut| match (&cut.integer, cut.families.integer_placement()) {
                (Some(integer), Some(placement)) => IntegerBridgeCapacity::new(placement, integer),
                _ => Ok(IntegerBridgeCapacity::default()),
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    let declarations = cuts
        .iter()
        .zip(&commits)
        .zip(&bridges)
        .map(|((cut, commit), bridge)| ContinuationCut {
            commit,
            families: &cut.families,
            bytecode,
            integer: cut.integer.as_ref(),
            prefix_members: bridge.prefix_members,
            prefix_pairs: bridge.prefix_pairs,
            projection: bridge.projection,
            hosted_cycles: &bridge.hosted_cycles,
            reduce_family: bridge.reduce_family,
        })
        .collect::<Vec<_>>();
    let snapshot_log_words = cuts.iter().filter_map(|cut| cut.snapshot).max();

    let capacity = ContinuationCapacity {
        log_t: u32::from(log_t),
        statics,
        advice,
        snapshot_log_words: snapshot_log_words.unwrap_or_default(),
        snapshot_slots: snapshot_log_words.map_or(0, |_| SNAPSHOT_SLOTS),
        expand,
        outer_patches: 1 << log_t.saturating_sub(12).max(6),
    };
    let shape = Shape::continuation(capacity, &declarations)?;
    let arena = fits(&shape)?;
    assert!(commits.iter().all(|commit| whir::admits(&arena, commit)));
    assert!(
        shape
            .expand_layout()
            .ok_or("missing expansion layout")?
            .upload_bytes()
            <= arena.upload_bytes()
    );
    assert_eq!(
        shape.continuation_snapshot_slots().is_some(),
        snapshot_log_words.is_some()
    );
    for cut in cuts {
        let memory = shape.memory_layouts_for(&cut.families);
        let routers = shape.router_layouts_for(&cut.families);
        assert!(memory.declared_read() && memory.declared_value() && memory.declared_bytecode());
        assert!(routers.slots.is_some() && routers.cycles.is_some());
        assert!(shape.reduce_layouts_for(&cut.families).cycles.is_some());
        assert_eq!(
            shape.bitz_layouts_for(&cut.families).is_some(),
            cut.families.has_integer_records()
        );
    }
    Ok(shape)
}

#[cfg(test)]
mod tests {
    use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, FamilyKind, Layout};
    use binary_jolt_verifier::hash_suite::SUB_PROTOCOL_SUITE;
    use binary_jolt_verifier::key::FamilyEntry;
    use common::jolt_device::{MemoryConfig, MemoryLayout};

    use super::*;

    // keep: (b) occupied Keccak ports must not hide mask 19's unsupported straddle control.
    #[test]
    fn occupied_mask_19_refuses_zicclsm_before_keccak() -> Result<(), Box<dyn Error>> {
        let configuration = Configuration::from_mask(19).ok_or("invalid mask")?;
        let layout = Layout::new_with_configuration(4, 10, 0, configuration)?;
        let entries = FamilyEntry::of(configuration);
        let exponents = FamilyEntry::exponent_slots(&entries)
            .map(|(entry, slot)| {
                if entry.kind == FamilyKind::Keccak.code() && slot == 0 {
                    10
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let families = FamilyDescriptor::new(&layout, 12, &entries, &exponents)?
            .with_integer_counts(&MOpcode::ALL.map(|_| 0))?;
        assert_eq!(families.keccak_ports().len(), 1);
        let refused = ExpansionCounts::native_rv64im_bound(&families, 4000, false)
            .err()
            .ok_or("accepted non-native expansion")?;
        assert_eq!(
            refused.downcast_ref::<CapabilityMiss>(),
            Some(&CapabilityMiss::ZicclsmControl { configuration })
        );
        let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
        let statics = StaticGeometry::configured(configuration, 4, 10)?;
        let opening = TraceOpening::Committed { statics };
        let cut = AdvisedCut::new(&families, Some(10))?;
        let parameters = ParameterSet::default();
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: cut.log_rows(),
            },
            parameters,
            opening,
        )?;
        let expected = CapabilityMiss::ZicclsmControl { configuration };
        let capacity = ContinuationCapacity {
            log_t: 12,
            statics,
            advice: None,
            snapshot_log_words: 10,
            snapshot_slots: SNAPSHOT_SLOTS,
            expand: ExpandCapacity::for_trace(12, true, bytecode.rows().len()),
            outer_patches: 64,
        };
        let declaration = ContinuationCut {
            commit: &commit,
            families: &families,
            bytecode: &bytecode,
            integer: None,
            prefix_members: 0,
            prefix_pairs: 0,
            projection: None,
            hosted_cycles: &[],
            reduce_family: None,
        };
        assert!(matches!(Shape::continuation(capacity, &[declaration]),
            Err(ContinuationPlanError::Capability(miss)) if miss == expected));
        Ok(())
    }

    // keep: (b) advised streams plan native BitZ only for the cuts with records.
    #[test]
    fn advised_continuation_plans_mixed_cuts() -> Result<(), Box<dyn Error>> {
        let memory = MemoryLayout::try_new(&MemoryConfig {
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 256,
            program_size: Some(32),
            ..MemoryConfig::default()
        })?;
        let advice = AdviceRegion::new(&memory, 256)?;
        let configuration = Configuration::RV64I.with(Addon::M);
        let advised = configuration.with(Addon::Zicclsm).with(Addon::Xkeccak);
        assert_eq!(advised.mask(), 19);
        let advised_layout = Layout::new_with_configuration(4, 10, 0, advised)?;
        let entries = FamilyEntry::of(advised);
        let exponents = vec![0; FamilyEntry::exponent_slots(&entries).count()];
        let native = FamilyDescriptor::new(&advised_layout, 12, &entries, &exponents)?
            .with_integer_counts(&MOpcode::ALL.map(|_| 0))?;
        assert_eq!(
            ExpansionCounts::native_rv64im_bound(&native, 4000, false)?,
            ExpansionCounts {
                tape_words: 4001,
                patches: 1
            }
        );
        assert!(ExpansionCounts::native_rv64im_bound(&native, 4097, false).is_err());
        let code = Bytecode::with_rows_for_test(Vec::new(), &advised_layout);
        let refused = continuation_fixture(
            12,
            StaticGeometry::configured(advised, 4, 10)?,
            SUB_PROTOCOL_SUITE,
            None,
            &code,
            &[AdvisedCut::new(&native, None)?],
            ExpandCapacity::for_trace(12, true, code.rows().len()),
        )
        .err()
        .ok_or("accepted advised device stream")?;
        assert!(matches!(refused.downcast_ref::<ContinuationPlanError>(),
            Some(ContinuationPlanError::Capability(CapabilityMiss::ZicclsmControl { configuration })) if *configuration==advised));
        let layout = Layout::new_with_configuration(4, 10, 0, configuration)?;
        let statics = StaticGeometry::configured(configuration, 4, 10)?;
        let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
        let cuts = [32, 0]
            .into_iter()
            .map(|records| {
                let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { records } else { 0 });
                let families =
                    FamilyDescriptor::new(&layout, 12, &[], &[])?.with_integer_counts(&counts)?;
                AdvisedCut::new(&families, (records != 0).then_some(12))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let plan = |cuts| {
            continuation_fixture(
                12,
                statics,
                SUB_PROTOCOL_SUITE,
                Some(advice),
                &bytecode,
                cuts,
                ExpandCapacity::for_continuation_fixture(12, false, bytecode.rows().len()),
            )
        };
        let shape = plan(&cuts)?;
        assert_eq!(cuts[0].snapshot, Some(12));
        assert!(shape.continuation_snapshot_slots().is_some());
        let capacity = shape.expand_layout().ok_or("missing expansion")?.capacity();
        let limits = ExpansionCounts {
            tape_words: capacity.tape,
            patches: capacity.patches,
        };
        assert_eq!(limits.tape_words, 4096);
        let bound = ExpansionCounts::native_rv64im_bound(&cuts[0].families, 4095, false)?;
        assert_eq!(bound.patches, 1);
        assert!(bound.fits(limits));
        assert!(ExpansionCounts::native_rv64im_bound(&cuts[1].families, 511, true)?.fits(limits));
        assert!(!bound.fits(ExpansionCounts {
            tape_words: 4095,
            ..limits
        }));
        assert!(!bound.fits(ExpansionCounts {
            patches: 0,
            ..limits
        }));
        assert!(shape.bitz_layouts_for(&cuts[0].families).is_some());
        assert!(shape.bitz_layouts_for(&cuts[1].families).is_none());
        assert!(plan(&cuts[1..])?.continuation_snapshot_slots().is_none());
        Ok(())
    }
}
