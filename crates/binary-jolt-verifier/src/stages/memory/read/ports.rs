//! The RAM port plan and the port terms of batches `memory.read` and
//! `memory.value`.
//!
//! The draws follow the transcript schedule. An empty plan
//! draws, absorbs and opens nothing.

use crate::bitz::bridge::ports::PortProvider;
use crate::points::{self, PointsError};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::word_mask::WordMask;
use jolt_field::{JoltField, F128};
use jolt_verifier::VerifierError;
use std::ops::Range;
use {
    crate::program::PortProgram,
    crate::public::bytecode::BytecodeView,
    crate::stages::reduce::ports::FamilyLowering,
    crate::statement::LOG_T_MAX,
    binary_jolt_arith::{BitsRow, Codec, Configuration, PortBytecode},
    binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall},
    std::collections::BTreeMap,
    std::sync::Arc,
};

/// The occupied RAM port families of a checked key, in key order.
///
/// A key with port calls admits its plan from its configuration
/// ([`Self::of_configuration`]); the port fixture admits its plan from a
/// separate port bytecode ([`Self::of_bytecode`]). Other keys have the empty plan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RamPortPlan {
    families: Vec<RamPortFamily>,
    /// The port bytecode's table, in which its calls are ADVICE rows; shared
    /// so the RAM stages' plan clones do not copy its padded rows.
    bytecode: Option<Arc<PortTable>>,
}

/// The port bytecode's rows as [`PortProgram`] packs them, with the lane codec
/// and address geometry they were packed under.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PortTable {
    rows: Vec<BitsRow>,
    codec: Codec,
    log_K: usize,
    extent: u64,
}

/// One occupied family. An Xbigint class is its own family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamPortFamily {
    /// `256 · kind + class`, the family index its port events carry.
    pub id: usize,
    pub writes: bool,
    /// The lowering of the key's flavours; an admitted family must use it.
    pub lowering: FamilyLowering,
}

impl RamPortPlan {
    /// The family index of a port call: each Keccak partition and Xbigint class has a slot.
    pub fn family(call: PortCall) -> usize {
        match call {
            PortCall::Keccak(flavour) => Self::keccak_family(KeccakPartition::of(flavour)),
            PortCall::Bigint(class) => PortProvider::Bigint(usize::from(class.index())).family(),
        }
    }

    pub fn keccak_family(partition: KeccakPartition) -> usize {
        PortProvider::Keccak(partition).family()
    }

    /// The plan of a key with port calls. Every flavour of each family the
    /// configuration admits is active: the verifier holds no bytecode rows
    /// for a committed program, and coverage binds each live record to an
    /// executed call of its own flavour. `exponents` gives
    /// `e_P` by family index, as for [`Self::of_bytecode`].
    pub(crate) fn of_configuration(
        configuration: Configuration,
        exponents: &[(usize, u8)],
    ) -> Option<Self> {
        let keccak = (configuration.xkeccak())
            .then_some(KeccakCall::ALL)
            .into_iter()
            .flatten()
            .map(PortCall::Keccak);
        let bigint = (configuration.xbigint())
            .then(BigintFlavour::all)
            .into_iter()
            .flatten()
            .map(PortCall::Bigint);
        Some(Self {
            families: Self::occupied(keccak.chain(bigint), exponents)?,
            bytecode: None,
        })
    }

    /// The plan of the port fixture's separate `bytecode`, whose calls are its
    /// ADVICE rows, with that bytecode's table.
    pub(crate) fn of_bytecode(bytecode: &PortBytecode, exponents: &[(usize, u8)]) -> Option<Self> {
        let calls = (bytecode.rows().iter().filter(|row| row.call.is_some()))
            .map(|row| PortCall::from_advice_code(u32::try_from(row.imm).ok()?))
            .collect::<Option<Vec<_>>>()?;
        let families = Self::occupied(calls, exponents)?;
        let mut rows = vec![BitsRow::default(); bytecode.rows().len()];
        PortProgram::new(bytecode, &[])
            .and_then(|program| program.encode_bytecode(&mut rows))
            .ok()?;
        Some(Self {
            families,
            bytecode: Some(Arc::new(PortTable {
                rows,
                codec: bytecode.codec().lanes(),
                log_K: bytecode.log_K(),
                extent: bytecode.extent(),
            })),
        })
    }

    /// Reads each family's writes from the shared port lowering
    /// of its distinct `calls`. `exponents` gives `e_P` by family index; a
    /// family without one, or with `e_P = 0`, is empty and absent. `None` for
    /// an `e_P` above `LOG_T_MAX + 1` or a positive `e_P` without a call.
    fn occupied(
        calls: impl IntoIterator<Item = PortCall>,
        exponents: &[(usize, u8)],
    ) -> Option<Vec<RamPortFamily>> {
        let mut families = BTreeMap::<usize, Vec<PortCall>>::new();
        for &(family, exponent) in exponents {
            if usize::from(exponent) > usize::from(LOG_T_MAX) + 1 {
                return None;
            }
            if exponent != 0 {
                let _ = families.entry(family).or_default();
            }
        }
        for call in calls {
            let Some(flavours) = families.get_mut(&Self::family(call)) else {
                continue;
            };
            if !flavours.contains(&call) {
                flavours.push(call);
            }
        }
        let mut occupied = Vec::with_capacity(families.len());
        for (id, flavours) in &families {
            let lowering = FamilyLowering::new(flavours)?;
            occupied.push(RamPortFamily {
                id: *id,
                writes: lowering.writes(),
                lowering,
            });
        }
        Some(occupied)
    }

    /// The separate table used by the public port fixture.
    pub(crate) fn fixture_bytecode_view(&self) -> Option<BytecodeView<'_>> {
        (self.bytecode.as_ref()).map(|table| {
            BytecodeView::new(Some(&table.rows), table.codec, table.log_K, table.extent)
        })
    }

    /// Appends the occupied straddle families `(family, m_P)` in
    /// [`Family::ALL`] order; `None` for a repeat, another order or `m_P`
    /// above [`LOG_T_MAX`].
    pub(crate) fn with_straddle(mut self, families: &[(Family, usize)]) -> Option<Self> {
        let ordered = families.windows(2).all(|pair| {
            let index = |family| Family::ALL.iter().position(|&other| other == family);
            matches!(pair, [(a, _), (b, _)] if index(*a) < index(*b))
        });
        if !ordered || families.iter().any(|&(_, m)| m > usize::from(LOG_T_MAX)) {
            return None;
        }
        for &(family, _) in families {
            let lowering = FamilyLowering::straddle(family);
            self.families.push(RamPortFamily {
                id: family.ram_port_id(),
                writes: lowering.writes(),
                lowering,
            });
        }
        Some(self)
    }

    pub fn families(&self) -> &[RamPortFamily] {
        &self.families
    }

    pub fn is_empty(&self) -> bool {
        self.families.is_empty()
    }

    /// Families that open `RA_P` for a virtual old-word view, in key order.
    pub fn accessors(&self) -> impl Iterator<Item = &RamPortFamily> {
        self.families.iter().filter(|f| f.reads_virtually())
    }

    /// Families that write, which open `WA_P`.
    pub fn writers(&self) -> impl Iterator<Item = &RamPortFamily> {
        self.families.iter().filter(|f| f.writes)
    }

    /// The port section counts; the read section carries `WA_P` only under
    /// `protected`.
    pub fn fields(&self, protected: bool) -> RamPortFields {
        let writers = self.writers().count();
        RamPortFields {
            virtual_readers: self.accessors().count(),
            read_writers: if protected { writers } else { 0 },
            value_writers: writers,
        }
    }
}

impl RamPortFamily {
    /// Whether some active flavour routes a port's old word through the
    /// bridge's memory part `c_mem`.
    pub fn reads_virtually(&self) -> bool {
        self.lowering
            .active()
            .any(|(_, _, port)| port.old_word().is_some())
    }
}

/// The field counts of the port sections. The cursor, the native scanner, the
/// resource bound, the encoder and typed admission all take them from
/// [`RamPortPlan::fields`]. The zero default describes a key without ports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RamPortFields {
    /// One `RA_P` per family with a virtual view.
    pub virtual_readers: usize,
    /// One `WA_P` per writing family in batch `memory.read`.
    pub read_writers: usize,
    /// One `WA_P` per writing family in batch `memory.value`.
    pub value_writers: usize,
}

impl RamPortFields {
    pub fn read(self) -> usize {
        self.ra() + self.read_writers
    }

    /// The `RA_P` openings, one per [`RamPortPlan::accessors`] family.
    pub fn ra(self) -> usize {
        self.virtual_readers
    }

    pub fn value(self) -> usize {
        self.value_writers
    }
}

/// The drawn port terms of the RAM read relation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RamReadPorts<F> {
    plan: RamPortPlan,
    /// The address separation point, drawn only for a protected writer.
    pub q: Option<Vec<F>>,
    /// The bridge's `c_mem`, present exactly when a family reads virtually.
    pub memory: Option<RamMemoryRead<F>>,
}

/// `c_mem` as one read target with its fold `γ_mem`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RamMemoryRead<F> {
    pub fold: F,
    pub target: F,
    /// The prover's weight `α_src ω_{c,π·n+ℓ}(i, r_bit)` of each virtual
    /// word; the verifier leaves it empty.
    pub words: Vec<RamMemoryWord<F>>,
}

/// A virtual word `(family, record, port, lane)` and its weight.
pub type RamMemoryWord<F> = ((usize, usize, usize, usize), F);

fn port_error(error: PointsError) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "memory.read".to_owned(),
        reason: error.to_string(),
    }
}

impl<F: JoltField> RamReadPorts<F> {
    pub fn new(plan: RamPortPlan) -> Self {
        Self {
            plan,
            q: None,
            memory: None,
        }
    }

    pub fn plan(&self) -> &RamPortPlan {
        &self.plan
    }

    /// The reduction needs the fold and target. Only the RAM kernel reads
    /// the prover's word weights, so they stay in the input relation.
    pub(super) fn output_metadata(&self) -> Self {
        Self {
            plan: self.plan.clone(),
            q: self.q.clone(),
            memory: self.memory.as_ref().map(|memory| RamMemoryRead {
                fold: memory.fold,
                target: memory.target,
                words: Vec::new(),
            }),
        }
    }

    /// The bridge batches the virtual reads in `c_mem` before the RAM fold.
    pub fn targets(&self) -> F {
        self.memory
            .as_ref()
            .map_or(F::zero(), |memory| memory.fold * memory.target)
    }

    /// `γ eq(q, a_ram) C̃(a_ram)` for the protected writes.
    pub fn protect(
        &self,
        (ranges, gamma): (&[Range<u64>], F),
        a_ram: &[F],
    ) -> Result<F, VerifierError> {
        let q = self.q.as_ref().ok_or(PointsError::Dimension {
            expected: a_ram.len(),
            actual: 0,
        });
        let address = points::eq(q.map_err(port_error)?, a_ram).map_err(port_error)?;
        let mut mask = WordMask::new(ranges);
        for &coordinate in a_ram {
            mask.bind_low(coordinate);
        }
        Ok(gamma * address * mask.at_suffix(0))
    }
}

impl RamReadPorts<F128> {
    /// Draws `q`, after the protection tag and before `γ`, only when a writer
    /// is occupied.
    pub(super) fn draw_address<E>(
        &mut self,
        address_bits: usize,
        draw: impl FnOnce(usize) -> Result<Vec<F128>, E>,
    ) -> Result<(), E> {
        if self.plan.writers().next().is_some() {
            self.q = Some(draw(address_bits)?);
        }
        Ok(())
    }

    /// Takes the bridge's sent `c_mem`, which a plan with a virtual reader
    /// requires and any other plan rejects.
    pub fn read_memory(
        &mut self,
        memory: Option<RamMemoryRead<F128>>,
    ) -> Result<(), VerifierError> {
        if memory.is_some()
            != self
                .plan
                .families
                .iter()
                .any(RamPortFamily::reads_virtually)
        {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "memory.read".to_owned(),
                reason: "c_mem is sent exactly when a port family reads virtually".to_owned(),
            });
        }
        self.memory = memory;
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "fixture setup on admitted port geometry"
)]
mod tests {
    use super::*;
    use binary_jolt_arith::MemoryFamily;
    use binary_jolt_arith::{Addon, Configuration, Layout, LoweringInstruction, PortFixture};
    use common::constants::RAM_START_ADDRESS;
    use jolt_field::Zero;

    // keep: (b) protection and output must not copy the two weights per scalar record
    #[test]
    fn straddle_protection_retains_one_word_buffer() {
        use crate::stages::memory::read::RamReadChecking;
        let layout =
            Layout::new_with_configuration(4, 5, RAM_START_ADDRESS, Configuration::RV64I).unwrap();
        let plan = RamPortPlan::default()
            .with_straddle(&Family::ALL.map(|family| (family, 4)))
            .unwrap();
        let mut read = RamReadChecking::new_shared(
            &layout,
            Arc::new(vec![F128::zero(); 6]),
            Arc::new(vec![F128::zero(); 4]),
            plan,
        )
        .unwrap();
        let words = Family::ALL
            .into_iter()
            .flat_map(|family| {
                (0..8).flat_map(move |record| {
                    (0..2).map(move |lane| {
                        ((family.ram_port_id(), record, 0, lane), F128::from_raw(1))
                    })
                })
            })
            .collect::<Vec<_>>();
        let allocation = words.as_ptr();
        read.ports_mut()
            .read_memory(Some(RamMemoryRead {
                fold: F128::from_raw(3),
                target: F128::from_raw(5),
                words,
            }))
            .unwrap();
        read.set_protection(Arc::from([2..4, 6..7]), F128::from_raw(7));
        let output = read.ports().output_metadata();
        assert_eq!(
            read.ports().memory.as_ref().unwrap().words.as_ptr(),
            allocation
        );
        assert_eq!(output.memory.as_ref().unwrap().words.capacity(), 0);
        assert_eq!(output.targets(), read.ports().targets());
        assert_eq!(output.plan(), read.ports().plan());
    }

    // keep: (e) a mixed read has exactly one virtual target, including at record width zero
    #[test]
    fn shared_target_follows_the_occupied_families() {
        let mut native = RamReadPorts::new(RamPortPlan::default());
        let memory = RamMemoryRead {
            fold: F128::from_raw(13),
            target: F128::from_raw(29),
            words: Vec::new(),
        };
        assert!(native.read_memory(Some(memory.clone())).is_err());
        native.read_memory(None).unwrap();
        assert_eq!(native.targets(), F128::zero());

        let configuration = Configuration::RV64I
            .with(Addon::Xbigint)
            .with(Addon::Xkeccak);
        let call = PortCall::Bigint(BigintFlavour::from_slot(0, false).unwrap());
        let ids = [
            RamPortPlan::family(call),
            RamPortPlan::keccak_family(KeccakPartition::Short),
        ];
        let plan = RamPortPlan::of_configuration(configuration, &ids.map(|id| (id, 1)))
            .unwrap()
            .with_straddle(&Family::ALL.map(|family| (family, 0)))
            .unwrap();
        assert_eq!(plan.fields(true).ra(), 4);
        let mut mixed = RamReadPorts::new(plan);
        assert!(mixed.read_memory(None).is_err());
        let expected = memory.fold * memory.target;
        mixed.read_memory(Some(memory)).unwrap();
        assert_eq!(mixed.targets(), expected);
    }

    // keep: (b) cloning the RAM port plan shares its padded port table instead of copying the rows
    #[test]
    fn cloning_the_plan_shares_the_port_table() {
        let configuration = Configuration::RV64I.with(Addon::Xbigint);
        let fixture = PortFixture::new(configuration).unwrap();
        let layout =
            Layout::new_with_configuration(4, 5, RAM_START_ADDRESS, configuration).unwrap();
        let call = LoweringInstruction::Call {
            pc: RAM_START_ADDRESS,
            family: MemoryFamily::Bigint,
            flavour: 0,
        };
        let bytecode = PortBytecode::preprocess_descriptors(&[call], &layout, fixture).unwrap();
        let plan = RamPortPlan::of_bytecode(&bytecode, &[]).unwrap();
        let copy = plan.clone();
        let table = |plan: &RamPortPlan| Arc::clone(plan.bytecode.as_ref().unwrap());
        assert!(Arc::ptr_eq(&table(&plan), &table(&copy)));
    }
}
