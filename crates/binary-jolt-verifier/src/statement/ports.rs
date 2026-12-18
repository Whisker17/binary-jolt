//! Port admission of a key with port calls: the RAM port plan its
//! configuration and statement fix, and the geometry of every occupied family.

use super::bigint::class_exponents;
use super::*;
use crate::bitz::{bigint::BigintHeader, piop::BigintCounts};
#[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
use crate::node_row_profile::{RowPhase, Span};
use crate::stages::link::keccak_port::KeccakPortError;
use crate::stages::reduce::ports::{FamilyLowering, PortPlanCache};
use binary_jolt_arith::straddle::Family;

impl KeccakPortFamily {
    /// The admitted port geometry of the placed table over the RAM `layout`,
    /// under the plan family's `lowering`. Its link geometry is
    /// [`KeccakPortShape::link_geometry`] of the result.
    ///
    /// [`KeccakPortShape::link_geometry`]: crate::stages::link::keccak_port::KeccakPortShape::link_geometry
    pub fn port_geometry(
        &self,
        lowering: FamilyLowering,
        layout: &Layout,
    ) -> Result<PortGeometry, KeccakPortError> {
        let family = self.shape.port_family(lowering, layout.clone())?;
        self.shape.port_geometry(family, &self.rects)
    }
}

fn port_records(
    plan: &RamPortPlan,
    exponents: &[(usize, u8)],
) -> Result<Vec<usize>, ProofDecodeError> {
    plan.families()
        .iter()
        .map(|family| {
            let (_, e) = exponents.iter().find(|(id, _)| *id == family.id)?;
            usize::from(*e).checked_sub(1)
        })
        .collect::<Option<_>>()
        .ok_or(ProofDecodeError::ProofShape)
}

impl FamilyDescriptor {
    /// A class with reserved capacity participates even when its live prefix is empty.
    pub(crate) fn occupied_bigint(&self) -> Option<&BigintPlacement> {
        self.bigint_placement()
            .filter(|placement| !placement.classes().is_empty())
    }

    pub(crate) fn key_port_plan(
        &self,
        bigint_counts: Option<&BigintCounts>,
    ) -> Result<(RamPortPlan, Vec<usize>, PortLinks), BinaryJoltVerifierError> {
        let mut exponents = Vec::with_capacity(self.keccak_ports().len());
        for keccak in self.keccak_ports() {
            let exponent = u8::try_from(keccak.shape.record_bits() + 1)
                .map_err(|_| ProofDecodeError::ProofShape)?;
            exponents.push((
                RamPortPlan::keccak_family(keccak.shape.partition()),
                exponent,
            ));
        }
        if let Some(counts) = bigint_counts {
            for exponent in class_exponents(counts) {
                exponents.push(exponent?);
            }
        }
        let plan = RamPortPlan::of_configuration(self.layout().configuration(), &exponents)
            .ok_or(ProofDecodeError::ProofShape)?;
        let mut records = port_records(&plan, &exponents)?;
        let links = PortLinks::new(&plan, &exponents).ok_or(ProofDecodeError::ProofShape)?;
        let straddles: Vec<_> = Family::ALL
            .into_iter()
            .zip(self.straddle_records())
            .filter_map(|(family, records)| Some((family, records?)))
            .collect();
        let plan = plan
            .with_straddle(&straddles)
            .ok_or(ProofDecodeError::ProofShape)?;
        records.extend(straddles.into_iter().map(|(_, records)| records));
        Ok((plan, records, links))
    }

    fn keccak_port_geometry(
        &self,
        plan: &RamPortPlan,
    ) -> Result<Vec<PortGeometry>, BinaryJoltVerifierError> {
        self.keccak_ports()
            .iter()
            .map(|placed| {
                let id = RamPortPlan::keccak_family(placed.shape.partition());
                let planned = plan
                    .families()
                    .iter()
                    .find(|family| family.id == id)
                    .ok_or(ProofDecodeError::ProofShape)?;
                placed
                    .port_geometry(planned.lowering.clone(), self.layout())
                    .map_err(|_| ProofDecodeError::ProofShape.into())
            })
            .collect()
    }

    pub(super) fn port_geometries(
        &self,
        plan: &RamPortPlan,
    ) -> Result<Vec<PortGeometry>, BinaryJoltVerifierError> {
        let mut geometries = self.keccak_port_geometry(plan)?;
        geometries.extend(self.straddle_geometries(self.layout())?);
        Ok(geometries)
    }

    fn staged_port_families(
        &self,
        plan: &RamPortPlan,
        records: &[usize],
        links: &PortLinks,
        cache: Option<&PortPlanCache>,
    ) -> Result<PortFamilies, BinaryJoltVerifierError> {
        let protected = plan.fields(true).read_writers != 0;
        let geometries = if self.occupied_bigint().is_some() {
            self.xbigint_port_geometries(plan, records)?
        } else {
            self.port_geometries(plan)?
        };
        Ok(PortFamilies::with_links_cached(
            geometries,
            (plan, records),
            protected,
            (self.log_T(), self.layout().log_K_ram()),
            links,
            cache,
        )?)
    }

    pub fn staged_ports(
        &self,
    ) -> Result<(RamPortPlan, PortLinks, PortFamilies), BinaryJoltVerifierError> {
        let capacities = self
            .bigint_placement()
            .map(|_| self.bigint_capacities())
            .transpose()?;
        let (plan, records, links) =
            self.key_port_plan(capacities.as_ref().map(|header| &header.counts))?;
        let families = self.staged_port_families(&plan, &records, &links, None)?;
        Ok((plan, links, families))
    }
}

impl<S: BitsCommitmentScheme> CheckedInputs<'_, S> {
    pub(super) fn refresh_straddle_tiles(&mut self) -> Result<(), BinaryJoltVerifierError> {
        if let Some(records) = self.families.declarations.as_deref() {
            if self.port_families.bind_straddle_tiles(records)? {
                return Ok(());
            }
        }
        self.port_families = self.families.staged_port_families(
            &self.ports,
            &self.port_records,
            &self.port_links,
            Some(self.preprocessing.shape_plans.port_plans()),
        )?;
        Ok(())
    }

    /// Replaces the port plan with `plan` and `m_P = e_P − 1` of each of its
    /// families from `exponents`, and clears the admitted family geometry.
    pub(super) fn set_port_plan(
        &mut self,
        plan: RamPortPlan,
        exponents: &[(usize, u8)],
    ) -> Result<(), BinaryJoltVerifierError> {
        let _ = self.structural_hosting.take();
        self.port_records = Arc::from(port_records(&plan, exponents)?);
        self.ports = Arc::new(plan);
        self.port_families = PortFamilies::default();
        self.port_links = Arc::new(PortLinks::default());
        Ok(())
    }

    /// The plan of a key's occupied Keccak, Xbigint and straddle families.
    pub(super) fn with_key_port_plan(
        mut self,
        bigint: Option<&BigintHeader>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let configuration = self.layout.configuration();
        if configuration.port_calls() || configuration.zicclsm() {
            let _ = self.structural_hosting.take();
            let (ports, records, links) = self
                .families
                .key_port_plan(bigint.map(|header| &header.counts))?;
            self.ports = Arc::new(ports);
            self.port_records = Arc::from(records);
            self.port_links = Arc::new(links);
            self.port_families = PortFamilies::default();
        }
        Ok(self)
    }

    /// Admits the geometry of every occupied family of the key's plan.
    /// Rerun after any placement that reselects the layout.
    pub(super) fn with_key_port_families(mut self) -> Result<Self, BinaryJoltVerifierError> {
        #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
        let _phase = Span::enter(RowPhase::Shape);
        if self.ports.is_empty() {
            return Ok(self);
        }
        let _ = self.structural_hosting.take();
        self.port_families = self.families.staged_port_families(
            &self.ports,
            &self.port_records,
            &self.port_links,
            Some(self.preprocessing.shape_plans.port_plans()),
        )?;
        Ok(self)
    }
}
