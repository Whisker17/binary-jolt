//! Port link wire values, the owner of the one `inc_link` cell and the
//! port-aware `Advice(r_3)` presence. The codec is in `proof::router_cycle::ports`.

use super::PortLinks;
use crate::points::PointsError;
use crate::proof::{LinkPresence, RouterCycleValues};
use crate::stages::router::cycles::RouterCyclesBatchSumchecks;
use crate::statement::FamilyDescriptor;
use binary_jolt_arith::Layout;
use jolt_field::{JoltField, F128};

/// A flag family's sent input and cells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlagLinkValues {
    /// `z_{link,P}`, sent before the batch's rounds.
    pub z_link: F128,
    /// `W_f(r_3)` in flavour order.
    pub weights: Vec<F128>,
    /// `count_P(r_3)`, its term of the advice coverage equation.
    pub count: F128,
}

/// A class's sent input and its one weight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassLinkValues {
    pub z_link: F128,
    pub weight: F128,
}

/// The port links' wire values: flag families in key order, then classes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortLinkValues {
    pub flags: Vec<FlagLinkValues>,
    pub classes: Vec<ClassLinkValues>,
    /// `Inc(r_bit, r_3)`, present exactly when a port member owns the cell.
    pub inc_link: Option<F128>,
}

/// The one link that writes `inc_link`; every other link pulling `Inc` aliases it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IncOwner {
    /// The native Zicclsm RAM router.
    Existing,
    /// The first flag family in key order.
    Flag,
    /// The first class, when the key has no flag family.
    Class,
}

impl PortLinks {
    /// The first present link pulling `Inc`: the existing members in
    /// framework order, then flag families in key order, then classes in
    /// class order. Every port link pulls `Inc`.
    pub fn inc_owner(&self, existing: LinkPresence) -> Option<IncOwner> {
        if existing.zicclsm {
            Some(IncOwner::Existing)
        } else if !self.flags.is_empty() {
            Some(IncOwner::Flag)
        } else if !self.classes.is_empty() {
            Some(IncOwner::Class)
        } else {
            None
        }
    }
}

impl PortLinkValues {
    /// The `inc_link` cell of any key: the existing owner's, else a port
    /// owner's.
    pub fn inc_cell(&self, router: &RouterCycleValues) -> Option<F128> {
        router.inc_link().or(self.inc_link)
    }
}

impl<F: JoltField> RouterCyclesBatchSumchecks<F> {
    /// [`Self::with_families`], sending `Advice(r_3)` also when a port family
    /// of `links` is occupied. Empty links build the same batch.
    pub fn with_port_families(
        layout: &Layout,
        r_1: Vec<F>,
        x: Vec<F>,
        descriptor: &FamilyDescriptor,
        links: &PortLinks,
    ) -> Result<Self, PointsError> {
        let mut batch = Self::with_families(layout, r_1, x, descriptor)?;
        if links.sends_advice() {
            batch.variant.set_advice();
        }
        Ok(batch)
    }
}
