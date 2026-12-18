use crate::optimized::routers::links::LinkCycleTerms;
#[cfg(feature = "allocative")]
use allocative::Allocative;

#[derive(Default)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) struct LinkPreparation {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) attached: Option<LinkCycleTerms>,
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "algebraic checks fail by assertion")]
mod tests;
