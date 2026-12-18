use crate::stages::router::cycles::ports::{IncOwner, PortLinkValues, PortLinks};
use crate::{error::ProofDecodeError, proof::router_cycle::LinkPresence};
impl PortLinks {
    pub(in crate::proof) fn wire_elements(
        &self,
        native: LinkPresence,
    ) -> Result<usize, ProofDecodeError> {
        let owner = self.inc_owner(native);
        let inc = usize::from(matches!(owner, Some(IncOwner::Flag | IncOwner::Class)));
        let flags = self.flags.iter().try_fold(inc, |count, link| {
            count.checked_add(2)?.checked_add(link.flavours.len())
        });
        self.classes
            .len()
            .checked_mul(2)
            .and_then(|classes| flags?.checked_add(classes))
            .ok_or(ProofDecodeError::Length)
    }
}

impl PortLinkValues {
    /// Whether these values have `links`' shape and carry `inc_link` exactly
    /// when `owner` is a port member.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn matches(&self, links: &PortLinks, owner: Option<IncOwner>) -> bool {
        let port_owner = matches!(owner, Some(IncOwner::Flag | IncOwner::Class));
        self.flags.len() == links.flags.len()
            && self
                .flags
                .iter()
                .zip(&links.flags)
                .all(|(values, link)| values.weights.len() == link.flavours.len())
            && self.classes.len() == links.classes.len()
            && self.inc_link.is_some() == port_owner
    }
}

#[cfg(test)]
mod tests;
