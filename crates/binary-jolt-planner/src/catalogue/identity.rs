//! The canonical bytes from every supported descriptor constructor.
//! Runtime admission receives a descriptor from the verifier's resolver.

use std::collections::btree_map::Entry as Slot;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use binary_jolt_verifier::admission::descriptor::{
    rows, ContinuationScope, DomainError, RegistrationDescriptor,
};
use binary_jolt_verifier::admission::{Admission, AdmissionError, DescriptorPolicy};

use super::stage::Outcome;
use super::CatalogueError;

pub struct Identity {
    pub row: RegistrationDescriptor,
    pub bytes: Vec<u8>,
    pub cases: Vec<String>,
}

#[derive(Default)]
pub struct Inventory {
    pub cases: usize,
    pub identities: BTreeMap<[u8; 32], Identity>,
    pub rejections: Vec<(String, DomainError)>,
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

pub fn digest_hex(row: &RegistrationDescriptor) -> String {
    hex(&row.digest().0)
}

impl Inventory {
    /// Records one constructor call: its exact rejection, or its row interned by digest.
    pub fn record(
        &mut self,
        case: String,
        outcome: Result<RegistrationDescriptor, DomainError>,
    ) -> Result<(), CatalogueError> {
        self.cases += 1;
        let row = match outcome {
            Ok(row) => row,
            Err(error) => {
                self.rejections.push((case, error));
                return Ok(());
            }
        };
        let bytes = row.encode();
        if RegistrationDescriptor::decode(&bytes).as_ref() != Ok(&row) {
            return Err(CatalogueError::Defect {
                family: "registration identity",
                key: format!("{case}: canonical bytes do not decode to the constructed row"),
            });
        }
        match self.identities.entry(row.digest().0) {
            Slot::Vacant(slot) => {
                let _ = slot.insert(Identity {
                    row,
                    bytes,
                    cases: vec![case],
                });
            }
            Slot::Occupied(mut slot) if slot.get().bytes == bytes => {
                slot.get_mut().cases.push(case);
            }
            Slot::Occupied(slot) => {
                return Err(CatalogueError::Defect {
                    family: "registration identity",
                    key: format!(
                        "{case}: digest {} aliases {} with different bytes",
                        hex(slot.key()),
                        slot.get().cases[0]
                    ),
                })
            }
        }
        Ok(())
    }

    /// The active hash suite, which every inventoried identity must share.
    pub fn hash_suite(&self) -> Result<u16, CatalogueError> {
        let mut suites = self
            .identities
            .values()
            .map(|identity| identity.row.fields().hash_suite);
        let suite = suites.next().ok_or(CatalogueError::Defect {
            family: "registration identity",
            key: "the inventory has no identity".to_owned(),
        })?;
        match suites.find(|other| *other != suite) {
            Some(other) => Err(CatalogueError::Defect {
                family: "registration identity",
                key: format!("hash suites {suite} and {other} are both present"),
            }),
            None => Ok(suite),
        }
    }
}

pub(super) fn mode_name(mode: u8) -> &'static str {
    if mode == 1 {
        "public"
    } else {
        "committed"
    }
}

fn constructor_cases(
) -> Result<impl Iterator<Item = (String, RegistrationDescriptor)>, CatalogueError> {
    let catalogue =
        rows::catalogue().map_err(|error| CatalogueError::Admission(error.to_string()))?;
    Ok(catalogue.into_iter().map(|(name, row)| {
        let configuration = row.fields().configuration;
        let mode = mode_name(row.fields().program_modes);
        (format!("{name}/{configuration}/{mode}"), row)
    }))
}

/// Inventories every canonical fixture, provisional and production row.
pub fn sweep() -> Result<Inventory, CatalogueError> {
    let mut inventory = Inventory::default();
    for (case, row) in constructor_cases()? {
        inventory.record(case, Ok(row))?;
    }
    Ok(inventory)
}

/// Checks admission and digest resolution under the active verifier policy.
pub fn check_admission(row: &RegistrationDescriptor) -> Result<Outcome, CatalogueError> {
    let bytes = row.encode();
    let release = DescriptorPolicy::release();
    if row.fields().configuration.mask() == 0
        && row.fields().continuation_scope == ContinuationScope::SingleAdvised
    {
        if Admission::admit(release, &bytes) != Err(AdmissionError::RouteUndefined) {
            return Err(CatalogueError::Admission(
                "uncovered native advice route admitted".to_owned(),
            ));
        }
        return Ok(Outcome::passed("uncovered native advice route refused"));
    }
    let (admission, reason) = match Admission::admit(release, &bytes) {
        Ok(admission) => (admission, "release resolves the admitted digest"),
        Err(AdmissionError::ContinuationNotCertified) if row.uses_joint_continuation_budget() => {
            let policy =
                DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max);
            let admitted = Admission::admit(policy, &bytes)
                .map_err(|error| CatalogueError::Admission(error.to_string()))?;
            (
                admitted,
                "release refuses the uncertified profile and opt-in resolves the admitted digest",
            )
        }
        Err(error) => return Err(CatalogueError::Admission(error.to_string())),
    };
    if admission.resolve_row(&row.digest()) != Ok(row) {
        return Err(CatalogueError::Admission(
            "admission resolved the digest to the wrong row".to_owned(),
        ));
    }
    Ok(Outcome::passed(reason))
}

/// Every canonical constructor case has a distinct entry. The verifier tests the rejection boundary.
pub fn private_constructors(inventory: &Inventory) -> Result<Outcome, CatalogueError> {
    let covered = inventory
        .identities
        .values()
        .flat_map(|identity| identity.cases.iter())
        .chain(inventory.rejections.iter().map(|(case, _)| case))
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let expected = constructor_cases()?
        .map(|(case, _)| case)
        .collect::<Vec<_>>();
    let expected_cases = expected.iter().map(String::as_str).collect::<BTreeSet<_>>();
    if covered != expected_cases
        || covered.len() != expected.len()
        || covered.len() != inventory.cases
    {
        return Err(CatalogueError::Defect {
            family: "registration identity",
            key: format!(
                "constructor coverage differs: missing {:?}, unexpected {:?}, {} recorded calls, {} declared",
                expected_cases.difference(&covered).collect::<Vec<_>>(),
                covered.difference(&expected_cases).collect::<Vec<_>>(),
                inventory.cases,
                expected.len(),
            ),
        });
    }
    Ok(Outcome::passed(format!(
        "all {} canonical constructor cases are recorded",
        expected.len(),
    )))
}

/// Checks the policies against every inventoried registration.
pub fn scope_outcome(inventory: &Inventory) -> Result<Outcome, CatalogueError> {
    for identity in inventory.identities.values() {
        let _ = check_admission(&identity.row).map_err(|error| {
            CatalogueError::Admission(format!("{}: {error}", identity.cases[0]))
        })?;
    }
    Ok(Outcome::passed(format!(
        "{} inventoried identities pass the admission and digest checks",
        inventory.identities.len()
    )))
}
