//! Descriptor observations for existing end-to-end proof fixtures.

use super::HostedDeviceSpec;
use crate::stages::hosted::HostedProver;
use std::cell::RefCell;
use std::collections::BTreeSet;

#[derive(Default, Debug)]
pub struct HostedObservations {
    pub specs: BTreeSet<&'static str>,
    pub missing: usize,
    /// CPU participation and whether each member also supplied a device descriptor.
    pub cpu: Vec<(&'static str, bool)>,
}

thread_local! {
    static OBSERVATIONS: RefCell<Option<HostedObservations>> = const { RefCell::new(None) };
}

struct Restore(Option<HostedObservations>);

impl Drop for Restore {
    fn drop(&mut self) {
        OBSERVATIONS.set(self.0.take());
    }
}

/// Collects hosted device specs on the CPU fixture's proving thread.
/// `CpuOuter` marks a nonempty `spartan.outer` batch regardless of its members' specs.
pub fn inspect_hosted_specs<R>(prove: impl FnOnce() -> R) -> (R, BTreeSet<&'static str>) {
    let (result, observed) = inspect_hosted_members(prove);
    (result, observed.specs)
}

pub fn inspect_hosted_members<R>(prove: impl FnOnce() -> R) -> (R, HostedObservations) {
    let restore = Restore(OBSERVATIONS.replace(Some(HostedObservations::default())));
    let result = prove();
    let observed = OBSERVATIONS.take().unwrap_or_default();
    drop(restore);
    (result, observed)
}

pub(crate) fn observe<'a>(outer: bool, members: impl IntoIterator<Item = &'a dyn HostedProver>) {
    OBSERVATIONS.with_borrow_mut(|active| {
        if let Some(active) = active {
            for member in members {
                if outer {
                    let _ = active.specs.insert("CpuOuter");
                }
                let spec = member.device_spec();
                if let Some(kind) = member.cpu_kind() {
                    active.cpu.push((kind, spec.is_some()));
                }
                let label = match spec {
                    Some(HostedDeviceSpec::Sparse(_)) => "Sparse",
                    Some(HostedDeviceSpec::ResidentAuxiliary) => "ResidentAuxiliary",
                    Some(HostedDeviceSpec::BridgeGather(_)) => "BridgeGather",
                    Some(
                        HostedDeviceSpec::BridgeCertificate(_) | HostedDeviceSpec::RecordCheck(_),
                    ) => "BridgeCertificate",
                    Some(HostedDeviceSpec::KeccakLink(_)) => "KeccakLink",
                    Some(HostedDeviceSpec::BigintRecord(_)) => "BigintRecord",
                    Some(HostedDeviceSpec::BinaryRecord(_)) => "BinaryRecord",
                    Some(HostedDeviceSpec::Port(_)) => "Port",
                    Some(HostedDeviceSpec::PortCarrier(_)) => "PortCarrier",
                    Some(HostedDeviceSpec::FamilyReduction(_)) => "FamilyReduction",
                    Some(HostedDeviceSpec::AttachedLink(_)) => "AttachedLink",
                    Some(HostedDeviceSpec::NativeCycles(_)) => "NativeCycles",
                    Some(HostedDeviceSpec::PortLink(_)) => "PortLink",
                    Some(HostedDeviceSpec::ResidentBigintPrefix(_)) => "ResidentBigintPrefix",
                    Some(HostedDeviceSpec::ResidentBigintCycle(_)) => "ResidentBigintCycle",
                    Some(HostedDeviceSpec::JoinedResidentBigintCycle(..)) => {
                        "JoinedResidentBigintCycle"
                    }
                    Some(HostedDeviceSpec::ResidentBigintRecord(_)) => "ResidentBigintRecord",
                    Some(HostedDeviceSpec::ResidentPortLink(_)) => "ResidentPortLink",
                    None if outer => continue,
                    None => {
                        active.missing += 1;
                        "missing"
                    }
                };
                let _ = active.specs.insert(label);
            }
        }
    });
}
