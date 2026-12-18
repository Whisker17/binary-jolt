//! Device cycle-reduction planning for the stage audit.

use binary_jolt_arith::Layout;

use crate::device::schedule::reduce_family::FamilyCapacity;
use crate::device::schedule::ScheduleError;
use crate::device::Shape;

/// The T26 arena reference for the two-source M pointer tail.
pub(super) const REFERENCE_FAMILY_CAPACITY: FamilyCapacity = FamilyCapacity {
    job_fields: 1 << 16,
    const_fields: 196_090,
    work_fields: 101_961_872 + 196_090,
};

/// The source of the cycle-family capacity in an audit plan.
pub(super) enum AuditFamily {
    Reference,
    RealWorkload {
        has_records: bool,
        measured: Option<FamilyCapacity>,
    },
}

/// Declares the audit reducer and returns its reserved family capacity.
pub(super) fn declare_reducer(
    shape: &mut Shape,
    layout: &Layout,
    family: AuditFamily,
) -> Result<Option<FamilyCapacity>, ScheduleError> {
    let capacity = match family {
        AuditFamily::Reference => layout
            .configuration()
            .m()
            .then_some(REFERENCE_FAMILY_CAPACITY),
        AuditFamily::RealWorkload {
            has_records: true,
            measured,
        } => Some(measured.ok_or(ScheduleError::Unsupported {
            op_index: 0,
            op: "missing measured cycle family capacity",
        })?),
        AuditFamily::RealWorkload {
            has_records: false, ..
        } => None,
    };
    shape.reduce_cycles(layout, capacity)?;
    Ok(capacity)
}
