use super::{admit, fits, GpuError, OpError, Shape};
use crate::device::PlanError;
use std::error::Error;

// keep: (a) a session admits only the allocated shape, unchanged
#[test]
fn session_admits_only_the_allocated_plan() -> Result<(), Box<dyn Error>> {
    let declare = || -> Result<Shape, PlanError> {
        let mut shape = Shape::new(10, 1, Vec::new());
        let _ = shape.table::<u64>(64, 0..=2)?;
        Ok(shape)
    };
    let (mut allocated_shape, foreign) = (declare()?, declare()?);
    let allocated = fits(&allocated_shape)?;
    assert_eq!(allocated.bytes(), fits(&foreign)?.bytes());
    assert_eq!(admit(&allocated, &allocated_shape), Ok(()));
    let refused = Err(GpuError::Op(OpError::ForeignPlan));
    assert_eq!(admit(&allocated, &foreign), refused);
    let _ = allocated_shape.table::<u64>(64, 3..=3)?;
    assert_eq!(admit(&allocated, &allocated_shape), refused);
    Ok(())
}

// keep: (a) after refusing a foreign shape the allocated shape opens a usable session
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn allocated_shape_opens_a_usable_session() -> Result<(), Box<dyn Error>> {
    use crate::{CudaBackend, DeviceTable};
    let mut shape = Shape::new(10, 1, Vec::new());
    let id = shape.table::<u64>(4, 0..=2)?;
    let mut foreign = Shape::new(10, 1, Vec::new());
    let _ = foreign.table::<u64>(4, 0..=2)?;
    let backend = CudaBackend::new(0, &shape)?;
    let refused = Some(GpuError::Op(OpError::ForeignPlan));
    assert_eq!(backend.session(&foreign).err(), refused);
    let session = backend.session(&shape)?;
    let table = DeviceTable::from_host(session.context(), id, &[1, 2, 3, 4])?;
    assert_eq!(table.to_host()?, [1, 2, 3, 4]);
    Ok(())
}

// keep: (e) a shape from a previous request is still rejected as foreign after intervening plan allocations
#[test]
fn previous_request_plan_remains_foreign_in_next_request() -> Result<(), Box<dyn Error>> {
    let declare = || -> Result<Shape, PlanError> {
        let mut shape = Shape::new(10, 1, Vec::new());
        let _ = shape.table::<u64>(64, 0..=2)?;
        Ok(shape)
    };
    let request_0_shape = declare()?;
    let request_0_plan = fits(&request_0_shape)?;
    assert_eq!(admit(&request_0_plan, &request_0_shape), Ok(()));

    for _ in 0..8 {
        let _ = fits(&declare()?)?;
    }

    let request_1_shape = declare()?;
    let request_1_plan = fits(&request_1_shape)?;
    assert_ne!(request_0_plan.id, request_1_plan.id);
    assert_eq!(request_0_plan.bytes(), request_1_plan.bytes());
    let foreign = Err(GpuError::Op(OpError::ForeignPlan));
    assert_eq!(admit(&request_1_plan, &request_0_shape), foreign);
    assert_eq!(admit(&request_0_plan, &request_1_shape), foreign);
    assert_eq!(admit(&request_1_plan, &request_1_shape), Ok(()));
    Ok(())
}
