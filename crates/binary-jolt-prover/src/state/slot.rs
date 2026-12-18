#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::backend::Backend;
use jolt_field::F128;
use jolt_kernels::{KernelError, LifecycleViolation};

/// A batch output held at the point where it was computed.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct Slot<H> {
    resource: &'static str,
    state: SlotState<H>,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
enum SlotState<H> {
    Unwritten,
    Held { point: Vec<F128>, handle: H },
    Taken,
}

impl<H> Slot<H> {
    fn new(resource: &'static str) -> Self {
        Self {
            resource,
            state: SlotState::Unwritten,
        }
    }

    /// The first publication wins. A take also closes the slot to publication.
    pub fn publish(&mut self, point: Vec<F128>, handle: H) {
        if self.is_unwritten() {
            self.state = SlotState::Held { point, handle };
        }
    }

    /// Checks the point of a held output. An empty slot has no point to check.
    pub fn check(&self, point: &[F128]) -> Result<(), KernelError<F128>> {
        match &self.state {
            SlotState::Held { point: held, .. } if held != point => {
                Err(self.error(LifecycleViolation::PointMismatch))
            }
            _ => Ok(()),
        }
    }

    pub fn share(&self, point: &[F128]) -> Result<H, KernelError<F128>>
    where
        H: Clone,
    {
        self.check(point)?;
        match &self.state {
            SlotState::Held { handle, .. } => Ok(handle.clone()),
            SlotState::Unwritten => Err(self.error(LifecycleViolation::Unwritten)),
            SlotState::Taken => Err(self.error(LifecycleViolation::AlreadyTaken)),
        }
    }

    /// A point mismatch leaves the slot held. Taking an unwritten slot closes it.
    pub fn take(&mut self, point: &[F128]) -> Result<H, KernelError<F128>> {
        self.check(point)?;
        match std::mem::replace(&mut self.state, SlotState::Taken) {
            SlotState::Held { handle, .. } => Ok(handle),
            SlotState::Unwritten => Err(self.error(LifecycleViolation::Unwritten)),
            SlotState::Taken => Err(self.error(LifecycleViolation::AlreadyTaken)),
        }
    }

    pub fn is_unwritten(&self) -> bool {
        matches!(self.state, SlotState::Unwritten)
    }

    pub(super) fn error(&self, violation: LifecycleViolation) -> KernelError<F128> {
        KernelError::Lifecycle {
            resource: self.resource,
            violation,
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl<H> Slot<H> {
    pub fn held(&self) -> Option<(&[F128], &H)> {
        match &self.state {
            SlotState::Held { point, handle } => Some((point, handle)),
            SlotState::Unwritten | SlotState::Taken => None,
        }
    }

    pub fn is_taken(&self) -> bool {
        matches!(self.state, SlotState::Taken)
    }
}

#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "B: Backend<Table<F128>: Allocative>")
)]
pub struct CrossBatch<B: Backend> {
    pub inc: Slot<B::Table<F128>>,
    pub router_weights: Slot<B::Table<F128>>,
    pub read_weights: Slot<B::Table<F128>>,
}

impl<B: Backend> Default for CrossBatch<B> {
    fn default() -> Self {
        Self {
            inc: Slot::new("Inc lift"),
            router_weights: Slot::new("router row weights"),
            read_weights: Slot::new("read row weights"),
        }
    }
}
