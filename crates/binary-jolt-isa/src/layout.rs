//! Memory layouts with a chosen reserve below `RAM_START_ADDRESS`, and devices
//! built on a given layout (the system page of `docs/book/src/future/isa.md`).
//!
//! `MemoryLayout::try_new` reserves one doubleword past the outputs, so
//! `io_end <= RAM_START_ADDRESS - 8`. The system page needs
//! [`SYSTEM_PAGE_BYTES`] there instead. `common` is the pinned upstream crate,
//! so the two constructors are extension traits: with [`LayoutWithReserve`] and
//! [`DeviceWithLayout`] in scope, `MemoryLayout::try_new_with_reserve` and
//! `JoltDevice::try_with_layout` resolve as the design names them. No
//! production caller uses them yet.

use core::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout, MemoryLayoutError},
};
use sealed::Sealed;

/// Bytes of the system page: the eight doublewords directly below
/// `RAM_START_ADDRESS` that hold the machine CSRs and the `LR` reservation.
pub const SYSTEM_PAGE_BYTES: u64 = 64;

/// The reserve that `MemoryLayout::try_new` keeps past the outputs: the I/O gap
/// doubleword at `io_end`. It is also the smallest reserve a layout admits.
pub const IO_GAP_RESERVE_BYTES: u64 = 8;

/// Why [`LayoutWithReserve::try_new_with_reserve`] rejected a configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutReserveError {
    /// The reserve is not a multiple of eight or is below
    /// [`IO_GAP_RESERVE_BYTES`].
    InvalidReserve { bytes: u64 },
    /// The layout with this reserve is invalid.
    Layout(MemoryLayoutError),
}

impl From<MemoryLayoutError> for LayoutReserveError {
    fn from(error: MemoryLayoutError) -> Self {
        Self::Layout(error)
    }
}

impl Display for LayoutReserveError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::InvalidReserve { bytes } => write!(
                f,
                "layout reserve of {bytes} bytes is not a multiple of eight of at least {IO_GAP_RESERVE_BYTES}"
            ),
            Self::Layout(error) => Display::fmt(error, f),
        }
    }
}

impl Error for LayoutReserveError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidReserve { .. } => None,
            Self::Layout(error) => Some(error),
        }
    }
}

mod sealed {
    use common::jolt_device::{JoltDevice, MemoryLayout};

    pub trait Sealed {}
    impl Sealed for MemoryLayout {}
    impl Sealed for JoltDevice {}
}

/// `MemoryLayout::try_new_with_reserve`.
pub trait LayoutWithReserve: Sealed + Sized {
    /// Builds the layout `MemoryLayout::try_new` builds, except that the padded
    /// I/O region holds `reserve_bytes` past the outputs instead of
    /// [`IO_GAP_RESERVE_BYTES`], so `io_end <= RAM_START_ADDRESS - reserve_bytes`.
    /// The reserve must be a multiple of eight and at least
    /// [`IO_GAP_RESERVE_BYTES`]; with exactly that reserve the result equals
    /// `MemoryLayout::try_new(config)`. The program image, stack and heap do
    /// not move.
    fn try_new_with_reserve(
        config: &MemoryConfig,
        reserve_bytes: u64,
    ) -> Result<Self, LayoutReserveError>;
}

impl LayoutWithReserve for MemoryLayout {
    fn try_new_with_reserve(
        config: &MemoryConfig,
        reserve_bytes: u64,
    ) -> Result<Self, LayoutReserveError> {
        if reserve_bytes < IO_GAP_RESERVE_BYTES || !reserve_bytes.is_multiple_of(8) {
            return Err(LayoutReserveError::InvalidReserve {
                bytes: reserve_bytes,
            });
        }
        // `try_new` stays the one owner of the sizing law. It pads the aligned
        // capacities plus `IO_GAP_RESERVE_BYTES` to a power of two. Growing the
        // output capacity by the extra reserve makes that sum include the full
        // reserve, and since the extra is a multiple of eight, aligning the grown
        // capacity adds exactly the extra to the aligned one. Shrinking the
        // output segment back then returns the extra bytes to the I/O gap.
        let extra = reserve_bytes - IO_GAP_RESERVE_BYTES;
        let grown_output = config
            .max_output_size
            .checked_add(extra)
            .ok_or(MemoryLayoutError::SizeOverflow { region: "I/O" })?;
        let mut layout = MemoryLayout::try_new(&MemoryConfig {
            max_output_size: grown_output,
            ..*config
        })?;
        layout.max_output_size -= extra;
        layout.output_end -= extra;
        layout.io_end = layout.output_end;
        let _ = layout.max_ram_k()?;
        Ok(layout)
    }
}

/// `JoltDevice::try_with_layout`.
pub trait DeviceWithLayout: Sealed + Sized {
    /// Builds a device on `layout` holding a run's inputs and advice, with no
    /// outputs and no panic. It admits the layout with `MemoryLayout::max_ram_k`,
    /// rejects a layout whose lowest address is zero with `IoRegionTooLarge`, as
    /// `MemoryLayout::try_new` does, and checks each length against the layout's
    /// capacity, as `JoltDevice::try_with_io` does. On the layout of `try_new`
    /// the two device constructors agree.
    fn try_with_layout(
        layout: MemoryLayout,
        inputs: &[u8],
        trusted_advice: &[u8],
        untrusted_advice: &[u8],
    ) -> Result<Self, MemoryLayoutError>;
}

impl DeviceWithLayout for JoltDevice {
    fn try_with_layout(
        layout: MemoryLayout,
        inputs: &[u8],
        trusted_advice: &[u8],
        untrusted_advice: &[u8],
    ) -> Result<Self, MemoryLayoutError> {
        let _ = layout.max_ram_k()?;
        // Address zero is the no-access sentinel, which `max_ram_k` does not exclude.
        if layout.get_lowest_address() == 0 {
            return Err(MemoryLayoutError::IoRegionTooLarge {
                padded_bytes: RAM_START_ADDRESS,
            });
        }
        for (region, len, max) in [
            (
                "Trusted advice",
                trusted_advice.len(),
                layout.max_trusted_advice_size,
            ),
            (
                "Untrusted advice",
                untrusted_advice.len(),
                layout.max_untrusted_advice_size,
            ),
            ("Input", inputs.len(), layout.max_input_size),
        ] {
            let len = u64::try_from(len).unwrap_or(u64::MAX);
            if len > max {
                return Err(MemoryLayoutError::IoTooLong { region, len, max });
            }
        }
        Ok(Self {
            inputs: inputs.to_vec(),
            trusted_advice: trusted_advice.to_vec(),
            untrusted_advice: untrusted_advice.to_vec(),
            outputs: Vec::new(),
            panic: false,
            memory_layout: layout,
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap layouts of valid configs")]
mod tests;
