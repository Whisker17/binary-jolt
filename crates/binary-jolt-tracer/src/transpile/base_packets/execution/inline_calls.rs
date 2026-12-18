use std::{ffi::c_void, mem::size_of, ptr};

use binary_jolt_isa::PortCycle;

use super::{NativeBaseLog, NativeBaseProgram, TranspileError};
use crate::transpile::Context;

pub(super) struct InlineCalls<'a, 'p, 'b> {
    pub(super) producer: &'a NativeBaseProgram<'p>,
    pub(super) port_calls: &'b mut Vec<PortCycle>,
}

#[repr(C)]
pub(super) struct Delegate<'a, 'b, 'p, 's> {
    call: unsafe extern "C" fn(
        *mut c_void,
        &mut Delegate<'_, '_, '_, '_>,
        &mut NativeBaseLog,
        &mut CallSite,
    ) -> i32,
    state: &'a mut InlineCalls<'b, 'p, 's>,
}

const _: () = assert!(size_of::<Delegate<'_, '_, '_, '_>>() == 16);

#[repr(C)]
struct CallSite {
    pc: u64,
    source_row: usize,
    ports: [u64; 3],
    indices: *mut u32,
}

const _: () = assert!(size_of::<CallSite>() == 48);

impl<'b, 'p, 's> InlineCalls<'b, 'p, 's> {
    pub(super) fn bind(&mut self) -> Delegate<'_, 'b, 'p, 's> {
        Delegate { call, state: self }
    }
}

unsafe extern "C" fn call(
    context: *mut c_void,
    delegate: &mut Delegate<'_, '_, '_, '_>,
    log: &mut NativeBaseLog,
    site: &mut CallSite,
) -> i32 {
    // SAFETY: the generated entry calls synchronously with the active Context.
    let context = unsafe { &mut *context.cast::<Context<'_>>() };
    context.callback(|context| delegate.state.capture(context, log, site))
}

impl InlineCalls<'_, '_, '_> {
    fn capture(
        &mut self,
        context: &mut Context<'_>,
        log: &mut NativeBaseLog,
        site: &mut CallSite,
    ) -> Result<(), TranspileError> {
        let invalid = || TranspileError::TraceLog("invalid native fixture call site");
        let lowered = self
            .producer
            .plan
            .index_of_pc(site.pc)
            .and_then(|index| u32::try_from(index).ok())
            .ok_or_else(invalid)?;
        let (facts, _) = context.run_fixture_call(site.pc, site.source_row, site.ports, None)?;
        self.port_calls.extend(facts);
        // SAFETY: C reserves one index for the complete fixture call.
        unsafe {
            ptr::write(site.indices, lowered);
            site.indices = site.indices.add(1);
        }
        log.common.loan_ram(context.cpu);
        Ok(())
    }
}
