use std::ptr;

use jolt_field::F128;

use super::super::abi::{
    DeviceCommand, DeviceCursorCounts, DeviceHeader, DeviceReceipt, TICK_ERR_BOUNDS, TICK_OK,
};

#[expect(
    unsafe_code,
    reason = "host C++17 test shims compiled from cuda/bitz/tree/ticks_host.cpp"
)]
unsafe extern "C" {
    fn binary_jolt_bitz_ticks_host_validate_round(
        cmd: *const DeviceCommand,
        fields_cap: u32,
        nonces_cap: u32,
        challenges_cap: u32,
        status: *mut u32,
    ) -> u32;
    fn binary_jolt_bitz_ticks_host_record_receipt(
        ledger: *mut DeviceReceipt,
        cap: u32,
        generation: u64,
        cmd_index: u32,
        cmd: *const DeviceCommand,
        receipts: *mut u32,
        cmd_cursor: *mut u32,
        status: *mut u32,
    ) -> u32;
    fn binary_jolt_bitz_ticks_host_expected_receipt(
        cmd: *const DeviceCommand,
        layer_out: *mut u32,
        round_out: *mut u32,
    );
    fn binary_jolt_bitz_ticks_host_advance_cursors(
        cmd: *const DeviceCommand,
        header: *const DeviceHeader,
        counts: *mut DeviceCursorCounts,
        status: *mut u32,
    ) -> u32;
    fn binary_jolt_bitz_ticks_host_write_bitz_fields(
        cmd: *const DeviceCommand,
        header: *const DeviceHeader,
        src: *const F128,
        bitz_field_out: *mut F128,
        counts: *mut DeviceCursorCounts,
        status: *mut u32,
    ) -> u32;
    fn binary_jolt_bitz_ticks_host_write_bitz_draw(
        cmd: *const DeviceCommand,
        header: *const DeviceHeader,
        nonce: u64,
        challenges: *const F128,
        bitz_nonce_out: *mut u32,
        challenge_out: *mut F128,
        counts: *mut DeviceCursorCounts,
        status: *mut u32,
    ) -> u32;
    fn binary_jolt_bitz_ticks_host_combine_children(
        children: *const F128,
        selector: *const F128,
        out: *mut F128,
    );
    fn binary_jolt_bitz_ticks_host_eval_eq_factored(
        wire: *const F128,
        claim: *const F128,
        tau: *const F128,
        rho: *const F128,
        out: *mut F128,
    );
}

pub(crate) fn validate_round(
    cmd: &DeviceCommand,
    fields_cap: u32,
    nonces_cap: u32,
    challenges_cap: u32,
    status: &mut u32,
) -> bool {
    // SAFETY: all pointers reference valid aligned stack values for the call duration.
    #[expect(unsafe_code, reason = "checked FFI call into ticks_host.cpp")]
    let ok = unsafe {
        binary_jolt_bitz_ticks_host_validate_round(
            cmd,
            fields_cap,
            nonces_cap,
            challenges_cap,
            status,
        )
    };
    ok != 0
}

pub(crate) fn record_receipt(
    ledger: &mut [DeviceReceipt],
    generation: u64,
    cmd_index: u32,
    cmd: &DeviceCommand,
    receipts: &mut u32,
    cmd_cursor: &mut u32,
    status: &mut u32,
) -> bool {
    let Ok(cap) = u32::try_from(ledger.len()) else {
        if *status == TICK_OK {
            *status = TICK_ERR_BOUNDS;
        }
        return false;
    };
    let ledger_ptr = if ledger.is_empty() {
        ptr::null_mut()
    } else {
        ledger.as_mut_ptr()
    };
    // SAFETY: `ledger_ptr` is null when empty or points to `cap` aligned `DeviceReceipt`s.
    #[expect(unsafe_code, reason = "checked FFI call into ticks_host.cpp")]
    let ok = unsafe {
        binary_jolt_bitz_ticks_host_record_receipt(
            ledger_ptr, cap, generation, cmd_index, cmd, receipts, cmd_cursor, status,
        )
    };
    ok != 0
}

pub(crate) fn expected_receipt(cmd: &DeviceCommand) -> (u32, u32) {
    let mut layer = 0u32;
    let mut round = 0u32;
    // SAFETY: valid aligned pointers for the synchronous FFI call.
    #[expect(unsafe_code, reason = "checked FFI call into ticks_host.cpp")]
    unsafe {
        binary_jolt_bitz_ticks_host_expected_receipt(cmd, &raw mut layer, &raw mut round);
    }
    (layer, round)
}

pub(crate) fn advance_cursors(
    cmd: &DeviceCommand,
    header: &DeviceHeader,
    counts: &mut DeviceCursorCounts,
    status: &mut u32,
) -> bool {
    // SAFETY: all pointers reference valid aligned values for the synchronous FFI call.
    #[expect(unsafe_code, reason = "checked FFI call into ticks_host.cpp")]
    let ok = unsafe { binary_jolt_bitz_ticks_host_advance_cursors(cmd, header, counts, status) };
    ok != 0
}

pub(crate) fn write_bitz_fields(
    cmd: &DeviceCommand,
    header: &DeviceHeader,
    src: &[F128],
    bitz_field_out: &mut [F128],
    counts: &mut DeviceCursorCounts,
    status: &mut u32,
) -> bool {
    let Some(fields_end) = cmd.fields_start.checked_add(cmd.fields_len) else {
        if *status == TICK_OK {
            *status = TICK_ERR_BOUNDS;
        }
        return false;
    };
    if (cmd.fields_len as usize) > src.len()
        || (fields_end as usize) > bitz_field_out.len()
        || (header.expected_bitz_fields as usize) > bitz_field_out.len()
    {
        if *status == TICK_OK {
            *status = TICK_ERR_BOUNDS;
        }
        return false;
    }
    let src_ptr = if src.is_empty() {
        ptr::null()
    } else {
        src.as_ptr()
    };
    let out_ptr = if bitz_field_out.is_empty() {
        ptr::null_mut()
    } else {
        bitz_field_out.as_mut_ptr()
    };
    // SAFETY: `src.len() >= cmd.fields_len` and `bitz_field_out.len()` covers both
    // `header.expected_bitz_fields` and `cmd.fields_start + cmd.fields_len`.
    #[expect(unsafe_code, reason = "checked FFI call into ticks_host.cpp")]
    let ok = unsafe {
        binary_jolt_bitz_ticks_host_write_bitz_fields(cmd, header, src_ptr, out_ptr, counts, status)
    };
    ok != 0
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors C++17 host test shim parameters directly"
)]
pub(crate) fn write_bitz_draw(
    cmd: &DeviceCommand,
    header: &DeviceHeader,
    nonce: u64,
    challenges: &[F128],
    bitz_nonce_out: &mut [u32],
    challenge_out: &mut [F128],
    counts: &mut DeviceCursorCounts,
    status: &mut u32,
) -> bool {
    let (Some(nonces_end), Some(challenges_end)) = (
        cmd.nonces_start.checked_add(cmd.nonces_len),
        cmd.challenges_start.checked_add(cmd.challenges_len),
    ) else {
        if *status == TICK_OK {
            *status = TICK_ERR_BOUNDS;
        }
        return false;
    };
    let nonce_oob = cmd.bits != 0
        && (cmd.nonces_start as usize >= bitz_nonce_out.len()
            || (nonces_end as usize) > bitz_nonce_out.len()
            || (header.expected_bitz_nonces as usize) > bitz_nonce_out.len());
    let challenge_oob = (cmd.challenges_len as usize) > challenges.len()
        || (challenges_end as usize) > challenge_out.len()
        || (header.expected_challenges as usize) > challenge_out.len();
    if nonce_oob || challenge_oob {
        if *status == TICK_OK {
            *status = TICK_ERR_BOUNDS;
        }
        return false;
    }
    let ch_in = if challenges.is_empty() {
        ptr::null()
    } else {
        challenges.as_ptr()
    };
    let nonce_ptr = if bitz_nonce_out.is_empty() {
        ptr::null_mut()
    } else {
        bitz_nonce_out.as_mut_ptr()
    };
    let ch_out = if challenge_out.is_empty() {
        ptr::null_mut()
    } else {
        challenge_out.as_mut_ptr()
    };
    // SAFETY: `challenges.len() >= cmd.challenges_len`, `challenge_out.len()` covers
    // `header.expected_challenges` and `cmd.challenges_start + cmd.challenges_len`, and
    // when `cmd.bits != 0`, `bitz_nonce_out.len()` covers `header.expected_bitz_nonces`
    // and `cmd.nonces_start + cmd.nonces_len`.
    #[expect(unsafe_code, reason = "checked FFI call into ticks_host.cpp")]
    let ok = unsafe {
        binary_jolt_bitz_ticks_host_write_bitz_draw(
            cmd, header, nonce, ch_in, nonce_ptr, ch_out, counts, status,
        )
    };
    ok != 0
}

pub(crate) fn combine_children(children: &[F128; 4], selector: &[F128; 2]) -> F128 {
    let mut out = F128::default();
    // SAFETY: fixed-size arrays match the 4-child and 2-selector ABI.
    #[expect(unsafe_code, reason = "checked FFI call into ticks_host.cpp")]
    unsafe {
        binary_jolt_bitz_ticks_host_combine_children(
            children.as_ptr(),
            selector.as_ptr(),
            &raw mut out,
        );
    }
    out
}

pub(crate) fn eval_eq_factored(wire: &[F128; 4], claim: F128, tau: F128, rho: F128) -> F128 {
    let mut out = F128::default();
    // SAFETY: fixed-size array and stack scalars match the FFI signature.
    #[expect(unsafe_code, reason = "checked FFI call into ticks_host.cpp")]
    unsafe {
        binary_jolt_bitz_ticks_host_eval_eq_factored(
            wire.as_ptr(),
            &raw const claim,
            &raw const tau,
            &raw const rho,
            &raw mut out,
        );
    }
    out
}
