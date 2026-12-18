use std::ffi::c_void;
use std::ptr;

use super::super::{bytes_field, Binding};
use super::{bound, fixture, shared, Fixture, Graph, Phase};

// SAFETY: joint_fixture.cuh uses this C ABI with a repr(C) Binding, opaque
// graph handles and a three-address array copied during capture.
unsafe extern "C" {
    fn bjk_joint_begin(
        stream: u64,
        binding: *const Binding,
        context: u64,
        rounds: u32,
        fault: u32,
        out: *mut *mut c_void,
    ) -> i32;
    fn bjk_joint_boundary(
        stream: u64,
        binding: *const Binding,
        layer: u32,
        part: u32,
        slots: *const u64,
    ) -> i32;
    fn bjk_joint_end(stream: u64, binding: *const Binding, graph: *mut c_void, commit: u32) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Fault {
    None,
    Callback,
    EarlySelector,
    LastWarpCallback,
    MissingCallback,
}

impl Fault {
    fn expected_status(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Callback | Self::LastWarpCallback => Some(0x4b00_0021),
            Self::EarlySelector => Some(0x4b00_0020),
            Self::MissingCallback => Some(6),
        }
    }
}

#[repr(u32)]
enum Part {
    Product,
    Terminal,
    Selector,
}

pub(in crate::keccak_gkr) struct Recording {
    raw: *mut c_void,
    stream: u64,
    binding: Binding,
}

impl Recording {
    /// # Safety
    /// Supply the unique live capture for this stream and binding.
    pub(in crate::keccak_gkr) unsafe fn new(
        raw: *mut c_void,
        stream: u64,
        binding: Binding,
    ) -> Self {
        Self {
            raw,
            stream,
            binding,
        }
    }

    fn boundary(&self, layer: u32, part: Part, slots: [u64; 3]) {
        // SAFETY: the active capture owns the stream and all three slots
        // returned by the cursor until its next phase. Selector uses no slots.
        let code = unsafe {
            bjk_joint_boundary(
                self.stream,
                &raw const self.binding,
                layer,
                part as u32,
                slots.as_ptr(),
            )
        };
        assert_eq!(code, 0);
    }

    pub(in crate::keccak_gkr) fn finish(mut self) -> *mut c_void {
        let raw = self.raw;
        self.raw = ptr::null_mut();
        // SAFETY: this is the unique open capture. End consumes it, destroys
        // the graph on error and transfers its ownership on success.
        let code = unsafe { bjk_joint_end(self.stream, &raw const self.binding, raw, 1) };
        assert_eq!(code, 0);
        raw
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: only an unfinished capture retains a handle here. The
            // fixture is still live and cancellation discards all graph nodes.
            let _ = unsafe { bjk_joint_end(self.stream, &raw const self.binding, self.raw, 0) };
        }
    }
}

fn capture(f: &Fixture, stream: u64, context: u64, peer: u32, fault: Fault) -> Graph {
    let mut cursor = bound(f, false);
    let binding = cursor.binding;
    assert_eq!(binding.diagnostics, 0);
    let mut raw = ptr::null_mut();
    // SAFETY: f owns all binding ranges, a JointDriver slot, the 4 KiB
    // device context and an idle nonblocking stream through completion.
    let code = unsafe {
        bjk_joint_begin(
            stream,
            &raw const binding,
            context,
            peer,
            fault as u32,
            &raw mut raw,
        )
    };
    assert_eq!(code, 0);
    // SAFETY: joint_begin returned a fresh capture on this stream.
    let capture = unsafe { Recording::new(raw, stream, binding) };
    for phase in cursor.phases() {
        assert_eq!(phase, cursor.phase());
        match phase {
            Phase::Rounds(layer) | Phase::Terminals(layer)
                if binding.ticked & (0b1 << layer) != 0 =>
            {
                let (generation, dependency, slots) = cursor.tick_result().unwrap();
                assert_eq!((generation, dependency), (1, stream));
                if phase == Phase::Rounds(layer) {
                    capture.boundary(layer, Part::Product, slots);
                } else {
                    capture.boundary(layer, Part::Terminal, slots);
                    if fault == Fault::EarlySelector {
                        capture.boundary(layer, Part::Selector, [0; 3]);
                    }
                }
            }
            Phase::Beta(layer) => {
                assert!(cursor.tick_result().is_none());
                capture.boundary(layer, Part::Selector, [0; 3]);
            }
            _ => assert!(cursor.tick_result().is_none()),
        }
        // SAFETY: the peer capture and exclusive leases stay live until the
        // last recorded phase executes and its proof receipt has drained.
        unsafe { cursor.record_next(stream, 1) }.unwrap();
    }
    assert_eq!(cursor.phase(), Phase::Finished);
    let graph = capture.finish();
    // SAFETY: finish returned the unique executable from this completed
    // cursor. adopt_graph takes ownership, including on validation failure.
    unsafe { cursor.adopt_graph(graph) }.unwrap()
}

pub(super) fn exercise() {
    for (peer, fault) in [
        (18, Fault::None),
        (32, Fault::None),
        (18, Fault::Callback),
        (32, Fault::EarlySelector),
        (32, Fault::LastWarpCallback),
        (18, Fault::MissingCallback),
    ] {
        let (mut f, stream) = fixture(11, [Some(513), Some(1)], false, 0b11 << 10);
        let context = f.driver.alloc(4096).unwrap();
        let mut graph = capture(&f, stream, context, peer, fault);
        let size = if fault == Fault::None {
            4 + f.plan.proof_bytes()
        } else {
            4
        };
        let mut receipt = vec![0; size];
        // SAFETY: the fixture retains its initialized allocation set and
        // context exclusively through submission and the following drain.
        unsafe { graph.submit(1, &f.plan) }.unwrap();
        let result = graph.drain(1, &mut receipt);
        if let Some(expected) = fault.expected_status() {
            assert!(result.is_err());
            assert_eq!(u32::from_le_bytes(receipt.try_into().unwrap()), expected);
            // SAFETY: all captured regions remain allocated. The poisoned
            // generation must refuse to submit before launching any work.
            let retry = unsafe { graph.submit(1, &f.plan) };
            assert!(retry.is_err());
        } else {
            result.unwrap();
            let ticks = f.binding.ticked.count_ones() as usize;
            let trace = bytes_field(&f.read(context, ticks * 8 * 16));
            shared::compare_shared(
                &mut f,
                &receipt,
                peer as usize,
                Some(trace.as_chunks::<8>().0),
            );
        }
    }
}
