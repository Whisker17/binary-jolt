use binary_jolt_verifier::bitz::plan::Layer;

/// Operation discriminants of cuda/bitz/tree/tree.cuh. Retired values stay unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum TreeOperation {
    Subsets = 0,
    Nodes = 3,
    /// The round geometry inside a [`TreeStep`]; never launched alone.
    Round = 5,
    Equality = 8,
    Root = 10,
    RootReduce = 11,
    Stripes = 12,
}

/// Private ABI. Each operation reads disjoint input allocations and writes `out`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct TreeArgs {
    pub p: [u64; 8],
    pub n: [u64; 8],
    pub challenge: [u64; 2],
    pub bit_offset: u64,
    pub rectangles: u64,
    pub compact: u64,
    pub operation: TreeOperation,
    pub arity: u32,
}

const _: () = assert!(size_of::<TreeArgs>() == 176);

impl TreeArgs {
    pub(super) fn new(
        layer: Layer,
        operation: TreeOperation,
        n: [u64; 8],
        challenge: [u64; 2],
    ) -> Self {
        Self {
            p: [0; 8],
            n,
            challenge,
            bit_offset: 0,
            rectangles: 0,
            compact: 0,
            operation,
            arity: layer.arity() as u32,
        }
    }

    pub(super) fn single_lane(mut self) -> Self {
        self.arity = 1;
        self
    }
}
/// How a step binds the previous challenge before its round. Mirrors
/// cuda/bitz/tree/tree.cuh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum StepBind {
    None,
    Dense,
    Pattern,
    Materialize,
}

/// What a step reads back after its bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum StepRound {
    /// The `arity` bound children; the step binds the last coordinate.
    Children,
    Dense,
    Packed,
    Buckets,
}

/// One layer's part of a transcript round. `args` describes the round after
/// the bind: `p[0]` the current table, `p[2]` the equality tables, `p[3]` the
/// bind output, and `n` = pairs, rows, columns, level, bound, bucket tiles,
/// inner and blocks. `challenge[0]` is one when the round's coordinate is zero.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct TreeStep {
    pub args: TreeArgs,
    pub rho: [u64; 2],
    /// The round's first equality field in `p[2]`.
    pub equality: u64,
    /// Fields of `p[3]` the bind writes.
    pub written: u64,
    /// Number of exclusive dense binds since the table was laid out.
    pub dense_shift: u64,
    pub bind: StepBind,
    pub round: StepRound,
    pub first_block: u32,
    /// The step's first reply field.
    pub slot: u32,
    /// Optional device F128 slots. Zero selects the inline rho or round selector.
    pub rho_slot: u64,
    pub coordinate_slot: u64,
}

const _: () = assert!(size_of::<TreeStep>() == 248);

/// Steps of one launch, the most a 4 KiB parameter block holds.
pub(crate) const MAX_STEPS: usize = 16;

/// Every step accumulates into `replies`; block 0 zeroes `cleared`, the next
/// round's replies, both `capacity` fields long. A launch with `binds` set
/// only writes its steps' pattern binds and leaves both reply buffers alone.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct TreeSteps {
    pub replies: u64,
    pub cleared: u64,
    pub capacity: u32,
    pub count: u32,
    pub blocks: u32,
    pub binds: u32,
    pub steps: [TreeStep; MAX_STEPS],
}

const _: () = assert!(size_of::<TreeSteps>() == 32 + MAX_STEPS * 248);
const _: () = assert!(size_of::<TreeSteps>() <= 4096);
impl TreeStep {
    /// A packed round after a pattern bind, the step a binds launch takes.
    pub(crate) fn packed_pattern(&self) -> bool {
        self.bind == StepBind::Pattern && self.round == StepRound::Packed
    }
}
#[cfg_attr(
    not(feature = "cuda"),
    expect(
        dead_code,
        reason = "the folded tree declares tables during host planning"
    )
)]
#[expect(unsafe_code, reason = "CUDA ABI for the checked tree passes")]
unsafe extern "C" {
    pub(crate) fn binary_jolt_launch_bitz_tree(
        stream: *mut std::ffi::c_void,
        args: *const TreeArgs,
    ) -> i32;
    pub(crate) fn binary_jolt_launch_bitz_tree_steps(
        stream: *mut std::ffi::c_void,
        args: *const TreeSteps,
    ) -> i32;
}
