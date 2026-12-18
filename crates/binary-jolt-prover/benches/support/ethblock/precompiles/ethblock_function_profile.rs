use super::{BenchError, Transfer};
use object::{File as ObjectFile, Object, ObjectSection, ObjectSymbol, SectionKind, SymbolKind};
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Default)]
pub(super) struct RowOwner {
    function: Option<NonZeroUsize>,
    at_entry: bool,
}

struct Function {
    name: String,
    start: u64,
    end: u64,
    group: &'static str,
    memcmp: bool,
    exclusive: u64,
    inclusive: u64,
    active_since: u64,
    active_depth: Option<usize>,
}

impl Function {
    fn new(name: String, start: u64, end: u64) -> Self {
        let group = group(&name);
        let memcmp = memory_routine(&name) == Some("memcmp");
        Self {
            name,
            start,
            end,
            group,
            memcmp,
            exclusive: 0,
            inclusive: 0,
            active_since: 0,
            active_depth: None,
        }
    }

    fn report(&self) -> Value {
        json!({"symbol":self.name, "start":self.start, "end":self.end, "group":self.group,
            "exclusive_cycles":self.exclusive, "inclusive_cycles":self.inclusive})
    }
}

struct Call {
    depth: usize,
    function: NonZeroUsize,
    previous_depth: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MemcmpTransfer {
    Linked,
    Tail,
    Unresolved,
}

impl MemcmpTransfer {
    fn label(self) -> &'static str {
        match self {
            Self::Linked => "linked",
            Self::Tail => "tail",
            Self::Unresolved => "unresolved",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MemcmpCaller {
    function: Option<NonZeroUsize>,
    transfer: MemcmpTransfer,
}

#[derive(Default)]
struct MemcmpCount {
    calls: u64,
    cycles: u64,
}

struct MemcmpCall {
    function: NonZeroUsize,
    depth: usize,
    caller: MemcmpCaller,
    count: MemcmpCount,
}

#[derive(Default)]
struct MemcmpProfile {
    active: Vec<MemcmpCall>,
    callers: BTreeMap<MemcmpCaller, MemcmpCount>,
    unresolved_cycles: u64,
}

impl MemcmpProfile {
    fn observe(
        &mut self,
        function: NonZeroUsize,
        depth: usize,
        caller: Option<MemcmpCaller>,
        in_remainder: bool,
    ) {
        if let Some(caller) = caller {
            self.close_from_depth(depth);
            self.active.push(MemcmpCall {
                function,
                depth,
                caller,
                count: MemcmpCount {
                    calls: u64::from(in_remainder),
                    cycles: 0,
                },
            });
        }
        if in_remainder {
            if let Some(call) = self
                .active
                .last_mut()
                .filter(|call| call.depth == depth && call.function == function)
            {
                call.count.cycles += 1;
            } else {
                self.unresolved_cycles += 1;
            }
        }
    }

    fn close_from_depth(&mut self, depth: usize) {
        while let Some(call) = self.active.pop_if(|call| call.depth >= depth) {
            if call.count.calls != 0 || call.count.cycles != 0 {
                let total = self.callers.entry(call.caller).or_default();
                total.calls += call.count.calls;
                total.cycles += call.count.cycles;
            }
        }
    }

    fn finish(&mut self, functions: &[Function]) -> Result<Value, BenchError> {
        self.close_from_depth(0);
        if self.unresolved_cycles != 0 {
            let unresolved = self
                .callers
                .entry(MemcmpCaller {
                    function: None,
                    transfer: MemcmpTransfer::Unresolved,
                })
                .or_default();
            unresolved.cycles += self.unresolved_cycles;
        }
        let exclusive_cycles = functions
            .iter()
            .filter(|function| function.memcmp)
            .map(|function| function.exclusive)
            .sum::<u64>();
        if self.callers.values().map(|count| count.cycles).sum::<u64>() != exclusive_cycles {
            return Err("memcmp caller cycles and exclusive memcmp cycles disagree".into());
        }
        let mut callers: Vec<_> = self.callers.iter().collect();
        callers.sort_unstable_by_key(|&(caller, count)| (Reverse(count.cycles), *caller));
        let callers: Vec<_> = callers
            .into_iter()
            .map(|(caller, count)| {
                let function = caller.function.map(|id| &functions[id.get() - 1]);
                json!({"caller":function.map(|function| &function.name),
                "caller_start":function.map(|function| function.start),
                "transfer":caller.transfer.label(), "calls":count.calls,
                "exclusive_cycles":count.cycles})
            })
            .collect();
        Ok(json!({"exclusive_cycles":exclusive_cycles, "callers":callers}))
    }
}

#[derive(Default)]
pub(super) struct FunctionProfile {
    // A boundary stores the owner from that address to the next boundary.
    boundaries: Vec<(u64, Option<NonZeroUsize>)>,
    functions: Vec<Function>,
    active: Vec<Call>,
    previous_owner: Option<NonZeroUsize>,
    previous_depth: usize,
    remaining_cycles: u64,
    excluded_cycles: u64,
    unassigned_cycles: u64,
    active_signature_spans: usize,
    exclude_signatures: bool,
    memcmp: MemcmpProfile,
}

impl FunctionProfile {
    /// Without `exclude_signatures`, signature entries count as ordinary functions.
    pub(super) fn resolve(elf: &[u8], exclude_signatures: bool) -> Result<Self, BenchError> {
        let object = ObjectFile::parse(elf)?;
        let mut functions = Vec::new();
        for symbol in object.symbols().filter(|symbol| {
            symbol.kind() == SymbolKind::Text && symbol.is_definition() && symbol.size() != 0
        }) {
            let Some(section) = symbol.section_index() else {
                continue;
            };
            if object.section_by_index(section)?.kind() != SectionKind::Text {
                continue;
            }
            let start = symbol.address();
            let end = start
                .checked_add(symbol.size())
                .ok_or("invalid profile symbol range")?;
            let name = symbol.name()?.to_owned();
            functions.push(Function::new(name, start, end));
        }
        Ok(Self {
            exclude_signatures,
            ..Self::from_functions(functions)
        })
    }

    fn from_functions(mut functions: Vec<Function>) -> Self {
        // The innermost range wins. Exact aliases share one owner, preferring
        // named functions over compiler local labels and memcmp over its aliases.
        functions.sort_unstable_by(|left, right| {
            let local = |name: &str| name.starts_with(['.', '$']);
            (local(&left.name), !left.memcmp, &left.name).cmp(&(
                local(&right.name),
                !right.memcmp,
                &right.name,
            ))
        });
        let mut events = Vec::with_capacity(functions.len() * 2);
        for (index, function) in functions.iter().enumerate() {
            if let Some(id) = NonZeroUsize::new(index + 1) {
                events.push((function.start, true, id));
                events.push((function.end, false, id));
            }
        }
        events.sort_unstable();
        let mut ranges = BTreeSet::new();
        let mut boundaries = Vec::with_capacity(events.len());
        for events_at_pc in events.chunk_by(|a, b| a.0 == b.0) {
            for &(_, opening, id) in events_at_pc {
                let function = &functions[id.get() - 1];
                let rank = (function.start, Reverse(function.end), Reverse(id));
                if opening {
                    let _ = ranges.insert(rank);
                } else {
                    let _ = ranges.remove(&rank);
                }
            }
            let owner = ranges.last().map(|&(_, _, Reverse(id))| id);
            boundaries.push((events_at_pc[0].0, owner));
        }
        Self {
            boundaries,
            functions,
            exclude_signatures: true,
            ..Self::default()
        }
    }

    pub(super) fn row_owner(&self, pc: u64) -> RowOwner {
        let index = self.boundaries.partition_point(|&(start, _)| start <= pc);
        let function = index
            .checked_sub(1)
            .and_then(|previous| self.boundaries[previous].1);
        RowOwner {
            function,
            at_entry: function.is_some_and(|id| self.functions[id.get() - 1].start == pc),
        }
    }

    pub(super) fn enter_signature(&mut self) {
        self.active_signature_spans += 1;
    }

    pub(super) fn leave_signature(&mut self) {
        self.active_signature_spans -= 1;
    }

    pub(super) fn observe(
        &mut self,
        owner: RowOwner,
        depth: usize,
        transfer: Transfer,
        jumped: bool,
    ) {
        let same_depth = depth == self.previous_depth;
        let depth_decreased = depth < self.previous_depth;
        self.previous_depth = depth;
        if depth_decreased {
            self.close_from_depth(depth + 1);
            self.memcmp.close_from_depth(depth + 1);
        }
        let linked = matches!(transfer, Transfer::Link(_));
        let in_remainder = !self.exclude_signatures || self.active_signature_spans == 0;
        if let Some(id) = owner.function {
            let tail_entry = jumped
                && !depth_decreased
                && owner.at_entry
                && owner.function != self.previous_owner;
            let tail_transfer = tail_entry && same_depth && matches!(transfer, Transfer::Jump);
            if tail_transfer {
                self.memcmp.close_from_depth(depth);
            }
            let first_row = self.remaining_cycles + self.excluded_cycles == 0;
            let function = &mut self.functions[id.get() - 1];
            if (linked || tail_entry || first_row) && function.active_depth != Some(depth) {
                self.active.push(Call {
                    depth,
                    function: id,
                    previous_depth: function.active_depth,
                });
                if function.active_depth.is_none() {
                    function.active_since = self.remaining_cycles;
                }
                function.active_depth = Some(depth);
            }
            if function.memcmp {
                let entry_transfer = match transfer {
                    Transfer::Link(_) if owner.at_entry => Some(MemcmpTransfer::Linked),
                    Transfer::Jump if tail_transfer => Some(MemcmpTransfer::Tail),
                    _ => None,
                };
                let caller = entry_transfer.map(|transfer| MemcmpCaller {
                    function: self.previous_owner,
                    transfer,
                });
                self.memcmp.observe(id, depth, caller, in_remainder);
            }
            if in_remainder {
                function.exclusive += 1;
                // Some owners are entered without a distinct call or tail transfer.
                if function.active_depth.is_none() {
                    function.inclusive += 1;
                }
            }
        } else if in_remainder {
            self.unassigned_cycles += 1;
        }
        if in_remainder {
            self.remaining_cycles += 1;
        } else {
            self.excluded_cycles += 1;
        }
        self.previous_owner = owner.function;
    }

    fn close_from_depth(&mut self, depth: usize) {
        while let Some(call) = self.active.pop_if(|call| call.depth >= depth) {
            let function = &mut self.functions[call.function.get() - 1];
            function.active_depth = call.previous_depth;
            if function.active_depth.is_none() {
                // Count the union of recursive invocations of this symbol.
                function.inclusive += self.remaining_cycles - function.active_since;
            }
        }
    }

    pub(super) fn finish(mut self, block_cycles: u64) -> Result<Value, BenchError> {
        self.close_from_depth(0);
        let mut groups = BTreeMap::new();
        let _ = groups.insert("unassigned", self.unassigned_cycles);
        for function in &self.functions {
            if function.exclusive > 0 {
                *groups.entry(function.group).or_default() += function.exclusive;
            }
        }
        if groups.values().sum::<u64>() != self.remaining_cycles
            || self.remaining_cycles + self.excluded_cycles != block_cycles
        {
            return Err("profile and census source counts disagree".into());
        }
        let groups: BTreeMap<_, _> = groups
            .into_iter()
            .map(|(group, cycles)| {
                (
                    group,
                    json!({"exclusive_cycles":cycles,
                    "block_share":cycles as f64 / block_cycles as f64}),
                )
            })
            .collect();
        let mut functions: Vec<_> = self.functions.iter().collect();
        functions.sort_unstable_by(|left, right| {
            (Reverse(left.exclusive), left.start, &left.name).cmp(&(
                Reverse(right.exclusive),
                right.start,
                &right.name,
            ))
        });
        let top_exclusive: Vec<_> = functions
            .iter()
            .filter(|f| f.exclusive > 0)
            .take(30)
            .map(|f| f.report())
            .collect();
        functions.sort_unstable_by(|left, right| {
            (Reverse(left.inclusive), left.start, &left.name).cmp(&(
                Reverse(right.inclusive),
                right.start,
                &right.name,
            ))
        });
        let top_inclusive: Vec<_> = functions
            .iter()
            .filter(|f| f.inclusive > 0)
            .take(30)
            .map(|f| f.report())
            .collect();
        let memcmp_callers = self.memcmp.finish(&self.functions)?;
        let mut report = json!({"excluded_signature_cycles":self.excluded_cycles,
            "remaining_cycles":self.remaining_cycles, "unassigned_cycles":self.unassigned_cycles,
            "groups":groups, "top_exclusive":top_exclusive, "top_inclusive":top_inclusive,
            "memcmp_callers":memcmp_callers});
        let additive_kernels: Vec<_> = functions
            .iter()
            .filter(|function| {
                function.exclusive > 0 && function.name.contains("15additive_census")
            })
            .map(|function| function.report())
            .collect();
        if !additive_kernels.is_empty() {
            report["additive_kernels"] = json!(additive_kernels);
        }
        Ok(report)
    }
}

// The first crate path in a Rust v0 name separates, for example, ruint arithmetic
// from collection and interpreter methods instantiated with a Uint type argument.
fn crate_path(name: &str) -> Option<(&str, &str)> {
    let name = name.strip_prefix("_R")?;
    name.match_indices('C').find_map(|(index, _)| {
        let mut path = name.get(index + 1..)?;
        if let Some(disambiguator) = path.strip_prefix('s') {
            let (digits, rest) = disambiguator.split_once('_')?;
            if !digits.bytes().all(|digit| digit.is_ascii_alphanumeric()) {
                return None;
            }
            path = rest;
        }
        let digits = path.bytes().take_while(u8::is_ascii_digit).count();
        let length = path.get(..digits)?.parse().ok()?;
        let rest = path.get(digits..)?;
        let rest = rest.strip_prefix('_').unwrap_or(rest);
        let (krate, tail) = rest.split_at_checked(length)?;
        (!krate.is_empty()
            && krate
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_'))
        .then_some((krate, tail))
    })
}

fn memory_routine(name: &str) -> Option<&'static str> {
    let name = name.split_once('.').map_or(name, |(base, _)| base);
    let routines = [
        "memcmp", "bcmp", "memcpy", "memmove", "bcopy", "memset", "bzero",
    ];
    if let Some((krate, path)) = crate_path(name) {
        if krate == "compiler_builtins" {
            let symbol = path
                .strip_prefix("3mem")?
                .trim_start_matches(char::is_numeric);
            return routines.into_iter().find(|&routine| routine == symbol);
        }
        return None;
    }
    routines.into_iter().find(|&routine| routine == name)
}

fn group(name: &str) -> &'static str {
    match memory_routine(name) {
        Some("memcmp" | "bcmp") => return "memory compare",
        Some("memcpy" | "memmove" | "bcopy") => return "memory copy and move",
        Some("memset" | "bzero") => return "memory set",
        _ => {}
    }
    let (krate, path) = crate_path(name).unwrap_or_default();
    match krate {
        "compiler_builtins" if path.starts_with("3mem") => "memory helpers",
        "dlmalloc" | "linked_list_allocator" | "bumpalo" => "allocator",
        "ethereum_block_guest"
            if [
                "15block_allocator",
                "4bump",
                "14bump_allocator",
                "10segregated",
                "20segregated_allocator",
            ]
            .iter()
            .any(|module| path.starts_with(module)) =>
        {
            "allocator"
        }
        "alloc" if path.starts_with("5alloc") || path.starts_with("7raw_vec") => "allocator",
        "" if name.starts_with("__rust_alloc")
            || name.starts_with("__rust_realloc")
            || name.starts_with("__rust_dealloc") =>
        {
            "allocator"
        }
        "keccak" | "sha3" | "tiny_keccak" => "Keccak glue",
        "" if name == "native_keccak256" => "Keccak glue",
        "jeth_core" if path.starts_with("11keccak_memo") => "Keccak glue",
        "alloy_primitives" if path.starts_with("4hash") && path.contains("keccak") => "Keccak glue",
        "alloy_rlp" => "RLP and trie codecs",
        "zeth_mpt" if path.starts_with("3mpt6decode") || path.starts_with("3mpt3rlp") => {
            "RLP and trie codecs"
        }
        "ruint" if !path.starts_with("7support9alloy_rlp") => "wide integer arithmetic",
        "revm_interpreter" if path.starts_with("12instructions6system9keccak256") => "Keccak glue",
        "revm_interpreter" | "revm_handler" | "revm_inspector" => "interpreter loop",
        "revm_database"
        | "revm_state"
        | "revm_context"
        | "revm_context_interface"
        | "alloy_trie"
        | "zeth_mpt"
        | "reth_trie_common"
        | "nybbles" => "state access",
        "jeth_core"
            if path.starts_with("9zeth_trie")
                || path.starts_with("10validation15WitnessDatabase")
                || path.starts_with("8resolver") =>
        {
            "state access"
        }
        "hashbrown" | "indexmap" | "smallvec" => "collections",
        "alloc" if path.starts_with("11collections") => "collections",
        "revm_precompile" | "ark_ff" | "ark_ec" | "ark_bn254" | "ark_bls12_381" => {
            "other precompiles"
        }
        _ if [
            "9alloy_rlp6decode",
            "9alloy_rlp6encode",
            "9alloy_rlp9Decodable",
        ]
        .iter()
        .any(|pattern| path.contains(pattern)) =>
        {
            "RLP and trie codecs"
        }
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[expect(clippy::expect_used, reason = "the synthetic profile must reconcile")]
    fn function_ranges_tails_and_excluded_recursive_rows() {
        use super::{Function, FunctionProfile, Transfer};

        let mut profile = FunctionProfile::from_functions(vec![
            Function::new("root".into(), 0x100, 0x110),
            Function::new("callee".into(), 0x200, 0x220),
            Function::new(".Lalias".into(), 0x200, 0x220),
            Function::new("tail".into(), 0x210, 0x218),
        ]);
        for (pc, depth, transfer, jumped) in [
            (0x100, 0, Transfer::Other, false),
            (0x200, 1, Transfer::Link(1), true),
            (0x210, 1, Transfer::Jump, true),
        ] {
            profile.observe(profile.row_owner(pc), depth, transfer, jumped);
        }
        profile.enter_signature();
        profile.observe(profile.row_owner(0x210), 2, Transfer::Link(1), true);
        profile.leave_signature();
        profile.observe(profile.row_owner(0x214), 1, Transfer::Return(1), true);
        profile.observe(profile.row_owner(0x104), 0, Transfer::Return(1), true);
        profile.observe(profile.row_owner(0x110), 0, Transfer::Other, false);

        let report = profile.finish(7).expect("reconciled counts");
        assert_eq!(report["remaining_cycles"], 6);
        assert_eq!(report["excluded_signature_cycles"], 1);
        assert_eq!(report["unassigned_cycles"], 1);
        assert_eq!(report["top_inclusive"][0]["symbol"], "root");
        assert_eq!(report["top_inclusive"][0]["inclusive_cycles"], 6);
        assert_eq!(report["top_inclusive"][1]["symbol"], "callee");
        assert_eq!(report["top_inclusive"][1]["inclusive_cycles"], 3);
        assert_eq!(report["top_inclusive"][2]["symbol"], "tail");
        assert_eq!(report["top_inclusive"][2]["inclusive_cycles"], 2);
        assert_eq!(report["top_exclusive"].as_array().map(Vec::len), Some(3));
    }

    #[test]
    #[expect(clippy::expect_used, reason = "the synthetic profile must reconcile")]
    fn profile_without_signature_exclusion_keeps_signature_rows() {
        use super::{Function, FunctionProfile, Transfer};

        let mut profile = FunctionProfile {
            exclude_signatures: false,
            ..FunctionProfile::from_functions(vec![Function::new("root".into(), 0x100, 0x110)])
        };
        profile.observe(profile.row_owner(0x100), 0, Transfer::Other, false);
        profile.enter_signature();
        profile.observe(profile.row_owner(0x104), 0, Transfer::Other, false);
        profile.leave_signature();
        let report = profile.finish(2).expect("reconciled counts");
        assert_eq!(report["excluded_signature_cycles"], 0);
        assert_eq!(report["top_exclusive"][0]["exclusive_cycles"], 2);
    }

    #[test]
    #[expect(clippy::expect_used, reason = "the synthetic profile must reconcile")]
    fn return_from_unassigned_callee_does_not_open_a_tail_span() {
        use super::{Function, FunctionProfile, Transfer};

        let mut profile = FunctionProfile::from_functions(vec![
            Function::new("root".into(), 0x100, 0x110),
            Function::new("return_label".into(), 0x110, 0x114),
        ]);
        for (pc, depth, transfer, jumped) in [
            (0x108, 0, Transfer::Other, false),
            (0x200, 1, Transfer::Link(1), true),
            (0x110, 0, Transfer::Return(1), true),
            (0x114, 0, Transfer::Other, false),
        ] {
            profile.observe(profile.row_owner(pc), depth, transfer, jumped);
        }
        let report = profile.finish(4).expect("reconciled counts");
        assert_eq!(report["top_inclusive"][1]["symbol"], "return_label");
        assert_eq!(report["top_inclusive"][1]["inclusive_cycles"], 1);
    }

    #[test]
    #[expect(clippy::expect_used, reason = "the synthetic profile must reconcile")]
    fn memcmp_exclusive_cycles_resolve_linked_tail_and_unknown_callers() {
        use super::{Function, FunctionProfile, Transfer};
        use serde_json::json;

        let mut profile = FunctionProfile::from_functions(vec![
            Function::new("linked_caller".into(), 0x100, 0x110),
            Function::new("tail_caller".into(), 0x200, 0x210),
            Function::new("memcmp".into(), 0x300, 0x308),
            Function::new("bcmp".into(), 0x300, 0x308),
        ]);
        for (pc, depth, transfer, jumped) in [
            (0x100, 0, Transfer::Other, false),
            (0x300, 1, Transfer::Link(1), true),
            (0x304, 1, Transfer::Other, false),
            (0x104, 0, Transfer::Return(1), true),
            (0x200, 1, Transfer::Link(1), true),
            (0x300, 1, Transfer::Jump, true),
            (0x304, 1, Transfer::Other, false),
            (0x108, 0, Transfer::Return(1), true),
            (0x304, 0, Transfer::Other, true),
        ] {
            profile.observe(profile.row_owner(pc), depth, transfer, jumped);
        }
        let report = profile.finish(9).expect("reconciled counts");
        assert_eq!(report["groups"]["memory compare"]["exclusive_cycles"], 5);
        assert_eq!(
            report["memcmp_callers"],
            json!({"exclusive_cycles": 5, "callers":[
                {"caller":"linked_caller", "caller_start":0x100, "transfer":"linked", "calls":1, "exclusive_cycles":2},
                {"caller":"tail_caller", "caller_start":0x200, "transfer":"tail", "calls":1, "exclusive_cycles":2},
                {"caller":null, "caller_start":null, "transfer":"unresolved", "calls":0, "exclusive_cycles":1}
            ]})
        );
    }

    #[test]
    fn profile_groups_specialized_collections_by_owner() {
        use super::group;

        assert_eq!(
            group("_RINvMs3_NtCs9bQJgibKCJ7_9hashbrown3mapINtB6_7HashMapINtCs6TKKw9DOirp_5ruint4UintKj100_Kj4_EE7get_mutBO_E"),
            "collections"
        );
        assert_eq!(
            group("_RNvNtCs4ZSPqzHYs9r_17compiler_builtins3mem6memcpy"),
            "memory copy and move"
        );
        assert_eq!(group("memset"), "memory set");
        assert_eq!(
            group("_RNvNtCs4ZSPqzHYs9r_20ethereum_block_guest15block_allocator8allocate"),
            "allocator"
        );
        assert_eq!(
            group("_RNvMs_NtNtCslf8SUSR9kMl_8zeth_mpt3mpt3rlpINtNtB6_4node4NodeNtNtB6_7memoize5CacheE12decode_childCs73Wg7wYX1Ft_9jeth_core"),
            "RLP and trie codecs"
        );
    }
}
