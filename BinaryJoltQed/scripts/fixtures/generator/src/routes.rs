//! Route weights: Rust's `RouterShortLane::route_weight` for each router, and the column weights
//! `LaneWeights::columns`, at one seeded point per layout. The layouts are the nine samples of
//! the Lean tree's `Tests/Protocol/Samples.lean` at lowest address 0 and the two layouts with a
//! RAM chunk of width 2 at `0x55555550`, which the Lean route tests also compare with Rust.

use std::sync::Arc;

use binary_jolt_arith::{Chunk, Configuration, Layout};
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::public::routes::lane::LaneWeights;
use binary_jolt_verifier::public::routes::RouteTensors;
use binary_jolt_verifier::stages::router::slots::RouterShortLane;
use jolt_field::F128;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};

use crate::element;

/// The routers in `Router::index` order.
const ROUTERS: [Router; 5] = [
    Router::Variant,
    Router::Shift,
    Router::Memory,
    Router::Compare,
    Router::Branch,
];

/// A layout by its Lean name, lowest address and chunk widths (least significant first).
struct NamedLayout {
    name: &'static str,
    lowest_address: u64,
    bytecode: &'static [u8],
    ram: &'static [u8],
}

/// The layouts: `layoutN` of `Tests/Protocol/Samples.lean` (`ChunkWidths` is RAM, then
/// bytecode), then `ramPairLayout` and `ramPairFirstLayout` of `Tests/Protocol/Routes.lean`.
const LAYOUTS: [NamedLayout; 11] = [
    NamedLayout {
        name: "layout1",
        lowest_address: 0,
        bytecode: &[4, 3],
        ram: &[4, 3],
    },
    NamedLayout {
        name: "layout2",
        lowest_address: 0,
        bytecode: &[4, 4, 4, 4, 4],
        ram: &[4, 4, 4, 4, 4],
    },
    NamedLayout {
        name: "layout3",
        lowest_address: 0,
        bytecode: &[1],
        ram: &[5],
    },
    NamedLayout {
        name: "layout4",
        lowest_address: 0,
        bytecode: &[3, 3, 3, 3, 3, 3, 3, 3],
        ram: &[4, 4, 4, 4, 4, 3, 3, 3, 3],
    },
    NamedLayout {
        name: "layout5",
        lowest_address: 0,
        bytecode: &[3, 3, 3, 3],
        ram: &[4, 4, 4, 4],
    },
    NamedLayout {
        name: "layout6",
        lowest_address: 0,
        bytecode: &[2, 5, 2],
        ram: &[6, 5],
    },
    NamedLayout {
        name: "layout7",
        lowest_address: 0,
        bytecode: &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ram: &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    },
    NamedLayout {
        name: "layout8",
        lowest_address: 0,
        bytecode: &[4],
        ram: &[5, 5, 4, 4, 4, 4, 4],
    },
    NamedLayout {
        name: "layout9",
        lowest_address: 0,
        bytecode: &[5, 5, 5, 5, 4],
        ram: &[3, 3],
    },
    NamedLayout {
        name: "ramPairLayout",
        lowest_address: 0x5555_5550,
        bytecode: &[3],
        ram: &[4, 2],
    },
    NamedLayout {
        name: "ramPairFirstLayout",
        lowest_address: 0x5555_5550,
        bytecode: &[4],
        ram: &[2, 3],
    },
];

/// The seed of the weight points.
const ROUTE_SEED: u64 = 0x7765_6967_6874;

/// The short point's coordinates and `rho_1`'s.
const SHORT: usize = 17;
const ROWS: usize = 6;

fn widths(chunks: &[Chunk]) -> Vec<u8> {
    chunks.iter().map(|chunk| chunk.bits()).collect()
}

/// One record per layout: its name, lowest address and widths as Rust's layout has them, the
/// point, the five route weights and the column weights.
pub fn body() -> Value {
    let mut rng = StdRng::seed_from_u64(ROUTE_SEED);
    let mut point =
        |len: usize| -> Vec<F128> { (0..len).map(|_| F128::from_raw(rng.gen())).collect() };
    let records: Vec<Value> = LAYOUTS
        .iter()
        .map(|spec| {
            let b = spec.bytecode.iter().map(|&w| usize::from(w)).sum();
            let a = spec.ram.iter().map(|&w| usize::from(w)).sum();
            let layout = Layout::from_admitted_widths(
                b,
                a,
                spec.lowest_address,
                Configuration::RV64I,
                spec.bytecode,
                spec.ram,
            )
            .unwrap_or_else(|e| panic!("{}: Rust rejects the layout: {e:?}", spec.name));
            assert_eq!(widths(layout.bytecode_ra()), spec.bytecode, "{}", spec.name);
            assert_eq!(widths(layout.ram_ra()), spec.ram, "{}", spec.name);
            let x = point(SHORT);
            let rho_1 = point(ROWS);
            let (lane_a, lane_b) = (point(1)[0], point(1)[0]);
            let routes = RouteTensors::lane(&layout, false).expect("lane route tensors");
            let lane = RouterShortLane::new(rho_1.clone(), Vec::new(), Arc::new(routes), &layout)
                .expect("the short lane relation");
            let weights: Vec<String> = ROUTERS
                .iter()
                .map(|&router| {
                    element(
                        lane.route_weight(lane_a, lane_b, router, &x)
                            .expect("a route weight"),
                    )
                })
                .collect();
            let columns: Vec<String> = LaneWeights::new(&rho_1, lane_a, lane_b)
                .and_then(|weights| weights.columns())
                .expect("the column weights")
                .into_iter()
                .map(element)
                .collect();
            json!({
                "name": spec.name,
                "lowest_address": layout.lowest_address(),
                "ram_widths": widths(layout.ram_ra()),
                "bytecode_widths": widths(layout.bytecode_ra()),
                "x": x.into_iter().map(element).collect::<Vec<_>>(),
                "rho_1": rho_1.into_iter().map(element).collect::<Vec<_>>(),
                "lane_a": element(lane_a),
                "lane_b": element(lane_b),
                "weights": weights,
                "columns": columns,
            })
        })
        .collect();
    json!({ "source": SOURCE, "layouts": records })
}

/// The source of the values, for the file's `source` field.
pub const SOURCE: &str = "per layout, Layout::from_admitted_widths(b, a, lowest_address, \
    Configuration::RV64I, bytecode_widths, ram_widths); weights[i] is \
    RouterShortLane::new(rho_1, [], Arc::new(RouteTensors::lane(layout, false)), layout)\
    .route_weight(lane_a, lane_b, router, x) for the routers in Router::index order (Variant, \
    Shift, Memory, Compare, Branch); columns is LaneWeights::new(rho_1, lane_a, lane_b).columns(); \
    the field elements are F128::to_raw in hexadecimal";
