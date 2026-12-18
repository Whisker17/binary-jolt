//! Kernel tests: each kernel against the dense relation that defines it, plus
//! the boundaries, refusals and allocation bounds no oracle covers.

#![expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "fixture construction and contract assertions fail by panicking"
)]

mod support;

mod outer {
    mod lane;
}
mod chunk_product;
mod column_pass;
mod compact_lift;
mod error_chain;
mod fold;
mod geometry;
mod grouped_claims;
mod memory_views;
mod oracle;
mod packed;
mod pair_sum;
mod product_tree;
mod ram;
mod ram_output;
mod reduction;
mod registers;
mod round;
mod routers;
mod sources;
mod tail;
mod val_evaluation;
