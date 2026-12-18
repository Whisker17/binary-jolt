//! Straight-line CUDA lowering of the shared numerical recipes.

use binary_jolt_verifier::bitz::sparse::{
    comparison_factors, comparison_selected, decoder_claim, decoder_source, DecoderSource,
};
use std::cell::RefCell;
use std::error::Error;
use std::fmt::{Error as FmtError, Write};
use std::fs;
use std::path::Path;

use crate::affine_recipe;
use crate::round_recipe::{
    self as recipe, Additive, Arithmetic, BinaryArithmetic, Constants, Endpoint, EqEndpoint,
    QueryIndices,
};
#[path = "../../binary-jolt-prover/src/bitz/bridge/certificate/numerics.rs"]
mod certificate_numerics;
use certificate_numerics::{classify_live, coefficient, LivePair};

#[path = "../../binary-jolt-kernels/src/product_tree/layout.rs"]
mod tree_recipe;

#[path = "../../binary-jolt-verifier/src/bitz/piop/claim_recipe.rs"]
mod claim_recipe;
#[path = "../../binary-jolt-verifier/src/bitz/bridge/weight_recipe.rs"]
mod weight_recipe;

#[derive(Clone, Copy)]
struct Value(usize);

struct Instruction {
    expression: String,
    arguments: Vec<Value>,
}

struct Emitter(RefCell<Vec<Instruction>>);

impl Emitter {
    fn input(&self, expression: &str) -> Value {
        let mut values = self.0.borrow_mut();
        let value = Value(values.len());
        values.push(Instruction {
            expression: expression.to_owned(),
            arguments: Vec::new(),
        });
        value
    }

    fn call(&self, operation: &str, arguments: &[Value]) -> Value {
        let names = arguments
            .iter()
            .map(|value| format!("t{}", value.0))
            .collect::<Vec<_>>()
            .join(", ");
        let mut values = self.0.borrow_mut();
        let value = Value(values.len());
        values.push(Instruction {
            expression: format!("ops.{operation}({names})"),
            arguments: arguments.to_vec(),
        });
        value
    }

    fn function(
        name: &str,
        inputs: &[(&str, usize)],
        expression: impl FnOnce(&Self, &[Vec<Value>]) -> Vec<Value>,
    ) -> Result<String, FmtError> {
        let emitter = Self(RefCell::new(Vec::new()));
        let values = inputs
            .iter()
            .map(|(name, length)| {
                (0..*length)
                    .map(|i| emitter.input(&format!("{name}[{i}]")))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let outputs = expression(&emitter, &values);
        let parameters = inputs
            .iter()
            .map(|(name, _)| format!("const typename Ops::Value* {name}"))
            .collect::<Vec<_>>()
            .join(", ");
        let mut text = format!(
            "template<class Ops> BJC_RECIPE_INLINE void {name}(const Ops& ops, {parameters}, typename Ops::Value* out) {{\n"
        );
        let instructions = emitter.0.borrow();
        let mut used = vec![false; instructions.len()];
        let mut pending = outputs.clone();
        while let Some(value) = pending.pop() {
            if !used[value.0] {
                used[value.0] = true;
                pending.extend_from_slice(&instructions[value.0].arguments);
            }
        }
        for (i, instruction) in instructions.iter().enumerate().filter(|(i, _)| used[*i]) {
            writeln!(text, "  const auto t{i} = {};", instruction.expression)?;
        }
        for (i, value) in outputs.into_iter().enumerate() {
            writeln!(text, "  out[{i}] = t{};", value.0)?;
        }
        text.push_str("}\n");
        Ok(text)
    }
}

impl Additive for Emitter {
    type Value = Value;
    fn add(&self, left: Value, right: Value) -> Value {
        self.call("add", &[left, right])
    }
    fn sub(&self, left: Value, right: Value) -> Value {
        self.call("sub", &[left, right])
    }
}

impl Constants for Emitter {
    fn one(&self) -> Value {
        self.call("one", &[])
    }
}

impl Arithmetic for Emitter {
    fn mul(&self, left: Value, right: Value) -> Value {
        self.call("mul", &[left, right])
    }
}

impl BinaryArithmetic for Emitter {
    fn mul_x(&self, value: Value) -> Value {
        self.call("mul_x", &[value])
    }
}

impl QueryIndices for Emitter {
    fn shr(&self, value: Value, bits: Value) -> Value {
        self.call("shr", &[value, bits])
    }

    fn select_less(&self, left: Value, right: Value, yes: Value, no: Value) -> Value {
        self.call("select_less", &[left, right, yes, no])
    }
}

pub fn header() -> Result<String, Box<dyn Error>> {
    let mut text = String::from(
        "// Generated from the shared integer and kernel recipes by build/round_codegen.rs.\n\
         #pragma once\n\
         #ifdef __CUDACC__\n\
         #define BJC_RECIPE_INLINE __host__ __device__ __forceinline__\n\
         #else\n\
         #define BJC_RECIPE_INLINE inline\n\
         #endif\n\
         namespace bjc_recipe {\n",
    );
    text.push_str(&Emitter::function(
        "parent_child",
        &[("geometry", 4)],
        |ops, v| {
            vec![tree_recipe::parent_child(
                std::array::from_fn(|index| v[0][index]),
                |left, right| ops.add(left, right),
                |left, right| ops.mul(left, right),
                |left, right| ops.call("div", &[left, right]),
                |left, right| ops.call("rem", &[left, right]),
            )]
        },
    )?);
    text.push_str(&Emitter::function(
        "affine",
        &[("low", 1), ("high", 1), ("r", 1)],
        |ops, v| {
            vec![affine_recipe::affine(
                v[0][0],
                v[1][0],
                v[2][0],
                |a, b| ops.add(a, b),
                |a, b| ops.sub(a, b),
                |a, b| ops.mul(a, b),
            )]
        },
    )?);
    use binary_jolt_arith::{MAX_CHUNKS, ROW_WORDS};
    writeln!(
        text,
        "constexpr unsigned certificate_row_words = {ROW_WORDS};"
    )?;
    writeln!(
        text,
        "constexpr unsigned certificate_coefficients = {};",
        MAX_CHUNKS + 3,
    )?;
    writeln!(
        text,
        "constexpr unsigned bigint_max_sumcheck_factors = {};",
        2 * MAX_CHUNKS + 2,
    )?;
    let classes = (0..8)
        .map(|key| {
            let class = classify_live(key & 1 != 0, key & 2 != 0, key & 4 != 0) as u32;
            class << (2 * key)
        })
        .sum::<u32>();
    writeln!(
        text,
        "constexpr unsigned certificate_live_classes = {classes};"
    )?;
    writeln!(
        text,
        "constexpr unsigned certificate_live_inactive = {}, certificate_live_full = {};",
        LivePair::Inactive as u8,
        LivePair::Full as u8,
    )?;
    text.push_str(&Emitter::function(
        "certificate_coefficient",
        &[("coefficients", 2), ("factor", 2)],
        |ops, v| {
            vec![coefficient(
                v[0][1],
                v[0][0],
                [v[1][0], v[1][1]],
                |a, b| ops.add(a, b),
                |a, b| ops.mul(a, b),
            )]
        },
    )?);
    text.push_str(&Emitter::function(
        "quadratic",
        &[("left", 2), ("right", 2)],
        |ops, v| recipe::quadratic(ops, [v[0][0], v[0][1]], [v[1][0], v[1][1]]).to_vec(),
    )?);
    text.push_str(&Emitter::function(
        "quadratic_at_nodes",
        &[("q", 3)],
        |ops, v| recipe::quadratic_at_nodes(ops, [v[0][0], v[0][1], v[0][2]]).to_vec(),
    )?);
    text.push_str(&Emitter::function(
        "linear_at_nodes",
        &[("q", 2)],
        |ops, v| recipe::linear_at_nodes(ops, [v[0][0], v[0][1]]).to_vec(),
    )?);
    for (name, endpoint) in [("zero", Endpoint::Zero), ("one", Endpoint::One)] {
        text.push_str(&Emitter::function(
            &format!("product_pair_{name}"),
            &[("values", 2), ("slopes", 2)],
            |ops, v| {
                recipe::product_pair(ops, [v[0][0], v[0][1]], [v[1][0], v[1][1]], endpoint).to_vec()
            },
        )?);
        text.push_str(&Emitter::function(
            &format!("product_four_{name}"),
            &[("values", 4), ("slopes", 4)],
            |ops, v| {
                recipe::product_four(
                    ops,
                    std::array::from_fn(|k| v[0][k]),
                    std::array::from_fn(|k| v[1][k]),
                    endpoint,
                )
                .to_vec()
            },
        )?);
        text.push_str(&Emitter::function(
            &format!("rank_one_endpoint_{name}"),
            &[("a", 2), ("b", 2), ("c", 2)],
            |ops, v| {
                vec![recipe::rank_one_endpoint(
                    ops,
                    [v[0][0], v[0][1]],
                    [v[1][0], v[1][1]],
                    [v[2][0], v[2][1]],
                    endpoint,
                )]
            },
        )?);
        text.push_str(&Emitter::function(
            &format!("fq_zerocheck_{name}"),
            &[
                ("tau", 1),
                ("claim", 1),
                ("value", 1),
                ("inverse", 1),
                ("leading", 1),
            ],
            |ops, v| {
                let selected = match endpoint {
                    Endpoint::Zero => EqEndpoint::Zero {
                        value: v[2][0],
                        inverse_coordinate: v[3][0],
                    },
                    Endpoint::One => EqEndpoint::One { value: v[2][0] },
                };
                recipe::fq_zerocheck(ops, v[0][0], v[1][0], selected, v[4][0]).to_vec()
            },
        )?);
    }
    text.push_str(&Emitter::function(
        "bit_product",
        &[("weights", 2), ("values", 2)],
        |ops, v| {
            recipe::bit_product(ops, [v[0][0], v[0][1]], [v[1][0], v[1][1]])
                .map(|product| product.evaluate(ops))
                .to_vec()
        },
    )?);
    text.push_str(&Emitter::function(
        "rank_one_leading",
        &[("a", 2), ("b", 2)],
        |ops, v| {
            vec![
                recipe::rank_one_leading(ops, [v[0][0], v[0][1]], [v[1][0], v[1][1]]).evaluate(ops),
            ]
        },
    )?);
    text.push_str(&Emitter::function(
        "fq_query",
        &[("claim", 1), ("sums", 2)],
        |ops, v| recipe::fq_query(ops, v[0][0], [v[1][0], v[1][1]]).to_vec(),
    )?);
    text.push_str(&Emitter::function(
        "binary_attachment",
        &[("claim", 1), ("sums", 2)],
        |ops, v| recipe::binary_attachment(ops, v[0][0], [v[1][0], v[1][1]]).to_vec(),
    )?);
    text.push_str(&Emitter::function(
        "query_phase",
        &[("bound", 1), ("log_width", 1), ("log_size", 1)],
        |ops, v| vec![recipe::query_phase(ops, v[0][0], v[1][0], v[2][0])],
    )?);
    text.push_str(&Emitter::function(
        "query_prefix",
        &[("live", 1), ("bound", 1)],
        |ops, v| vec![recipe::query_prefix(ops, v[0][0], v[1][0])],
    )?);
    text.push_str(&Emitter::function(
        "query_bank_words",
        &[("width", 1), ("live", 1)],
        |ops, v| vec![recipe::query_bank_words(ops, v[0][0], v[1][0])],
    )?);
    text.push_str(&Emitter::function(
        "query_point",
        &[("offset", 1), ("bound", 1)],
        |ops, v| vec![recipe::query_point(ops, v[0][0], v[1][0])],
    )?);
    text.push_str(&Emitter::function(
        "fq_query_equality",
        &[("x", 1), ("y", 1)],
        |ops, v| vec![recipe::fq_query_equality(ops, v[0][0], v[1][0])],
    )?);
    text.push_str(&Emitter::function(
        "fq_query_tail_correction",
        &[("state", 2), ("coordinate", 1), ("tail", 1)],
        |ops, v| {
            vec![
                recipe::fq_query_tail_correction(ops, v[0][0], v[1][0], v[2][0], v[0][1])
                    .evaluate(ops),
            ]
        },
    )?);
    for (name, high) in [("record_prefix_low", false), ("record_prefix_high", true)] {
        text.push_str(&Emitter::function(
            name,
            &[("prefix", 2), ("coordinate", 1)],
            |ops, v| {
                weight_recipe::prefix_step(
                    [v[0][0], v[0][1]],
                    v[1][0],
                    ops.one(),
                    high,
                    |a, b| ops.add(a, b),
                    |a, b| ops.sub(a, b),
                    |a, b| ops.mul(a, b),
                )
                .to_vec()
            },
        )?);
    }
    text.push_str(&Emitter::function(
        "record_mass_complement",
        &[("mass", 1)],
        |ops, v| {
            vec![weight_recipe::complement(ops.one(), v[0][0], |a, b| {
                ops.sub(a, b)
            })]
        },
    )?);
    text.push_str(&Emitter::function(
        "fq_residual",
        &[("sum", 1), ("abc", 3), ("eta", 1)],
        |ops, v| {
            vec![claim_recipe::residual(
                v[0][0],
                [v[1][0], v[1][1], v[1][2]],
                Some(v[2][0]),
                |x, y| ops.mul(x, y),
                |x, y| ops.sub(x, y),
                |x, y| ops.add(x, y),
            )]
        },
    )?);
    text.push_str(&Emitter::function(
        "fq_accumulate",
        &[("sum", 1), ("lambda", 1), ("claim", 1)],
        |ops, v| {
            vec![claim_recipe::accumulate(
                v[0][0],
                v[1][0],
                v[2][0],
                |x, y| ops.mul(x, y),
                |x, y| ops.add(x, y),
            )]
        },
    )?);
    text.push_str(&Emitter::function(
        "fq_correct",
        &[("sum", 1), ("lambda", 1), ("constant", 1), ("mass", 1)],
        |ops, v| {
            let term = claim_recipe::weight(v[2][0], v[1][0], |x, y| ops.mul(x, y));
            vec![claim_recipe::correct(
                v[0][0],
                term,
                Some(v[3][0]),
                |x, y| ops.mul(x, y),
                |x, y| ops.sub(x, y),
            )]
        },
    )?);
    text.push_str(&Emitter::function(
        "fq_query_slice_weight",
        &[("coefficient", 1), ("lambda", 1)],
        |ops, v| vec![claim_recipe::weight(v[0][0], v[1][0], |a, b| ops.mul(a, b))],
    )?);
    text.push_str(&Emitter::function(
        "fq_query_slice_double",
        &[("coefficient", 1)],
        |ops, v| vec![claim_recipe::double(v[0][0], |a, b| ops.add(a, b))],
    )?);
    text.push_str(&Emitter::function(
        "comparison_factors",
        &[("draws", 2), ("indicators", 3)],
        |ops, v| {
            comparison_factors([v[0][0], v[0][1]], [v[1][0], v[1][1], v[1][2]], |a, b| {
                ops.mul(a, b)
            })
            .to_vec()
        },
    )?);
    text.push_str(&Emitter::function(
        "decoder_claim",
        &[("draws", 2), ("pieces", 2)],
        |ops, v| {
            let mut claim = ops.sub(ops.one(), ops.one());
            for (&draw, &piece) in v[0].iter().zip(&v[1]) {
                claim = decoder_claim(
                    claim,
                    draw,
                    piece,
                    |a, b| ops.add(a, b),
                    |a, b| ops.mul(a, b),
                );
            }
            vec![claim]
        },
    )?);
    for (name, signed) in [("comparison_unsigned", false), ("comparison_signed", true)] {
        text.push_str(&Emitter::function(
            name,
            &[("masses", 3), ("coefficients", 4), ("witness", 8)],
            |ops, v| {
                vec![comparison_selected(
                    signed,
                    ops.one(),
                    std::array::from_fn(|i| v[0][i]),
                    std::array::from_fn(|i| v[1][i]),
                    std::array::from_fn(|i| v[2][i]),
                    |a, b| ops.add(a, b),
                    |a, b| ops.mul(a, b),
                )]
            },
        )?);
    }
    // Each flag bucket has a Boolean target, so device projection only needs XOR.
    let target_mask = |signed| {
        (0..8).fold(0u8, |mask, pattern| {
            let bit = |index| pattern & (1 << index) != 0;
            let selected = comparison_selected(
                signed,
                true,
                [true, false, true],
                [false, false, false, true],
                [false, false, false, false, false, bit(0), bit(1), bit(2)],
                |a, b| a ^ b,
                |a, b| a & b,
            );
            mask | (u8::from(selected) << pattern)
        })
    };
    writeln!(
        text,
        "BJC_RECIPE_INLINE unsigned comparison_target_mask(bool is_signed) {{ return is_signed ? 0x{:02x}u : 0x{:02x}u; }}",
        target_mask(true),
        target_mask(false),
    )?;
    text.push_str("}\n#undef BJC_RECIPE_INLINE\n");
    Ok(text)
}

pub fn generate(out: &Path) -> Result<(), Box<dyn Error>> {
    fs::write(out.join("round_recipes.cuh"), header()?)?;
    let mut map = String::from("#ifdef __CUDA_ARCH__\nstatic __device__ __constant__\n#else\nstatic constexpr\n#endif\nunsigned char DecoderMap[2][4096] = {\n");
    for width in [32, 64] {
        map.push_str("{\n");
        for position in 0..64 {
            for bit in 0..64 {
                let index = decoder_source(width, position, bit).map_or(0, |(source, i)| {
                    1 + i + 64 * usize::from(source == DecoderSource::Gap)
                });
                write!(map, "{index},")?;
            }
            map.push('\n');
        }
        map.push_str("},\n");
    }
    map.push_str("};\n");
    fs::write(out.join("sparse_decoder.cuh"), map)?;
    Ok(())
}
