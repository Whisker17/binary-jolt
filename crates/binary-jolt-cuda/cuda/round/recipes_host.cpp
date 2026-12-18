#include "recipe_fields.cuh"

extern "C" void binary_jolt_recipe_product(uint32_t arity, bool at_one,
    const bjc::F128* values, const bjc::F128* slopes, bjc::F128* out) {
  const bjc_recipe::BinaryOps ops;
  if (arity == 2) {
    if (at_one) bjc_recipe::product_pair_one(ops, values, slopes, out);
    else bjc_recipe::product_pair_zero(ops, values, slopes, out);
  } else {
    if (at_one) bjc_recipe::product_four_one(ops, values, slopes, out);
    else bjc_recipe::product_four_zero(ops, values, slopes, out);
  }
}

extern "C" void binary_jolt_recipe_nodes(const bjc::F128* coefficients, bjc::F128* out) {
  bjc_recipe::quadratic_at_nodes(bjc_recipe::BinaryOps{}, coefficients, out);
}

extern "C" void binary_jolt_recipe_attachment(const bjc::F128* claim,
    const bjc::F128* sums, bjc::F128* out) {
  bjc_recipe::binary_attachment(bjc_recipe::BinaryOps{}, claim, sums, out);
}

namespace {
void encode(const bjc::PrimeWord* in, bjc::PrimeWord* out, unsigned count,
    const bjc::PrimeConstants& constants) {
  for (unsigned i = 0; i < count; ++i) out[i] = bjc::prime_encode(in[i], constants);
}
void decode(bjc::PrimeWord* values, unsigned count, const bjc::PrimeConstants& constants) {
  for (unsigned i = 0; i < count; ++i) values[i] = bjc::prime_decode(values[i], constants);
}
}

extern "C" void binary_jolt_recipe_binary_product(const bjc::F128* weights,
    const bjc::F128* values, bjc::F128* out) {
  bjc_recipe::bit_product(bjc_recipe::BinaryOps{}, weights, values, out);
}

extern "C" void binary_jolt_recipe_rank_one(const bjc::PrimeConstants* constants,
    bool at_one, const bjc::PrimeWord* a, const bjc::PrimeWord* b,
    const bjc::PrimeWord* c, bjc::PrimeWord* out) {
  const bjc_recipe::PrimeOps ops{*constants};
  bjc::PrimeWord aa[2], bb[2], cc[2];
  encode(a, aa, 2, *constants); encode(b, bb, 2, *constants); encode(c, cc, 2, *constants);
  if (at_one) bjc_recipe::rank_one_endpoint_one(ops, aa, bb, cc, out);
  else bjc_recipe::rank_one_endpoint_zero(ops, aa, bb, cc, out);
  bjc_recipe::rank_one_leading(ops, aa, bb, out + 1);
  decode(out, 2, *constants);
}

extern "C" void binary_jolt_recipe_query_product(const bjc::PrimeConstants* constants,
    const bjc::PrimeWord* weights, const bjc::PrimeWord* values, bjc::PrimeWord* out) {
  bjc::PrimeWord w[2], x[2];
  encode(weights, w, 2, *constants); encode(values, x, 2, *constants);
  bjc_recipe::bit_product(bjc_recipe::PrimeOps{*constants}, w, x, out);
  decode(out, 2, *constants);
}

extern "C" void binary_jolt_recipe_query(const bjc::PrimeConstants* constants,
    const bjc::PrimeWord* claim, const bjc::PrimeWord* sums, bjc::PrimeWord* out) {
  bjc::PrimeWord c, s[2];
  encode(claim, &c, 1, *constants); encode(sums, s, 2, *constants);
  bjc_recipe::fq_query(bjc_recipe::PrimeOps{*constants}, &c, s, out);
  decode(out, 3, *constants);
}

extern "C" void binary_jolt_recipe_zerocheck(const bjc::PrimeConstants* constants,
    bool at_one, const bjc::PrimeWord* tau, const bjc::PrimeWord* claim,
    const bjc::PrimeWord* value, const bjc::PrimeWord* inverse,
    const bjc::PrimeWord* leading, bjc::PrimeWord* out) {
  const bjc_recipe::PrimeOps ops{*constants};
  bjc::PrimeWord t, c, v, i, l;
  encode(tau, &t, 1, *constants); encode(claim, &c, 1, *constants);
  encode(value, &v, 1, *constants); encode(inverse, &i, 1, *constants);
  encode(leading, &l, 1, *constants);
  if (at_one) bjc_recipe::fq_zerocheck_one(ops, &t, &c, &v, &i, &l, out);
  else bjc_recipe::fq_zerocheck_zero(ops, &t, &c, &v, &i, &l, out);
  decode(out, 3, *constants);
}

extern "C" void binary_jolt_recipe_affine(const bjc::PrimeConstants* constants,
    const bjc::PrimeWord* low, const bjc::PrimeWord* high,
    const bjc::PrimeWord* challenge, bjc::PrimeWord* out) {
  bjc::PrimeWord lo, hi, r;
  encode(low, &lo, 1, *constants);
  encode(high, &hi, 1, *constants);
  encode(challenge, &r, 1, *constants);
  bjc_recipe::affine(bjc_recipe::PrimeOps{*constants}, &lo, &hi, &r, out);
  decode(out, 1, *constants);
}
