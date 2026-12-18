//! Reproducible profiling contract for the pinned depth-12 reduction.
//!
//! The `profile` example consumes this inventory. Counts derived from the enforced
//! event schedule and verified proof storage are distinct from source-level
//! arithmetic and buffer models. No census result authenticates returned claims,
//! changes admission, or measures allocator/RSS or machine instructions.

use crate::nonce::{GrindBits, ReplayNonces};
use crate::{event_schedule, Action, Error, Event, Phase, Proof, Shape, WRAPPER_LABEL};
use binary_jolt_keccak_gkr::GKR_DOMAIN;
use jolt_field::F128;
use jolt_transcript::{BytesMsg, Encoding};
use std::mem::size_of;

const LANES: usize = 25;
const WORD_BITS: usize = 64;
const LANE_FIELDS: usize = LANES.next_power_of_two();
const LANE_VARS: usize = LANE_FIELDS.ilog2() as usize;
const WORD_VARS: usize = WORD_BITS.ilog2() as usize;
const PACK_VARS: usize = 4;
const PACK_FIELDS: usize = 1 << PACK_VARS;
const LOCAL_VARS: usize = LANE_VARS + WORD_VARS;
const PRODUCT_FIELDS: usize = 47;
const PROJECTION_SUBSET_FIELDS: usize = 4 * 16;
const THETA_COLUMNS: usize = 5;
const THETA_TERMS: usize = 2;
const LAYER_WEIGHT_FIELDS: usize = LANES + WORD_VARS;
const IOTA_COEFFICIENTS: usize = WORD_VARS + 1;
const SLOT_EQUALITY_TABLES: usize = 3;

// Each doubling in multilinear.rs::eq_table uses one product per old entry.
const fn equality_products(fields: usize) -> usize {
    fields - 1
}

// verify.rs::slot_weights builds two segment tables and one lane table per opening.
fn slot_equality_fields(shape: Shape) -> usize {
    2 * shape.segments().next_power_of_two() + LANE_FIELDS
}

fn slot_equality_products(shape: Shape) -> usize {
    slot_equality_fields(shape) - SLOT_EQUALITY_TABLES
}

fn pack_segment_vars(shape: Shape) -> usize {
    shape.stack_log() - PACK_VARS - LANE_VARS
}

/// Source-level F128 products in the pinned serial verifier, excluding transcripts.
/// A multiplication by a constant or the initial zero Horner accumulator still
/// counts as a source operation; compiler elimination and SIMD are not modeled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArithmeticModel {
    pub initial: usize,
    /// Products in each layer after the first, which uses output-word weights.
    pub per_layer: usize,
    pub layers: usize,
    pub middle_opening: usize,
    pub input_and_output_openings: usize,
    pub native_warm_multiplications: usize,
    pub wrapper_first_scalar_multiplications: usize,
    pub external_boundary_split_multiplications: usize,
    /// Once per process: claims.rs WORD_TAIL has seven inversions and twelve products.
    pub cold_word_tail_inversions: usize,
    pub cold_word_tail_multiplications: usize,
    /// transcript.rs::product_point tests each product draw for `s^(2^64) = s`;
    /// an honest layer draws once unless the point lies in `F_(2^64)`.
    pub subfield_test_squares_per_layer: usize,
    /// Binary Jolt’s F128 inverse uses 126 products and 127 squares.
    pub multiplications_per_inversion: usize,
    pub squares_per_inversion: usize,
}

impl ArithmeticModel {
    fn depth12(shape: Shape) -> Self {
        let layers = shape.depth();
        let segments = shape.segments();
        let segment_eq = equality_products(segments.next_power_of_two());
        let lane_eq = equality_products(LANE_FIELDS);
        let bit_eq = equality_products(WORD_BITS);
        let initial = lane_eq + segment_eq + LANES + 1 + equality_products(PACK_FIELDS);

        // weights.rs uses one lane dot and a product of affine bit factors for
        // the output claim. For layer weights it builds the word correlations
        // with one setup product per coordinate and three per old entry.
        let output_at_point = LANES + 2 * WORD_VARS + 1;
        let layer_contract = LANES * (THETA_TERMS + 1);
        let layer_at_point = WORD_VARS + 3 * bit_eq + layer_contract;
        let output_iota = segments + 1;
        // Iota includes the direct lane 0 term alongside the two theta columns.
        let iota_terms = 1 + THETA_TERMS * (LANES / THETA_COLUMNS);
        let layer_iota = bit_eq + iota_terms * (IOTA_COEFFICIENTS + 1);
        // verify_layer projects and evaluates the product polynomial, scales
        // iota, builds RMFE powers, then reduces the pack/segment and local points.
        // Each equality round recovers its constant and evaluates the unscaled cofactor.
        let shared_layer = 2 * PRODUCT_FIELDS
            + segment_eq
            + 1
            + 23
            + 4 * pack_segment_vars(shape)
            + 4 * LOCAL_VARS
            + lane_eq
            + 3
            + 2 * LANES
            + 2;
        let first_layer = shared_layer + output_iota + output_at_point;
        let per_layer = shared_layer + layer_iota + layer_at_point;

        let slot_sumcheck = 3 * shape.slot_log();
        let slot_eq = slot_equality_products(shape);
        // The middle contracts only the committed middle states. The input contracts all states.
        let middle_opening = slot_sumcheck + slot_eq + (segments - 1) + LANES + 2 + 1;
        let input_pack = 3 * PACK_VARS + equality_products(PACK_FIELDS) + PACK_FIELDS;
        let layer_at_slices = bit_eq + LANES * THETA_TERMS * WORD_BITS + layer_contract;
        let slice_claim = bit_eq + WORD_BITS;
        let output_claim = lane_eq + LANES + 1;
        let input_and_output_openings = input_pack
            + slot_sumcheck
            + slot_eq
            + segments
            + layer_at_slices
            + 2
            + slice_claim
            + output_claim;
        Self {
            initial,
            per_layer,
            layers,
            middle_opening,
            input_and_output_openings,
            native_warm_multiplications: initial
                + first_layer
                + (layers - 1) * per_layer
                + middle_opening
                + input_and_output_openings,
            wrapper_first_scalar_multiplications: 0,
            external_boundary_split_multiplications: 2 * 2,
            cold_word_tail_inversions: 7,
            cold_word_tail_multiplications: 12,
            subfield_test_squares_per_layer: 64,
            multiplications_per_inversion: 126,
            squares_per_inversion: 127,
        }
    }
}

/// Named logical field buffers at the two largest allocation phases of the
/// native verifier. Its input is a field slice, so it needs no byte-stream scratch.
/// Counts are simultaneous logical contents, not Vec capacities or measured RSS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifierBuffers {
    /// Claim with output weights at the start of the first layer.
    pub first_claim_fields: usize,
    /// The same claim after it receives the first layer's weights.
    pub preceding_layer_claim_fields: usize,
    /// Owned product message fields. The verifier borrows the message from the proof.
    pub product_fields: usize,
    pub segment_weights_fields: usize,
    pub embedding_weights_fields: usize,
    pub local_point_fields: usize,
    /// Lane equality and shifted word correlation tables during the layer check.
    pub local_equality_fields: usize,
    pub chi_weights_fields: usize,
    pub transpose_weights_fields: usize,
    pub transpose_columns_fields: usize,
    /// Dense slot table metric in the profile JSON. The verifier uses zero fields here.
    pub slot_rows_fields: usize,
    /// Dense first-fold metric in the profile JSON. The verifier uses zero fields here.
    pub slot_first_fold_fields: usize,
    pub returned_middle_point_fields: usize,
    pub input_low_and_slot_point_fields: usize,
    pub layer_live_fields: usize,
    pub opening_live_fields: usize,
    pub peak_logical_fields: usize,
    pub peak_logical_bytes: usize,
    /// The wrapper actually allocates this scheduled Vec capacity in this build.
    pub wrapper_schedule_len: usize,
    pub wrapper_schedule_capacity_bytes: usize,
    pub wrapper_initial_fields: usize,
}

impl VerifierBuffers {
    fn depth12(shape: Shape, events: Vec<Event>) -> Self {
        let segment_weights_fields = shape.segments().next_power_of_two();
        let segment_vars = shape.slot_log() - LANE_VARS;
        let claim_point_fields = pack_segment_vars(shape);
        let first_claim_fields = LANES + PACK_FIELDS + claim_point_fields;
        let preceding_layer_claim_fields = LAYER_WEIGHT_FIELDS + PACK_FIELDS + claim_point_fields;
        let local_equality_fields = LANE_FIELDS + WORD_BITS;
        // verify_layer updates one claim in place. The middle opening still
        // uses the original segment draw and output lane equality table.
        let shared_fields = preceding_layer_claim_fields + segment_vars + LANE_VARS + LANE_FIELDS;
        // The projection's subset tables are gone by at_point, when the lane and
        // word tables coexist with theta column sums. Both messages borrow proof storage.
        let projection = shared_fields + PROJECTION_SUBSET_FIELDS;
        let at_point =
            shared_fields + PACK_FIELDS + LOCAL_VARS + local_equality_fields + THETA_COLUMNS;
        let layer = projection.max(at_point);

        let input_point_prefix = shape.stack_log();
        let returned_middle_point_fields = input_point_prefix + WORD_VARS;
        let input_low_and_slot_point_fields = PACK_VARS + shape.slot_log();
        // At slice_claim's batching dot, the input point still lacks its word
        // tail. The lane weights, fresh word coordinates and their equality table
        // coexist while the slices are borrowed from the proof.
        let opening = shared_fields
            + returned_middle_point_fields
            + input_low_and_slot_point_fields
            + LANE_FIELDS
            + input_point_prefix
            + WORD_VARS
            + WORD_BITS;
        let peak = layer.max(opening);
        Self {
            first_claim_fields,
            preceding_layer_claim_fields,
            product_fields: 0,
            segment_weights_fields,
            embedding_weights_fields: PACK_FIELDS,
            local_point_fields: LOCAL_VARS,
            local_equality_fields,
            chi_weights_fields: LANES,
            transpose_weights_fields: LAYER_WEIGHT_FIELDS,
            transpose_columns_fields: THETA_COLUMNS,
            slot_rows_fields: 0,
            slot_first_fold_fields: 0,
            returned_middle_point_fields,
            input_low_and_slot_point_fields,
            layer_live_fields: layer,
            opening_live_fields: opening,
            peak_logical_fields: peak,
            peak_logical_bytes: peak * 16,
            wrapper_schedule_len: events.len(),
            wrapper_schedule_capacity_bytes: events.capacity() * size_of::<Event>(),
            wrapper_initial_fields: 0,
        }
    }
}

/// Source-derived retained witness/prover allocations for one native batch.
/// Worker scratch, temporary product tables, allocator overhead and RSS are not
/// included in `retained_and_main_scratch_bytes`; this is not a peak bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProverMemoryModel {
    pub input_bytes: usize,
    pub extent_bytes: usize,
    pub committed_boundary_bytes: usize,
    pub main_scratch_bytes: usize,
    pub caller_group_equality_bytes: usize,
    pub per_worker_witness_buffers_bytes: usize,
    pub retained_and_main_scratch_bytes: usize,
}

impl ProverMemoryModel {
    fn depth12(shape: Shape) -> Self {
        let n = shape.n();
        let extent_bytes = shape.segments() * n * 25 * size_of::<u64>();
        let committed_boundary_bytes = (1usize << shape.stack_log()) * 8;
        // prover.rs Scratch: rows=2^(y_vars-SKIP), ROW=2*1600 words,
        // with a full table and its quarter-sized folding destination.
        let rows = 1usize << (shape.n_log() - 3 - 4);
        let main_scratch_bytes = (rows + (rows / 4).max(1)) * 3200 * 8;
        let input_bytes = n * 25 * 8;
        let caller_group_equality_bytes = n * 16;
        Self {
            input_bytes,
            extent_bytes,
            committed_boundary_bytes,
            main_scratch_bytes,
            caller_group_equality_bytes,
            per_worker_witness_buffers_bytes: 1600 * 8 * size_of::<u64>(),
            retained_and_main_scratch_bytes: input_bytes
                + extent_bytes
                + committed_boundary_bytes
                + main_scratch_bytes
                + caller_group_equality_bytes,
        }
    }
}

/// Selected source-level field-array traffic, independent of cache behavior.
/// A read/write is one explicit field element access, including zero fills;
/// byte counts multiply by 16. These kernels are an identified subtotal, not
/// total memory traffic: scalars, other tables, transcripts and allocation are
/// excluded. Compiler load reuse is not assumed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrafficModel {
    pub slot_opening_reads: usize,
    pub slot_opening_writes: usize,
    pub transpose_reads: usize,
    pub transpose_writes: usize,
    pub transpose_xors: usize,
    pub selected_field_read_bytes: usize,
    pub selected_field_write_bytes: usize,
}

impl TrafficModel {
    fn depth12(shape: Shape) -> Self {
        let segments = shape.segments();
        let slot_fields = 2 * slot_equality_fields(shape) + WORD_BITS;
        let tables = 2 * SLOT_EQUALITY_TABLES + 1;
        let equality_updates =
            2 * (2 * slot_equality_products(shape) + equality_products(WORD_BITS));
        // The input contraction reads slices and source bits for both theta
        // terms, then reads target lanes, column sums and retained lane weights.
        let input_contraction_reads = LANES * (THETA_TERMS * (2 * WORD_BITS + 1) + 3);
        let slot_opening_reads =
            equality_updates + 2 * (segments - 1 + segments) + 2 * LANES + input_contraction_reads;
        let slot_opening_writes = slot_fields + tables + equality_updates + THETA_COLUMNS;
        // after_linear permutes the lanes through pi and copies the word point.
        let transpose_fields = shape.depth() * LAYER_WEIGHT_FIELDS;
        Self {
            slot_opening_reads,
            slot_opening_writes,
            transpose_reads: transpose_fields,
            transpose_writes: transpose_fields,
            transpose_xors: 0,
            selected_field_read_bytes: 16 * (slot_opening_reads + transpose_fields),
            selected_field_write_bytes: 16 * (slot_opening_writes + transpose_fields),
        }
    }
}

/// Source inventory for the caller's claim adapter; not executed by the native
/// profiler. Routing copies or permutes F128 coordinates and retains claim endpoints.
/// Endpoint field counts omit typed Vec/enum metadata, capacity and allocator
/// overhead. The direct link endpoint is retained exactly once per family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutingModel {
    pub shard_jolt_to_field_conversions: usize,
    pub returned_field_to_jolt_conversions: usize,
    pub boundary_split_products: usize,
    pub split_transcript_fields: usize,
    pub retained_tensor_endpoints: usize,
    pub retained_endpoint_point_fields: usize,
    pub retained_endpoint_values: usize,
    pub largest_native_point_fields: usize,
    pub largest_permuted_point_fields: usize,
}

impl RoutingModel {
    fn family(k: usize) -> Self {
        let endpoints = 6;
        Self {
            shard_jolt_to_field_conversions: 0,
            returned_field_to_jolt_conversions: 0,
            boundary_split_products: 4,
            split_transcript_fields: 4,
            retained_tensor_endpoints: endpoints,
            retained_endpoint_point_fields: endpoints * (k + 11),
            retained_endpoint_values: endpoints,
            largest_native_point_fields: k + 12,
            largest_permuted_point_fields: k + 11,
        }
    }
}

/// One protected challenge site, with actual verified wire encoding and nonce.
/// `nonce + 1` is not a measurement of hash attempts: parallel/vector grinding
/// may evaluate extra candidates. No primitive hash-operation count is reported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NonceMeasurement {
    pub phase: Phase,
    pub difficulty: u32,
    pub nonce: u64,
    pub encoded_bytes: usize,
}

/// Counts whose source is the enforced native event tape, with a native shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Census {
    pub family_log_instances: usize,
    pub native_log_instances: usize,
    pub shards: usize,
    pub native_message_fields_per_shard: usize,
    pub native_label_calls_per_shard: usize,
    pub native_observe_calls_per_shard: usize,
    pub native_sample_calls_per_shard: usize,
    pub protected_sites_per_shard: usize,
    pub difficulty_histogram_per_shard: [usize; 7],
    pub expected_nonce_trials_per_shard: u64,
    pub wrapper_bound_words_per_shard: usize,
    pub wrapper_bound_fields_per_shard: usize,
    pub wrapper_prefix_absorbed_bytes_per_shard: usize,
    pub native_absorbed_bytes_per_shard: usize,
    pub native_squeezed_bytes_per_shard: usize,
    pub wrapper_label_encoding_bytes: usize,
    pub native_label_encoding_bytes: usize,
    pub wrapper_field_to_jolt_conversions_per_shard: usize,
    pub wrapper_jolt_to_field_conversions_per_shard: usize,
    pub native_returned_openings_per_shard: usize,
    pub native_returned_point_fields_per_shard: usize,
    pub routed_targets_per_shard: usize,
    pub direct_targets_per_family: usize,
    pub caller_output_lane_bytes_per_shard: usize,
    pub caller_split_target_bytes_per_shard: usize,
    pub arithmetic: ArithmeticModel,
    pub verifier_buffers: VerifierBuffers,
    pub prover_memory: ProverMemoryModel,
    pub traffic: TrafficModel,
    pub routing: RoutingModel,
}

impl Census {
    /// Inventory a nonempty depth-12 family in the profiling domain.
    /// The framework admits statements by their protocol shape.
    pub fn family(log_instances: usize) -> Result<Self, Error> {
        if !(9..=32).contains(&log_instances) {
            return Err(Error::Shape);
        }
        let k = log_instances;
        let shape = Shape::new(k, 12).map_err(|_| Error::Shape)?;
        let events = event_schedule(shape)?;
        let mut labels = 0;
        let mut observes = 0;
        let mut samples = 0;
        let mut histogram = [0usize; 7];
        let mut trials = 0;
        for event in &events {
            match event.action {
                Action::Label => labels += 1,
                Action::Observe { .. } => observes += 1,
                Action::Sample { bits, .. } => {
                    samples += 1;
                    if bits != 0 {
                        *histogram.get_mut(bits as usize).ok_or(Error::Shape)? += 1;
                        trials += 1u64 << bits;
                    }
                }
            }
        }
        let protected_sites = histogram.iter().sum::<usize>();
        let word_bytes = 0u64.encode().as_ref().len();
        let field_bytes = F128::from_raw(0).encode().as_ref().len();
        let wrapper_label_bytes = BytesMsg(WRAPPER_LABEL).encode().as_ref().len();
        let native_label_bytes = BytesMsg(GKR_DOMAIN).encode().as_ref().len();
        Ok(Self {
            family_log_instances: log_instances,
            native_log_instances: k,
            shards: 1,
            native_message_fields_per_shard: shape.proof_len(),
            native_label_calls_per_shard: labels,
            native_observe_calls_per_shard: observes,
            native_sample_calls_per_shard: samples,
            protected_sites_per_shard: protected_sites,
            difficulty_histogram_per_shard: histogram,
            expected_nonce_trials_per_shard: trials,
            wrapper_bound_words_per_shard: 1,
            wrapper_bound_fields_per_shard: k,
            wrapper_prefix_absorbed_bytes_per_shard: word_bytes
                + wrapper_label_bytes
                + k * field_bytes,
            native_absorbed_bytes_per_shard: labels * (word_bytes + native_label_bytes)
                + observes * (word_bytes + field_bytes)
                + protected_sites * word_bytes,
            native_squeezed_bytes_per_shard: samples * field_bytes + protected_sites * word_bytes,
            wrapper_label_encoding_bytes: wrapper_label_bytes,
            native_label_encoding_bytes: native_label_bytes,
            wrapper_field_to_jolt_conversions_per_shard: 0,
            wrapper_jolt_to_field_conversions_per_shard: 0,
            native_returned_openings_per_shard: 3,
            native_returned_point_fields_per_shard: 3 * k + 35,
            routed_targets_per_shard: 5,
            direct_targets_per_family: 1,
            caller_output_lane_bytes_per_shard: 25 * 16,
            caller_split_target_bytes_per_shard: 4 * 16,
            arithmetic: ArithmeticModel::depth12(shape),
            verifier_buffers: VerifierBuffers::depth12(shape, events),
            prover_memory: ProverMemoryModel::depth12(shape),
            traffic: TrafficModel::depth12(shape),
            routing: RoutingModel::family(k),
        })
    }

    /// Measure the already successfully verified wrapper proof. Framing is read
    /// only for counters; this function is not a substitute for wrapper.verify.
    pub fn verified_nonces(&self, proof: &Proof) -> Result<Vec<NonceMeasurement>, Error> {
        let shape = Shape::new(self.native_log_instances, 12).map_err(|_| Error::Shape)?;
        let mut bytes = ReplayNonces::new(&proof.nonces);
        let mut result = Vec::with_capacity(self.protected_sites_per_shard);
        for event in event_schedule(shape)? {
            let Action::Sample { bits, .. } = event.action else {
                continue;
            };
            if bits == 0 {
                continue;
            }
            let start = bytes.position();
            let nonce = bytes.next(GrindBits::new(bits).ok_or(Error::NonceEncoding)?)?;
            let encoded_bytes = bytes.position() - start;
            result.push(NonceMeasurement {
                phase: event.phase,
                difficulty: bits,
                nonce,
                encoded_bytes,
            });
        }
        if bytes.position() != proof.nonces.len() {
            return Err(Error::ExtraNonces);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
