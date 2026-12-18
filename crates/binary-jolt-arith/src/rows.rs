//! The canonical Spartan outer lane relation.

mod lane;
pub use lane::{
    lane_entry, routed_columns, theta_power, LaneEntry, LaneFailure, LaneForm, LaneValues,
    LANE_COMPONENTS, LANE_RESIDUAL_COMPONENTS, LANE_ROWS, LANE_ROW_VARIABLES,
};
