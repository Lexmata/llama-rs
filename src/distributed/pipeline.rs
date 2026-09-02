//! Pipeline executor for distributed inference
//!
//! Chains forward passes across ordered shard nodes, sending hidden states
//! through the pipeline from first shard to last.

use crate::tensor::Tensor;

use super::proto::shard_service_client::ShardServiceClient;
use super::proto::{CarriedSelection, ForwardRequest, ResetRequest};
use super::tensor_transfer::{tensor_from_proto, tensor_to_proto};
use super::{DistributedError, DistributedResult};

/// A connected shard client with metadata.
pub struct ShardConnection {
    /// gRPC client for this shard
    pub client: ShardServiceClient<tonic::transport::Channel>,
    /// Human-readable shard name
    pub name: String,
    /// Layer range this shard handles
    pub layer_start: usize,
    pub layer_end: usize,
}

/// Executes the distributed forward pass pipeline by chaining
/// hidden state transfers through an ordered sequence of shards.
pub struct PipelineExecutor {
    /// Ordered shard connections (first shard processes earliest layers)
    shards: Vec<ShardConnection>,
    /// Per-ROW forward budget. A request carrying T rows gets T times this:
    /// a prefill on a streamed MoE stage is T single-token forwards of expert
    /// I/O -- a 60-token prompt on GLM-5.2 is minutes on one stage -- and a
    /// fixed single-token timeout cancelled it mid-flight.
    row_timeout: std::time::Duration,
}

/// The client-side bound for a forward request of `rows` rows.
pub fn forward_timeout(row_timeout: std::time::Duration, rows: usize) -> std::time::Duration {
    row_timeout.saturating_mul(rows.max(1) as u32)
}

impl PipelineExecutor {
    /// Create a new pipeline executor from a list of connected shards.
    pub fn new(
        shards: Vec<ShardConnection>,
        row_timeout: std::time::Duration,
    ) -> DistributedResult<Self> {
        if shards.is_empty() {
            return Err(DistributedError::NoShards);
        }
        Ok(Self {
            shards,
            row_timeout,
        })
    }

    /// Number of shards in the pipeline.
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Run the forward pass through all shards in sequence.
    ///
    /// Takes the hidden state from the embedding layer, sends it through
    /// each shard's layers, and returns the final hidden state for
    /// norm + logits computation.
    ///
    /// `&self`: nothing here is per-executor state, so any number of
    /// sequences may be in flight at once. Each stage serialises its own
    /// forwards, so stage i works on sequence j while stage i+1 finishes j-1.
    pub async fn forward(
        &self,
        hidden: &Tensor,
        position: usize,
        sequence_id: u64,
    ) -> DistributedResult<Tensor> {
        let mut current_hidden = hidden.clone();
        // `hidden` is one row ([hidden]) for decode or T rows ([T, hidden])
        // for a prefill. Every stage processes all T rows and hands all T
        // outputs on; the coordinator takes the last row for logits.
        let rows = if current_hidden.ndim() == 2 {
            current_hidden.shape()[0]
        } else {
            1
        };
        // Fresh per call: a DSA selection is only meaningful at the position
        // it was computed at. One per row, handed from stage to stage.
        let mut carried: Vec<Option<Vec<u32>>> = vec![None; rows];

        for shard in &self.shards {
            // tonic channels are cheap to clone and multiplex one connection.
            let mut client = shard.client.clone();
            let hidden_proto = tensor_to_proto(&current_hidden);

            let request = ForwardRequest {
                hidden_state: Some(hidden_proto),
                position: position as u32,
                seq_len: (position + rows) as u32,
                has_carried_selection: false,
                carried_selection: Vec::new(),
                sequence_id,
                row_selections: carried
                    .iter()
                    .map(|c| CarriedSelection {
                        present: c.is_some(),
                        selection: c.clone().unwrap_or_default(),
                    })
                    .collect(),
            };

            // Bound the call here, scaled by rows, rather than on the channel:
            // a channel-level timeout is one number for every request and
            // cannot know how many rows this one carries.
            let budget = forward_timeout(self.row_timeout, rows);
            let mut request = tonic::Request::new(request);
            request.set_timeout(budget);
            let response = tokio::time::timeout(budget, client.forward(request))
                .await
                .map_err(|_| {
                    DistributedError::Shard(format!(
                        "forward on shard '{}' (layers {}..{}) exceeded {:?} for {rows} row(s)",
                        shard.name, shard.layer_start, shard.layer_end, budget
                    ))
                })?
                .map_err(|e| {
                    DistributedError::Shard(format!(
                        "forward failed on shard '{}' (layers {}..{}): {}",
                        shard.name, shard.layer_start, shard.layer_end, e
                    ))
                })?
                .into_inner();

            if !response.success {
                return Err(DistributedError::Shard(format!(
                    "shard '{}' returned error: {}",
                    shard.name, response.error
                )));
            }

            let output_proto = response.hidden_state.ok_or_else(|| {
                DistributedError::Shard(format!(
                    "shard '{}' returned empty hidden state",
                    shard.name
                ))
            })?;

            current_hidden = tensor_from_proto(&output_proto)?;
            carried = if response.row_selections.is_empty() {
                vec![
                    response
                        .has_carried_selection
                        .then_some(response.carried_selection);
                    rows
                ]
            } else {
                response
                    .row_selections
                    .into_iter()
                    .map(|c| c.present.then_some(c.selection))
                    .collect()
            };
        }

        Ok(current_hidden)
    }

    /// Forget one sequence on every shard, or every sequence when
    /// `sequence_id` is 0. A forward at position 0 does this implicitly for
    /// its own id; this is for freeing a sequence that will not continue.
    pub async fn reset_kv_caches(&self, sequence_id: u64) -> DistributedResult<()> {
        for shard in &self.shards {
            shard
                .client
                .clone()
                .reset_kv_cache(ResetRequest { sequence_id })
                .await
                .map_err(|e| {
                    DistributedError::Shard(format!(
                        "failed to reset KV cache on shard '{}': {}",
                        shard.name, e
                    ))
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod timeout_tests {
    use super::forward_timeout;
    use std::time::Duration;

    /// A prefill is T single-token forwards of expert I/O; its bound scales.
    #[test]
    fn the_forward_bound_scales_with_rows() {
        let base = Duration::from_secs(120);
        assert_eq!(
            forward_timeout(base, 0),
            base,
            "zero rows is treated as one"
        );
        assert_eq!(forward_timeout(base, 1), base);
        assert_eq!(forward_timeout(base, 60), Duration::from_secs(7200));
    }
}
