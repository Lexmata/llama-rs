//! Pipeline executor for distributed inference
//!
//! Chains forward passes across ordered shard nodes, sending hidden states
//! through the pipeline from first shard to last.

use crate::tensor::Tensor;

use super::proto::shard_service_client::ShardServiceClient;
use super::proto::{ForwardRequest, ResetRequest};
use super::tensor_transfer::{
    WireDtype, hidden_from_proto, selections_from_proto, selections_to_proto, tensor_to_proto_as,
};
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
    /// Ceiling on the scaled budget, so a wedged shard is still detected on
    /// a long prompt instead of waited on for hours.
    forward_ceiling: std::time::Duration,
    /// Precision hidden-state activations take on the wire. `F32` (default)
    /// is byte-identical to the historical behaviour; `Bf16`/`F16` halve the
    /// per-hop payload. Applied symmetrically: outgoing hidden states are
    /// encoded at this precision, and shard responses are decoded from it.
    /// The shard was told the same precision at `Configure`.
    wire_dtype: WireDtype,
}

/// The client-side bound for a forward request of `rows` rows: `row_timeout`
/// per row, never more than `ceiling`.
pub fn forward_timeout(
    row_timeout: std::time::Duration,
    rows: usize,
    ceiling: std::time::Duration,
) -> std::time::Duration {
    row_timeout
        .saturating_mul(rows.max(1).min(u32::MAX as usize) as u32)
        .min(ceiling)
}

impl PipelineExecutor {
    /// Create a new pipeline executor from a list of connected shards.
    ///
    /// `wire_dtype` is the precision hidden states cross the wire at; it must
    /// match what the shards were told at `Configure`. Use
    /// [`PipelineExecutor::new`] for the F32 default.
    pub fn with_wire_dtype(
        shards: Vec<ShardConnection>,
        row_timeout: std::time::Duration,
        forward_ceiling: std::time::Duration,
        wire_dtype: WireDtype,
    ) -> DistributedResult<Self> {
        if shards.is_empty() {
            return Err(DistributedError::NoShards);
        }
        Ok(Self {
            shards,
            row_timeout,
            forward_ceiling,
            wire_dtype,
        })
    }

    /// Create a new pipeline executor from a list of connected shards, with
    /// the byte-identical F32 wire precision.
    pub fn new(
        shards: Vec<ShardConnection>,
        row_timeout: std::time::Duration,
        forward_ceiling: std::time::Duration,
    ) -> DistributedResult<Self> {
        Self::with_wire_dtype(shards, row_timeout, forward_ceiling, WireDtype::F32)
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
            let request = ForwardRequest {
                hidden_state: Some(tensor_to_proto_as(&current_hidden, self.wire_dtype)?),
                position: position as u32,
                seq_len: (position + rows) as u32,
                sequence_id,
                row_selections: selections_to_proto(&carried),
            };

            // Bound the call here, scaled by rows, rather than on the channel:
            // a channel-level timeout is one number for every request and
            // cannot know how many rows this one carries. The budget travels
            // as the grpc-timeout header too, which tonic's server honours on
            // its own; the shard runs its compute off the async thread so
            // that deadline can actually fire there.
            let budget = forward_timeout(self.row_timeout, rows, self.forward_ceiling);
            let mut request = tonic::Request::new(request);
            request.set_timeout(budget);
            let response = tokio::time::timeout(budget, client.forward(request))
                .await
                .map_err(|_| {
                    DistributedError::Shard(format!(
                        "forward on shard '{}' (layers {}..{}) exceeded {:?} for {rows} row(s) \
                         of sequence {sequence_id} at position {position}",
                        shard.name, shard.layer_start, shard.layer_end, budget
                    ))
                })?
                .map_err(|status| {
                    // The shard answers NotFound only for a sequence it does
                    // not hold; every other failure is a shard error.
                    if status.code() == tonic::Code::NotFound {
                        DistributedError::SequenceLost {
                            sequence_id,
                            shard: shard.name.clone(),
                            message: status.message().to_string(),
                        }
                    } else {
                        DistributedError::Shard(format!(
                            "forward failed on shard '{}' (layers {}..{}) for sequence \
                             {sequence_id} at position {position}: {status}",
                            shard.name, shard.layer_start, shard.layer_end
                        ))
                    }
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

            current_hidden = hidden_from_proto(&output_proto)?;
            if response.row_selections.len() != rows {
                return Err(DistributedError::Shard(format!(
                    "shard '{}' returned {} row selections for {rows} row(s)",
                    shard.name,
                    response.row_selections.len()
                )));
            }
            carried = selections_from_proto(response.row_selections);
        }

        Ok(current_hidden)
    }

    /// Forget one sequence on every shard, or every sequence when
    /// `sequence_id` is 0. A forward at position 0 does this implicitly for
    /// its own id; this frees a sequence that will not continue, so it does
    /// not occupy a `max_sequences` slot until it ages out.
    /// Every shard is asked, even after one fails: a `?` on the first error
    /// left the remaining shards holding a `max_sequences` slot they would
    /// only reclaim by LRU eviction -- and since this now runs on every
    /// served request (`SequenceGuard::drop`), one broken shard would leak a
    /// slot per request on all the others. The failures are aggregated into
    /// one error naming each shard instead.
    ///
    /// Each call is also bounded client-side, exactly as `forward` is. The
    /// `grpc-timeout` header alone is the server's deadline; a shard that is
    /// wedged before it reads the request never applies it, and the caller
    /// would wait forever -- on a blocking thread, because the release
    /// bridges in through `block_in_place`.
    ///
    /// The shards are asked CONCURRENTLY, and that is a correctness property
    /// of the bound rather than a throughput nicety. Awaiting them in a loop
    /// costs `shards * row_timeout` when the cluster is wedged -- minutes on
    /// an eight-shard cluster -- and it is spent inside `SequenceGuard::drop`
    /// on a blocking thread, so every served request would stall there while
    /// holding its queue slot. Concurrently the whole release is bounded by
    /// one `row_timeout` no matter how many shards are down. `join_all`
    /// preserves order, so the aggregated message still names shards in
    /// pipeline order.
    pub async fn release_sequence(&self, sequence_id: u64) -> DistributedResult<()> {
        let releases = self.shards.iter().map(|shard| {
            let mut request = tonic::Request::new(ResetRequest { sequence_id });
            request.set_timeout(self.row_timeout);
            let mut client = shard.client.clone();
            let row_timeout = self.row_timeout;
            async move {
                match tokio::time::timeout(row_timeout, client.reset_kv_cache(request)).await {
                    Ok(Ok(_)) => None,
                    Ok(Err(e)) => Some(format!("'{}': {e}", shard.name)),
                    Err(_) => Some(format!("'{}': timed out after {row_timeout:?}", shard.name)),
                }
            }
        });
        let failures: Vec<String> = futures::future::join_all(releases)
            .await
            .into_iter()
            .flatten()
            .collect();
        if failures.is_empty() {
            return Ok(());
        }
        Err(DistributedError::Shard(format!(
            "failed to release sequence {sequence_id} on {} of {} shard(s): {}",
            failures.len(),
            self.shards.len(),
            failures.join("; ")
        )))
    }
}

#[cfg(test)]
mod timeout_tests {
    use super::forward_timeout;
    use std::time::Duration;

    /// A prefill is T single-token forwards of expert I/O; its bound scales,
    /// up to the ceiling that keeps a wedged shard detectable.
    #[test]
    fn the_forward_bound_scales_with_rows_up_to_the_ceiling() {
        let base = Duration::from_secs(120);
        let ceiling = Duration::from_secs(7200);
        assert_eq!(
            forward_timeout(base, 0, ceiling),
            base,
            "zero rows is treated as one"
        );
        assert_eq!(forward_timeout(base, 1, ceiling), base);
        assert_eq!(
            forward_timeout(base, 30, ceiling),
            Duration::from_secs(3600)
        );
        assert_eq!(
            forward_timeout(base, 60, ceiling),
            ceiling,
            "60 rows would be 7200 s; the ceiling binds"
        );
        assert_eq!(
            forward_timeout(base, 4096, ceiling),
            ceiling,
            "a 4096-token prompt does not get a 5-day bound"
        );
    }
}
