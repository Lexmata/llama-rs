//! Pipeline executor for distributed inference
//!
//! Chains forward passes across ordered shard nodes, sending hidden states
//! through the pipeline from first shard to last.

use std::sync::atomic::{AtomicUsize, Ordering};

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
    /// Test/ops override for [`max_rows_per_message`]. `None` (production)
    /// derives the cap from the message size and wire width; a smaller value
    /// forces chunking so the chunked path can be exercised on a tiny fixture
    /// whose real cap is millions of rows, and lets an operator bound messages
    /// below the 256 MiB ceiling.
    max_rows_per_message_override: Option<usize>,
    /// Wire bytes reserved per row for the MLA/DSA `row_selections` that ride
    /// the same message. 0 for architectures (every non-MLA/DSA model,
    /// including `qwen4exp`) that carry none.
    selection_bytes_per_row: usize,
    /// Number of sub-chunks [`PipelineExecutor::forward_tokens`] has actually
    /// split a payload into, over the executor's lifetime. A payload that fits
    /// the row cap is one sub-chunk; an over-cap payload of `T` rows at a cap
    /// of `r` contributes `ceil(T / r)`. Test/ops observability: the over-cap
    /// integration tests are otherwise unable to prove the split happened,
    /// because a dropped `with_max_rows_per_message` override still produces
    /// matching logits through the single-pass path. Relaxed: it orders
    /// nothing, and its consumer reads it after the future has completed.
    sub_chunks: AtomicUsize,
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

/// The largest number of rows one forward message may carry.
///
/// The per-row cost is the widened element (its wire bytes) plus the token id
/// that travels with it plus `selection_bytes_per_row` — the wire bytes of the
/// per-row MLA/DSA selection that rides the same message, or 0 for a model
/// that carries none. The message must fit [`MAX_MESSAGE_BYTES`] in both
/// directions, and tonic applies the same cap each way. At least one row, so
/// a pathological width still forwards (and is caught by the shard's own
/// shape check) rather than looping forever.
pub fn max_rows_per_message(
    width: usize,
    element_bytes: usize,
    selection_bytes_per_row: usize,
) -> usize {
    let per_row = width
        .saturating_mul(element_bytes.max(1))
        .saturating_add(std::mem::size_of::<u32>())
        .saturating_add(selection_bytes_per_row);
    (super::MAX_MESSAGE_BYTES / per_row.max(1)).max(1)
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
            max_rows_per_message_override: None,
            selection_bytes_per_row: 0,
            sub_chunks: AtomicUsize::new(0),
        })
    }

    /// Reserve `bytes` per row for the MLA/DSA `row_selections` that ride the
    /// same forward message, so [`max_rows_per_message`] does not over-count
    /// the rows a selection-carrying model can send. The coordinator sets this
    /// from the model's indexer top-k; 0 (the default) is correct for every
    /// architecture without selections.
    pub fn with_selection_bytes_per_row(mut self, bytes: usize) -> Self {
        self.selection_bytes_per_row = bytes;
        self
    }

    /// Cap the rows in a single forward message, overriding the
    /// [`MAX_MESSAGE_BYTES`]-derived default.
    ///
    /// Production leaves this unset. A test sets it low to force the chunked
    /// path on a fixture too small to reach the real cap; an operator may set
    /// it to bound messages below the ceiling.
    pub fn with_max_rows_per_message(mut self, rows: usize) -> Self {
        self.max_rows_per_message_override = Some(rows.max(1));
        self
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

    /// How many sub-chunks [`Self::forward_tokens`] has split payloads into
    /// over this executor's lifetime.
    ///
    /// A payload that fits the row cap counts as one; an over-cap payload of
    /// `T` rows at a cap of `r` counts as `ceil(T / r)`. Production does not
    /// read this -- it is the observability hook that lets the over-cap
    /// integration tests prove the `with_max_rows_per_message` override
    /// actually forced a split, rather than a dropped override silently
    /// taking the single-pass path to the same logits.
    pub fn sub_chunk_count(&self) -> usize {
        self.sub_chunks.load(Ordering::Relaxed)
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
        self.forward_tokens(hidden, &[], position, sequence_id)
            .await
    }

    /// [`forward`](Self::forward) carrying the chunk's token ids alongside the
    /// hidden state.
    ///
    /// `qwen4exp`'s PLE layer hashes the preceding token n-gram and so needs
    /// the ids on the wire; every other architecture passes an empty `tokens`
    /// slice, which leaves the request byte-identical to the token-less
    /// version. When the payload would exceed [`MAX_MESSAGE_BYTES`], the
    /// chunk is split into sub-chunks and run through the pipeline in
    /// sequence, each at its own position, so a long prefill never builds a
    /// message the gRPC layer would reject.
    pub async fn forward_tokens(
        &self,
        hidden: &Tensor,
        tokens: &[u32],
        position: usize,
        sequence_id: u64,
    ) -> DistributedResult<Tensor> {
        if tokens.is_empty() || hidden.shape().last().copied().unwrap_or(0) == 0 {
            self.sub_chunks.fetch_add(1, Ordering::Relaxed);
            return self
                .forward_chunk(hidden, tokens, position, sequence_id)
                .await;
        }
        let rows = if hidden.ndim() == 2 {
            hidden.shape()[0]
        } else {
            1
        };
        if tokens.len() != rows {
            return Err(DistributedError::Shard(format!(
                "{} tokens for {rows} hidden row(s)",
                tokens.len()
            )));
        }
        let width = *hidden.shape().last().unwrap();
        let element_bytes = self.wire_dtype.element_bytes().max(1);
        let max_rows = self
            .max_rows_per_message_override
            .unwrap_or_else(|| {
                max_rows_per_message(width, element_bytes, self.selection_bytes_per_row)
            })
            .max(1);
        if rows <= max_rows {
            self.sub_chunks.fetch_add(1, Ordering::Relaxed);
            return self
                .forward_chunk(hidden, tokens, position, sequence_id)
                .await;
        }

        // Reassemble the WHOLE chunked output, not just the last sub-chunk:
        // the caller's shape contract is the full `[tokens.len(), width]`, and
        // returning a single sub-chunk's `[chunk_rows, width]` failed that
        // check with a confusing shape error (a long prompt on the real
        // checkpoint, and -- since `run_pipeline` always passes tokens -- on
        // any architecture whose prefill crosses the cap).
        //
        // Causality holds because the sub-chunks run in order at their own
        // absolute positions: each sub-chunk's rows attend over the KV every
        // earlier one wrote, so the reassembled per-row values equal an
        // uncapped single pass's. The over-cap integration test asserts that.
        let data = hidden
            .as_f32()
            .map_err(|e| DistributedError::TensorTransfer(format!("hidden readback: {e}")))?;
        let mut reassembled: Vec<f32> = Vec::with_capacity(data.len());
        for start in (0..rows).step_by(max_rows) {
            let end = (start + max_rows).min(rows);
            let chunk =
                Tensor::from_f32(&data[start * width..end * width], vec![end - start, width])
                    .map_err(|e| DistributedError::TensorTransfer(format!("sub-chunk: {e}")))?;
            self.sub_chunks.fetch_add(1, Ordering::Relaxed);
            let out = self
                .forward_chunk(&chunk, &tokens[start..end], position + start, sequence_id)
                .await?;
            if out.numel() != (end - start) * width {
                return Err(DistributedError::Shard(format!(
                    "sub-chunk {start}..{end} returned {} values for {} rows of width {width}",
                    out.numel(),
                    end - start
                )));
            }
            reassembled.extend_from_slice(out.as_f32().map_err(|e| {
                DistributedError::TensorTransfer(format!("sub-chunk readback: {e}"))
            })?);
        }
        Tensor::from_f32(&reassembled, vec![rows, width])
            .map_err(|e| DistributedError::TensorTransfer(format!("reassembled hidden: {e}")))
    }

    /// One pipeline pass for a chunk already known to fit the message cap.
    async fn forward_chunk(
        &self,
        hidden: &Tensor,
        tokens: &[u32],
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
                tokens: tokens.to_vec(),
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
mod message_size_tests {
    use super::max_rows_per_message;
    use crate::distributed::MAX_MESSAGE_BYTES;

    /// A `qwen4exp` stage boundary is `hc * n_embd` wide (10,240 f32 on the
    /// real checkpoint), so a long F32 prefill must chunk well before a whole
    /// prompt would exceed the 256 MiB cap. The number this returns is the
    /// reason a 6.4k-token prompt still forwards.
    #[test]
    fn a_widened_prefill_chunks_under_the_message_cap() {
        let width = 10_240; // hc(10) * n_embd(1024) on the real checkpoint
        let rows = max_rows_per_message(width, 4, 0);
        // 256 MiB / (10240*4 + 4) == 6552.
        assert_eq!(rows, 6_552);
        assert!(
            rows * (width * 4 + 4) <= MAX_MESSAGE_BYTES,
            "one full chunk must fit the cap"
        );
    }

    /// `bf16` halves the element and so roughly doubles the rows per message
    /// -- the lever the plan names for a widened F32 prefill.
    #[test]
    fn bf16_carries_twice_the_rows_of_f32() {
        let width = 10_240;
        assert_eq!(
            max_rows_per_message(width, 2, 0),
            2 * max_rows_per_message(width, 4, 0)
        );
    }

    /// A narrow model (`hidden_size`, no widening) gets the historical
    /// behaviour in one message: 6144 f32/token is ~1.1 MiB/row, so a 64k
    /// context is still many chunks -- the cap is not vacuous.
    #[test]
    fn an_unwidened_model_chunks_too() {
        let rows = max_rows_per_message(6_144, 4, 0);
        assert_eq!(rows, 10_920);
        assert!(rows > 6_552, "a narrower row carries more of them");
    }

    /// A row wider than the whole message must not make the divisor zero and
    /// hang the chunk loop; it yields one row, and the shard's shape check
    /// then reports the real problem.
    #[test]
    fn an_over_wide_row_yields_one_row_not_a_zero_divisor() {
        assert_eq!(max_rows_per_message(MAX_MESSAGE_BYTES, 8, 0), 1);
        assert_eq!(max_rows_per_message(usize::MAX, 4, 0), 1);
    }

    /// A per-row `row_selections` budget is counted, so an MLA/DSA model chunks
    /// earlier than the hidden-state payload alone would require. Without this
    /// the cap would let a selection-carrying message grow past the wire limit.
    #[test]
    fn row_selections_shrink_the_row_cap() {
        let width = 10_240;
        let without = max_rows_per_message(width, 4, 0);
        let with = max_rows_per_message(width, 4, 512 * std::mem::size_of::<u32>());
        assert!(
            with < without,
            "a 2 KiB/row selection budget must reduce the cap ({with} vs {without})"
        );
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
