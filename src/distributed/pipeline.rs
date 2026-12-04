//! Pipeline executor for distributed inference
//!
//! Chains forward passes across ordered shard nodes, sending hidden states
//! through the pipeline from first shard to last.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::tensor::Tensor;

use super::proto::{ForwardRequest, ResetRequest};
use super::tensor_transfer::{
    WireDtype, hidden_from_proto_owned, hidden_values_to_proto, selections_from_proto,
    selections_to_proto,
};
use super::{DistributedError, DistributedResult};

/// A connected shard client with metadata.
pub struct ShardConnection {
    /// gRPC client for this shard
    pub client: super::shard_auth::ShardClient,
    /// Human-readable shard name
    pub name: String,
    /// Layer range this shard handles
    pub layer_start: usize,
    pub layer_end: usize,
    /// The shard process this stage was loaded into (its `Health` instance
    /// id; empty when unknown, e.g. an older shard). A health monitor seeded
    /// with it (see [`super::fault::HealthMonitor::with_loaded_instances`])
    /// sees a restart even before its first check.
    pub instance_id: String,
}

/// Each pipeline stage's client and the process it reaches, swappable (see
/// [`PipelineExecutor::client_slots`]): the one current record of a stage's
/// connection -- [`ShardConnection`] only seeds it.
pub(crate) type ClientSlots = std::sync::Arc<Vec<std::sync::RwLock<StageClient>>>;

/// A pipeline stage's name and layer range (its connection: [`ClientSlots`]).
struct Stage {
    name: String,
    layer_start: usize,
    layer_end: usize,
}

/// A stage's current connection (see [`ClientSlots`]).
pub(crate) struct StageClient {
    pub(crate) client: super::shard_auth::ShardClient,
    pub(crate) instance_id: String,
}

/// Executes the distributed forward pass pipeline by chaining
/// hidden state transfers through an ordered sequence of shards.
pub struct PipelineExecutor {
    /// Ordered stages (first processes the earliest layers): what each is
    /// called and serves. Its connection lives in `clients` only.
    shards: Vec<Stage>,
    /// Each stage's client, as used by every call: shared with fault
    /// recovery, which swaps in the connection to a reloaded shard (see
    /// [`Self::client_slots`]).
    clients: ClientSlots,
    /// Fault recovery is on (`[fault_tolerance]`): a stage that lost its
    /// layers is being set up again, so errors say "retry", not "restart".
    auto_recovery: std::sync::atomic::AtomicBool,
    /// A reply at another precision was reported (once).
    precision_warned: std::sync::atomic::AtomicBool,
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

/// The row count of a stage's reply, validated against the `rows` it was
/// sent. A stage must hand on every row; a final stage asked for its last
/// row (`trim`) answers one -- or all of them, if it predates
/// `ForwardRequest.last_row_only`.
fn reply_row_count(shape: &[u64], rows: usize, trim: bool, width: usize) -> Result<usize, String> {
    let (reply_rows, reply_width) = match shape {
        [w] => (1, *w),
        [t, w] => (*t as usize, *w),
        other => return Err(format!("returned a hidden state of shape {other:?}")),
    };
    if reply_width != width as u64 {
        return Err(format!(
            "returned rows of width {reply_width}, expected {width}"
        ));
    }
    if reply_rows == rows || (trim && reply_rows == 1) {
        Ok(reply_rows)
    } else {
        Err(format!("returned {reply_rows} row(s) for {rows}"))
    }
}

/// Check a reply's dtype and byte length against its shape before it is
/// forwarded untouched, so a malformed payload is blamed on the shard that
/// sent it rather than rejected one hop later by the next.
fn check_payload(t: &super::proto::TensorData, expected: WireDtype) -> Result<(), String> {
    let wire =
        super::tensor_transfer::check_hidden_payload(t).map_err(|e| format!("returned {e}"))?;
    // The cluster agreed one wire precision: a reply at another one (an
    // older build, a misconfigured shard) would silently change the next
    // hop's bandwidth and numerics.
    if wire != expected {
        return Err(format!(
            "replied at {wire:?}, but this cluster's wire precision is {expected:?}"
        ));
    }
    Ok(())
}

/// The last `[width]` row of a final reply: the reply itself when the stage
/// already trimmed it, the tail of a `[T, width]` reply otherwise.
fn last_row_of(out: Tensor, width: usize) -> DistributedResult<Tensor> {
    let err = |e: String| DistributedError::TensorTransfer(format!("last row: {e}"));
    if out.numel() == width {
        if out.shape() == [width] {
            return Ok(out);
        }
        return out.reshape(vec![width]).map_err(|e| err(e.to_string()));
    }
    let all = out.as_f32().map_err(|e| err(e.to_string()))?;
    if width == 0 || all.len() < width || all.len() % width != 0 {
        return Err(err(format!(
            "{} values are not whole rows of width {width}",
            all.len()
        )));
    }
    Tensor::from_f32(&all[all.len() - width..], vec![width]).map_err(|e| err(e.to_string()))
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
        let clients = std::sync::Arc::new(
            shards
                .iter()
                .map(|s| {
                    std::sync::RwLock::new(StageClient {
                        client: s.client.clone(),
                        instance_id: s.instance_id.clone(),
                    })
                })
                .collect::<Vec<_>>(),
        );
        // The connection moves to `clients`; the stage keeps its name and
        // range (no second, staling copy of the client after a recovery).
        let shards = shards
            .into_iter()
            .map(|s| Stage {
                name: s.name,
                layer_start: s.layer_start,
                layer_end: s.layer_end,
            })
            .collect();
        Ok(Self {
            shards,
            clients,
            auto_recovery: std::sync::atomic::AtomicBool::new(false),
            precision_warned: std::sync::atomic::AtomicBool::new(false),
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

    /// Stage `stage`'s current client (a cheap clone: one connection).
    fn client(&self, stage: usize) -> super::shard_auth::ShardClient {
        super::read_lock(&self.clients[stage]).client.clone()
    }

    /// Fault recovery is on: errors for a stage that lost its layers say a
    /// reload is under way.
    pub(crate) fn set_auto_recovery(&self, on: bool) {
        self.auto_recovery.store(on, Ordering::Relaxed);
    }

    /// The stages' client slots, for fault recovery to swap a reloaded
    /// shard's connection (and its process id) in (in pipeline order).
    pub(crate) fn client_slots(&self) -> ClientSlots {
        std::sync::Arc::clone(&self.clients)
    }

    /// Each stage's `(name, instance id)`: the shard processes holding the
    /// layers NOW -- a stage fault recovery reloaded reports its new process
    /// (an id is empty when the shard reported none).
    pub fn shard_instance_ids(&self) -> Vec<(String, String)> {
        self.shards
            .iter()
            .zip(self.clients.iter())
            .map(|(s, slot)| {
                let id = super::read_lock(slot).instance_id.clone();
                (s.name.clone(), id)
            })
            .collect()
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
    ///
    /// Returns every row (`[T, width]`, or `[width]` for a one-row input).
    pub async fn forward_tokens(
        &self,
        hidden: &Tensor,
        tokens: &[u32],
        position: usize,
        sequence_id: u64,
    ) -> DistributedResult<Tensor> {
        let out = self
            .run(hidden, tokens, position, sequence_id, false)
            .await?;
        // A one-row input gets a one-row `[width]` back, whatever shape the
        // final stage replied in (`[1, width]` is the same row).
        if hidden.ndim() == 1 && out.ndim() == 2 && out.shape()[0] == 1 {
            let width = out.shape()[1];
            return out
                .reshape(vec![width])
                .map_err(|e| DistributedError::TensorTransfer(e.to_string()));
        }
        Ok(out)
    }

    /// [`forward_tokens`](Self::forward_tokens) returning only the LAST row's
    /// output, `[width]` -- all a next-token step reads.
    ///
    /// Every stage still runs all T rows (later rows attend over earlier
    /// ones, and every row's KV must land), and intermediate stages still
    /// hand all T rows on. Only the final stage is asked for its last row,
    /// so the last hop of a T-row prefill carries one row instead of T, and
    /// an over-cap prefill no longer reassembles the whole output just to
    /// keep one row of it.
    pub async fn forward_last_row(
        &self,
        hidden: &Tensor,
        tokens: &[u32],
        position: usize,
        sequence_id: u64,
    ) -> DistributedResult<Tensor> {
        self.run(hidden, tokens, position, sequence_id, true).await
    }

    async fn run(
        &self,
        hidden: &Tensor,
        tokens: &[u32],
        position: usize,
        sequence_id: u64,
        last_row_only: bool,
    ) -> DistributedResult<Tensor> {
        // Higher rank: one sequence (every leading dimension 1, e.g.
        // `[1, T, width]`) is sent as its `[T, width]` rows -- a metadata
        // reshape -- and comes back in the caller's shape; several sequences
        // in one tensor are not a pipeline request (a stage runs ONE
        // sequence's rows), and are refused rather than mixed.
        if hidden.ndim() > 2 {
            let shape = hidden.shape().to_vec();
            let (lead, rows_and_width) = shape.split_at(shape.len() - 2);
            if lead.iter().product::<usize>() != 1 {
                return Err(DistributedError::TensorTransfer(format!(
                    "a hidden state of shape {shape:?} holds several sequences; the pipeline \
                     runs one sequence at a time -- send it as [T, width]"
                )));
            }
            let flat = hidden
                .reshape(rows_and_width.to_vec())
                .map_err(|e| DistributedError::TensorTransfer(format!("hidden state: {e}")))?;
            let out =
                Box::pin(self.run(&flat, tokens, position, sequence_id, last_row_only)).await?;
            // In the caller's shape: its leading dimensions, then its rows
            // and width -- whatever shape the final stage replied in (one
            // row comes back as `[width]` too). A last row is `[width]`.
            if last_row_only {
                return Ok(out);
            }
            let mut restored = lead.to_vec();
            restored.extend_from_slice(rows_and_width);
            return out
                .reshape(restored)
                .map_err(|e| DistributedError::TensorTransfer(format!("reply: {e}")));
        }
        let rows = if hidden.ndim() == 2 {
            hidden.shape()[0]
        } else {
            1
        };
        let width = hidden.shape().last().copied().unwrap_or(0);
        // The one dtype policy for every path: f32 as is; an f16/bf16 hidden
        // state widened once (through the shared decoder) and sent at the
        // cluster's wire precision like any other, so every hop's request
        // and reply share one dtype; anything else is the caller's error,
        // said here rather than one hop later.
        let widened;
        let data: &[f32] = match hidden.as_f32() {
            Ok(data) => data,
            Err(_)
                if matches!(
                    hidden.dtype(),
                    crate::tensor::DType::F16 | crate::tensor::DType::BF16
                ) =>
            {
                // `data()` is storage order: only a contiguous view is the
                // logical order the shard expects.
                if !hidden.is_contiguous() {
                    return Err(DistributedError::TensorTransfer(
                        "a strided (non-contiguous) f16/bf16 hidden state cannot be sent; \
                         make it contiguous first"
                            .into(),
                    ));
                }
                widened = super::tensor_transfer::widen_half(
                    hidden.data(),
                    hidden.dtype(),
                    cfg!(target_endian = "little"),
                )?;
                &widened
            }
            Err(e) => {
                return Err(DistributedError::TensorTransfer(format!(
                    "a hidden state must be f32, f16 or bf16 to send to a shard: {e}"
                )));
            }
        };
        // Token ids travel only for qwen4exp (empty otherwise); the message
        // cap below applies either way. Checked first, on every path.
        if !tokens.is_empty() && tokens.len() != rows {
            return Err(DistributedError::Shard(format!(
                "{} tokens for {rows} hidden row(s)",
                tokens.len()
            )));
        }
        if width == 0 {
            // One chunk, as given.
            self.sub_chunks.fetch_add(1, Ordering::Relaxed);
            return self
                .forward_chunk(
                    data,
                    hidden.shape(),
                    tokens,
                    position,
                    sequence_id,
                    last_row_only,
                )
                .await;
        }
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
                .forward_chunk(
                    data,
                    hidden.shape(),
                    tokens,
                    position,
                    sequence_id,
                    last_row_only,
                )
                .await;
        }

        // Causality holds because the sub-chunks run in order at their own
        // absolute positions: each sub-chunk's rows attend over the KV every
        // earlier one wrote, so the per-row values equal an uncapped single
        // pass's. The over-cap integration test asserts that.
        //
        // With `last_row_only` every sub-chunk asks its final stage for one
        // row and only the last sub-chunk's is kept; otherwise the WHOLE
        // output is reassembled, because the caller's shape contract is the
        // full `[tokens.len(), width]`.
        let mut reassembled: Vec<f32> =
            Vec::with_capacity(if last_row_only { 0 } else { data.len() });
        let mut last = None;
        for start in (0..rows).step_by(max_rows) {
            let end = (start + max_rows).min(rows);
            self.sub_chunks.fetch_add(1, Ordering::Relaxed);
            let out = self
                .forward_chunk(
                    &data[start * width..end * width],
                    &[end - start, width],
                    if tokens.is_empty() {
                        &[]
                    } else {
                        &tokens[start..end]
                    },
                    position + start,
                    sequence_id,
                    last_row_only,
                )
                .await?;
            if last_row_only {
                last = Some(out);
                continue;
            }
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
        if let Some(out) = last {
            return Ok(out);
        }
        Tensor::from_f32(&reassembled, vec![rows, width])
            .map_err(|e| DistributedError::TensorTransfer(format!("reassembled hidden: {e}")))
    }

    /// One pipeline pass for a chunk already known to fit the message cap.
    ///
    /// The chunk is encoded once, from the caller's buffer; every later hop
    /// forwards the previous stage's reply payload untouched (a shard replies
    /// at the same negotiated wire precision it accepts), so a stage boundary
    /// costs the coordinator no decode/re-encode -- only the final reply is
    /// decoded, and an F32 one without a copy.
    async fn forward_chunk(
        &self,
        values: &[f32],
        shape: &[usize],
        tokens: &[u32],
        position: usize,
        sequence_id: u64,
        last_row_only: bool,
    ) -> DistributedResult<Tensor> {
        let payload = hidden_values_to_proto(values, shape, self.wire_dtype)?;
        self.forward_payload(payload, shape, tokens, position, sequence_id, last_row_only)
            .await
    }

    /// [`Self::forward_chunk`] for an already-encoded hidden state of `shape`.
    async fn forward_payload(
        &self,
        mut payload: super::proto::TensorData,
        shape: &[usize],
        tokens: &[u32],
        position: usize,
        sequence_id: u64,
        last_row_only: bool,
    ) -> DistributedResult<Tensor> {
        // The payload is one row ([width]) for decode or T rows ([T, width])
        // for a prefill. Every stage processes all T rows and hands all T
        // outputs on; with `last_row_only` the final stage returns just the
        // last.
        let rows = if shape.len() == 2 { shape[0] } else { 1 };
        let width = shape.last().copied().unwrap_or(0);
        // Fresh per call: a DSA selection is only meaningful at the position
        // it was computed at. One per row, handed from stage to stage.
        let mut carried: Vec<Option<Vec<u32>>> = vec![None; rows];
        let last_stage = self.shards.len().saturating_sub(1);
        // The chunk's token ids (qwen4exp's PLE hash input; the model passes
        // none for every other architecture, so this is free there): copied
        // once, cloned for each stage but the last, which takes it.
        // (An empty Vec allocates nothing.)
        let mut tokens = Some(tokens.to_vec());

        for (stage, shard) in self.shards.iter().enumerate() {
            let trim = last_row_only && stage == last_stage;
            // tonic channels are cheap to clone and multiplex one connection.
            let mut client = self.client(stage);
            let request = ForwardRequest {
                hidden_state: Some(payload),
                position: position as u32,
                seq_len: (position + rows) as u32,
                sequence_id,
                row_selections: selections_to_proto(&carried),
                // (One copy per stage but the last, which takes them: the
                // message owns its fields, and only a qwen4exp chunk carries
                // any -- a chunk's ids, small beside its hidden states.)
                tokens: if stage == last_stage {
                    tokens.take().unwrap_or_default()
                } else {
                    tokens.clone().unwrap_or_default()
                },
                last_row_only: trim,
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
                        let stage = format!(
                            "shard '{}' (layers {}..{})",
                            shard.name, shard.layer_start, shard.layer_end
                        );
                        match super::shard_auth::session_error(&status) {
                            // A genuine token outside its window: the clocks
                            // drifted, the shard did not restart.
                            Some(super::shard_auth::SessionError::Stale) => {
                                DistributedError::Shard(super::shard_auth::clock_drift_message(
                                    &stage,
                                    status.message(),
                                ))
                            }
                            // Its session is for a previous run (the shard
                            // restarted and lost the layers this pipeline
                            // loaded), or the shard now holds another secret.
                            Some(super::shard_auth::SessionError::Invalid)
                                if self.auto_recovery.load(Ordering::Relaxed) =>
                            {
                                DistributedError::Shard(format!(
                                    "{stage} restarted and lost its layers; fault recovery is \
                                     setting it up again -- retry shortly ({})",
                                    status.message()
                                ))
                            }
                            Some(super::shard_auth::SessionError::Invalid) => {
                                DistributedError::Shard(format!(
                                    "{stage} no longer accepts this root's session: it \
                                     restarted since setup and lost its layers (restart the root \
                                     to re-form the cluster), or it now holds a different \
                                     cluster secret ({})",
                                    status.message()
                                ))
                            }
                            // A joined shard that no longer belongs to this
                            // root (it let it go, or joined another).
                            None if status.code() == tonic::Code::PermissionDenied => {
                                let remedy = if self.auto_recovery.load(Ordering::Relaxed) {
                                    "the health monitor reports it, and fault recovery sets the \
                                     stage up again once it re-joins this root"
                                } else {
                                    "make sure it can reach this root's Join port so it \
                                     re-joins, or restart the root to re-form the cluster"
                                };
                                DistributedError::Shard(format!(
                                    "{stage} no longer accepts this root's calls ({}); {remedy}",
                                    status.message()
                                ))
                            }
                            None => DistributedError::Shard(format!(
                                "forward failed on {stage} for sequence {sequence_id} at \
                                 position {position}: {status}"
                            )),
                        }
                    }
                })?
                .into_inner();

            if !response.success {
                return Err(DistributedError::Shard(format!(
                    "shard '{}' returned error: {}",
                    shard.name, response.error
                )));
            }

            let mut output_proto = response.hidden_state.ok_or_else(|| {
                DistributedError::Shard(format!(
                    "shard '{}' returned empty hidden state",
                    shard.name
                ))
            })?;
            // A reply at another wire precision than the cluster's (a shard
            // that kept an older precision): converted, with one warning,
            // rather than failing every forward.
            // Only a reply at HIGHER precision (f32 on a half-precision
            // cluster) is converted: narrowing it is what the cluster's own
            // encoding would do. A narrower or different half precision has
            // already lost information, so `check_payload` refuses it below.
            // (The FINAL stage's reply goes nowhere but the coordinator's own
            // decode, which reads f32 as is: no round trip through the wire
            // precision for it.)
            let final_f32 = stage == last_stage
                && WireDtype::from_u32(output_proto.dtype).is_ok_and(|w| w == WireDtype::F32);
            if let Ok(wire) = WireDtype::from_u32(output_proto.dtype)
                && wire != self.wire_dtype
                && wire == WireDtype::F32
                && !final_f32
            {
                if !self.precision_warned.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        "shard '{}' replies at {wire:?}, not this cluster's {:?}; converting \
                         (each converted reply costs a decode and an encode)",
                        shard.name,
                        self.wire_dtype
                    );
                }
                let decoded = super::tensor_transfer::hidden_from_proto(&output_proto)
                    .map_err(|e| DistributedError::Shard(format!("shard '{}' {e}", shard.name)))?;
                output_proto =
                    super::tensor_transfer::tensor_to_proto_as(&decoded, self.wire_dtype)?;
            }

            // Check the reply's rows before it travels on: a stage that
            // dropped or added rows would otherwise surface one hop later as
            // a confusing shape error on a different machine. A trimmed
            // final stage answers one row -- or all of them, if it predates
            // `last_row_only`.
            let reply_rows = reply_row_count(&output_proto.shape, rows, trim, width)
                .and_then(|n| {
                    let expected = if final_f32 {
                        WireDtype::F32
                    } else {
                        self.wire_dtype
                    };
                    check_payload(&output_proto, expected).map(|()| n)
                })
                .map_err(|e| DistributedError::Shard(format!("shard '{}' {e}", shard.name)))?;
            if response.row_selections.len() != reply_rows {
                return Err(DistributedError::Shard(format!(
                    "shard '{}' returned {} row selections for {reply_rows} row(s)",
                    shard.name,
                    response.row_selections.len()
                )));
            }
            carried = selections_from_proto(response.row_selections);
            payload = output_proto;
        }

        let out = hidden_from_proto_owned(payload)?;
        if last_row_only {
            last_row_of(out, width)
        } else {
            Ok(out)
        }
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
        let releases = self.shards.iter().enumerate().map(|(stage, shard)| {
            let mut request = tonic::Request::new(ResetRequest { sequence_id });
            request.set_timeout(self.row_timeout);
            let mut client = self.client(stage);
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

#[cfg(test)]
mod last_row_tests {
    use super::{check_payload, last_row_of, reply_row_count};
    use crate::distributed::tensor_transfer::WireDtype;
    use crate::tensor::Tensor;

    #[test]
    fn a_reply_payload_must_match_its_shape_and_dtype() {
        let t = |shape: Vec<u64>, wire: WireDtype, bytes: usize| {
            crate::distributed::proto::TensorData {
                shape,
                dtype: wire.to_u32(),
                data: vec![0; bytes],
                name: String::new(),
            }
        };
        let f32w = WireDtype::F32;
        assert!(check_payload(&t(vec![2, 3], f32w, 24), f32w).is_ok());
        assert!(check_payload(&t(vec![2, 3], WireDtype::Bf16, 12), WireDtype::Bf16).is_ok());
        assert!(check_payload(&t(vec![2, 3], WireDtype::F16, 24), WireDtype::F16).is_err());
        assert!(check_payload(&t(vec![u64::MAX, 3], f32w, 0), f32w).is_err());
        let mut q = t(vec![4], f32w, 16);
        q.dtype = 9999;
        assert!(check_payload(&q, f32w).is_err());
        // A well-formed reply at another precision than the cluster's.
        let e = check_payload(&t(vec![2, 3], f32w, 24), WireDtype::Bf16).unwrap_err();
        assert!(e.contains("wire precision"), "{e}");
        assert!(check_payload(&t(vec![2, 3], WireDtype::Bf16, 12), f32w).is_err());
    }

    #[test]
    fn replies_keep_every_row_except_a_trimmed_final_stage() {
        // Intermediate stage: all rows, nothing else.
        assert_eq!(reply_row_count(&[3, 8], 3, false, 8), Ok(3));
        assert!(reply_row_count(&[1, 8], 3, false, 8).is_err());
        assert!(reply_row_count(&[8], 3, false, 8).is_err());
        // Trimmed final stage: one row, or every row from an older shard.
        assert_eq!(reply_row_count(&[8], 3, true, 8), Ok(1));
        assert_eq!(reply_row_count(&[1, 8], 3, true, 8), Ok(1));
        assert_eq!(reply_row_count(&[3, 8], 3, true, 8), Ok(3));
        assert!(reply_row_count(&[2, 8], 3, true, 8).is_err());
        assert!(reply_row_count(&[1, 2, 8], 3, true, 8).is_err());
        // Decode: one row either way.
        assert_eq!(reply_row_count(&[8], 1, false, 8), Ok(1));
        // A stage that changed the width is caught here, not one hop later.
        assert!(reply_row_count(&[3, 7], 3, false, 8).is_err());
        assert!(reply_row_count(&[7], 3, true, 8).is_err());
    }

    #[test]
    fn the_last_row_comes_from_a_trimmed_or_a_full_reply() {
        let full = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).unwrap();
        let last = last_row_of(full, 2).unwrap();
        assert_eq!(last.shape(), &[2]);
        assert_eq!(last.as_f32().unwrap(), &[5.0, 6.0]);

        let trimmed = Tensor::from_f32(&[5.0, 6.0], vec![2]).unwrap();
        assert_eq!(
            last_row_of(trimmed, 2).unwrap().as_f32().unwrap(),
            &[5.0, 6.0]
        );

        let one_row_2d = Tensor::from_f32(&[5.0, 6.0], vec![1, 2]).unwrap();
        let r = last_row_of(one_row_2d, 2).unwrap();
        assert_eq!(r.shape(), &[2]);

        let ragged = Tensor::from_f32(&[1.0, 2.0, 3.0], vec![3]).unwrap();
        assert!(last_row_of(ragged, 2).is_err());
    }
}
