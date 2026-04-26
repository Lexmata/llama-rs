//! End-to-end integration test for the Council of Experts using mock
//! OpenAI-compatible HTTP agents.
//!
//! This test exercises the full HTTP fallback path — the council's
//! orchestrator talks to two expert "agents" and one synthesizer, each
//! served by an in-process axum router that emits hand-crafted OpenAI
//! SSE frames. No model loading, so it runs in the default
//! `cargo test` suite.
//!
//! A real GGUF-based e2e would go behind the `council-e2e` feature
//! with a tiny fixture model; that is deferred to v1.1.

#![cfg(feature = "council")]

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::response::sse::{Event, Sse};
use axum::routing::post;
use axum::Router;
use futures::stream::Stream;
use futures::StreamExt;
use llama_rs::council::agent::Agent;
use llama_rs::council::config::SamplingConfig;
use llama_rs::council::embedder::{Embedder, EmbedderError};
use llama_rs::council::event::CouncilEvent;
use llama_rs::council::http_agent::OpenAiHttpAgent;
use llama_rs::council::{Council, CouncilParams};
use tokio::sync::oneshot;

/// Returns an SSE handler that emits a single content chunk followed
/// by a finish and `[DONE]` terminator.
fn make_handler(body: &'static str)
    -> impl Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = Sse<BoxedEventStream>> + Send>>
       + Clone
       + Send
       + Sync
       + 'static
{
    move || {
        Box::pin(async move {
            let events: Vec<Result<Event, Infallible>> = vec![
                Ok(Event::default().data(format!(
                    r#"{{"choices":[{{"delta":{{"content":"{body}"}}}}]}}"#
                ))),
                Ok(Event::default().data(
                    r#"{"choices":[{"delta":{"content":""},"finish_reason":"stop"}]}"#,
                )),
                Ok(Event::default().data("[DONE]")),
            ];
            Sse::new(
                futures::stream::iter(events).boxed()
                    as std::pin::Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>>,
            )
        })
    }
}

type BoxedEventStream = std::pin::Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>>;

/// Integration-test embedder: returns a fixed vector every call so the
/// pairwise cosine is always 1.0 and convergence fires immediately.
struct AlwaysEmbedder;

impl Embedder for AlwaysEmbedder {
    fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedderError> {
        Ok(vec![1.0, 0.0, 0.0])
    }
    fn dimension(&self) -> usize {
        3
    }
}

async fn spawn_mock_openai(response_body: &'static str) -> (SocketAddr, oneshot::Sender<()>) {
    let handler = make_handler(response_body);
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || handler()),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await;
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    (addr, shutdown_tx)
}

fn params() -> CouncilParams {
    CouncilParams {
        min_rounds: 2,
        max_rounds: 3,
        convergence_threshold: 0.99,
        min_quorum: 1,
        system_prompt: None,
        sampling: SamplingConfig::default(),
    }
}

#[tokio::test]
async fn council_runs_two_round_debate_over_http_agents() {
    // Three distinct mock servers: two experts + one synthesizer.
    let (addr_a, sa) = spawn_mock_openai("alpha-answer").await;
    let (addr_b, sb) = spawn_mock_openai("beta-answer").await;
    let (addr_s, ss) = spawn_mock_openai("synthesized-final-answer").await;

    let expert_a: Arc<dyn Agent> = Arc::new(
        OpenAiHttpAgent::new(
            "A",
            "model-a",
            format!("http://{addr_a}"),
            5_000,
            None,
        )
        .unwrap(),
    );
    let expert_b: Arc<dyn Agent> = Arc::new(
        OpenAiHttpAgent::new(
            "B",
            "model-b",
            format!("http://{addr_b}"),
            5_000,
            None,
        )
        .unwrap(),
    );
    let synth: Arc<dyn Agent> = Arc::new(
        OpenAiHttpAgent::new(
            "S",
            "model-s",
            format!("http://{addr_s}"),
            5_000,
            None,
        )
        .unwrap(),
    );

    // AlwaysEmbedder forces convergence on the first eligible round.
    let embedder: Arc<dyn Embedder> = Arc::new(AlwaysEmbedder);

    let council = Council::new(vec![expert_a, expert_b], synth, embedder, params());

    let answer = council
        .deliberate("what is the answer?")
        .await
        .expect("deliberation should complete");

    assert_eq!(answer, "synthesized-final-answer");

    let _ = sa.send(());
    let _ = sb.send(());
    let _ = ss.send(());
}

#[tokio::test]
async fn council_emits_documented_event_types_in_order() {
    let (addr_a, sa) = spawn_mock_openai("alpha").await;
    let (addr_b, sb) = spawn_mock_openai("beta").await;
    let (addr_s, ss) = spawn_mock_openai("done").await;

    let expert_a: Arc<dyn Agent> = Arc::new(
        OpenAiHttpAgent::new("A", "ma", format!("http://{addr_a}"), 5_000, None).unwrap(),
    );
    let expert_b: Arc<dyn Agent> = Arc::new(
        OpenAiHttpAgent::new("B", "mb", format!("http://{addr_b}"), 5_000, None).unwrap(),
    );
    let synth: Arc<dyn Agent> = Arc::new(
        OpenAiHttpAgent::new("S", "ms", format!("http://{addr_s}"), 5_000, None).unwrap(),
    );
    let embedder: Arc<dyn Embedder> = Arc::new(AlwaysEmbedder);

    let council = Council::new(vec![expert_a, expert_b], synth, embedder, params());
    let mut stream = Box::pin(council.deliberate_stream("prompt"));
    let mut kinds: Vec<&'static str> = Vec::new();
    while let Some(ev) = stream.next().await {
        kinds.push(match ev {
            CouncilEvent::CouncilStarted { .. } => "council_started",
            CouncilEvent::RoundStarted { .. } => "round_started",
            CouncilEvent::ExpertStarted { .. } => "expert_started",
            CouncilEvent::ExpertToken { .. } => "expert_token",
            CouncilEvent::ExpertCompleted { .. } => "expert_completed",
            CouncilEvent::ExpertFailed { .. } => "expert_failed",
            CouncilEvent::RoundCompleted { .. } => "round_completed",
            CouncilEvent::ConvergenceCheck { .. } => "convergence_check",
            CouncilEvent::SynthesisStarted { .. } => "synthesis_started",
            CouncilEvent::FinalToken { .. } => "final_token",
            CouncilEvent::CouncilCompleted { .. } => "council_completed",
            CouncilEvent::CouncilFailed { .. } => "council_failed",
        });
    }
    // Invariants:
    assert_eq!(kinds.first(), Some(&"council_started"));
    assert_eq!(kinds.last(), Some(&"council_completed"));
    assert!(kinds.contains(&"convergence_check"));
    assert!(kinds.contains(&"final_token"));
    // Every round_started must be followed (not necessarily immediately)
    // by a round_completed; check that the counts match.
    let starts = kinds.iter().filter(|k| **k == "round_started").count();
    let ends = kinds.iter().filter(|k| **k == "round_completed").count();
    assert_eq!(starts, ends, "round_started/round_completed mismatch: {kinds:?}");

    let _ = sa.send(());
    let _ = sb.send(());
    let _ = ss.send(());
}
