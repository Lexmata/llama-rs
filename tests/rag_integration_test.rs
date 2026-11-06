//! Integration tests for RAG/pgvector functionality.
//!
//! These tests require a running PostgreSQL instance with pgvector extension.
//! Set the `RAG_TEST_DATABASE_URL` environment variable to the connection string.
//!
//! Example:
//!   RAG_TEST_DATABASE_URL="postgres://postgres:testpass@localhost:5434/llama_rag_test" \
//!     cargo test --features rag --test rag_integration_test -- --test-threads=1
//!
//! The tests use unique table names and clean up after themselves.

#![cfg(feature = "rag")]

use llama_rs::rag::{
    DistanceMetric, IndexState, MetadataFilter, NewDocument, RagConfig, RagContextBuilder,
    RagStore, SearchType,
};
use serde_json::json;

/// Connection string for the test database.
/// Falls back to a local pgvector Docker container if not set.
/// `RAG_TEST_DATABASE_URL`, or `TEST_DATABASE_URL` (the name AGENTS.md's
/// setup uses).
fn test_db_url() -> String {
    std::env::var("RAG_TEST_DATABASE_URL")
        .or_else(|_| std::env::var("TEST_DATABASE_URL"))
        .unwrap_or_else(|_| {
            "postgres://postgres:testpass@localhost:5434/llama_rag_test".to_string()
        })
}

/// Dimension used for test embeddings.
const DIM: usize = 8;

/// Create a RagConfig pointing at the test database with a unique table name.
fn test_config(table_name: &str) -> RagConfig {
    RagConfig::new(test_db_url())
        .with_table(table_name)
        .with_dim(DIM)
        .with_min_similarity(-1.0) // accept all results in tests
        .with_max_results(100)
}

/// Create a hybrid-search RagConfig with a unique table name.
fn test_config_hybrid(table_name: &str) -> RagConfig {
    let mut config = test_config(table_name);
    config.search.search_type = SearchType::Hybrid;
    config
}

/// Create a config with a specific distance metric.
fn test_config_metric(table_name: &str, metric: DistanceMetric) -> RagConfig {
    test_config(table_name).with_distance_metric(metric)
}

/// Generate a simple normalized embedding vector.
/// `seed` controls direction — different seeds yield different vectors.
fn make_embedding(seed: u32) -> Vec<f32> {
    let raw: Vec<f32> = (0..DIM)
        .map(|i| ((seed as f32 + 1.0) * (i as f32 + 1.0)).sin())
        .collect();
    let norm: f32 = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
    raw.iter().map(|x| x / norm).collect()
}

/// Helper to create a NewDocument with a given seed and content.
fn make_doc(content: &str, seed: u32, metadata: Option<serde_json::Value>) -> NewDocument {
    NewDocument {
        content: content.to_string(),
        embedding: make_embedding(seed),
        metadata,
    }
}

/// Held by every test that changes a database-wide setting (`ALTER
/// DATABASE ... SET`): two at once would race on the same settings row,
/// and one would see the other's setting.
static DATABASE_SETTINGS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Allow (`true`, the default) or steer away from (`false`) sequential
/// scans for new connections to the test database.
async fn set_database_seqscan(allowed: bool) {
    let (client, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect for settings");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let db: String = client
        .query_one("SELECT current_database()", &[])
        .await
        .expect("current_database")
        .get(0);
    let sql = if allowed {
        format!("ALTER DATABASE \"{db}\" RESET enable_seqscan")
    } else {
        format!("ALTER DATABASE \"{db}\" SET enable_seqscan = off")
    };
    client.execute(&sql, &[]).await.expect("alter database");
}

/// Drop a table if it exists — cleanup helper.
async fn drop_table(store: &RagStore, table_name: &str) {
    // We access the underlying pool through a raw query via the store's own
    // methods. Since RagStore doesn't expose raw queries, we just clear the
    // table. But we also want to DROP on setup — so we create a temporary
    // direct connection.
    let url = test_db_url();
    let (client, connection) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .expect("failed to connect for cleanup");
    tokio::spawn(async move {
        if let Err(e) = connection.await {
            eprintln!("cleanup connection error: {}", e);
        }
    });
    let _ = client
        .execute(&format!("DROP TABLE IF EXISTS {} CASCADE", table_name), &[])
        .await;
    // suppress unused variable warning
    let _ = store;
}

/// Drop a table via a direct connection (no store needed).
async fn drop_table_direct(table_name: &str) {
    let url = test_db_url();
    let (client, connection) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .expect("failed to connect for cleanup");
    tokio::spawn(async move {
        if let Err(e) = connection.await {
            eprintln!("cleanup connection error: {}", e);
        }
    });
    let _ = client
        .execute(&format!("DROP TABLE IF EXISTS {} CASCADE", table_name), &[])
        .await;
}

// =============================================================================
// Connection and Health Check
// =============================================================================

#[tokio::test]
async fn test_connect_and_health_check() {
    let config = test_config("test_health");
    let store = RagStore::connect(config).await.expect("connect failed");
    store.health_check().await.expect("health check failed");
}

#[tokio::test]
async fn test_connect_bad_url() {
    let config = RagConfig::new("postgres://nobody:badpass@localhost:19999/nonexistent")
        .with_table("bad_test")
        .with_dim(DIM);
    let result = RagStore::connect(config).await;
    assert!(result.is_err(), "expected connection to fail");
}

// =============================================================================
// Table Creation
// =============================================================================

#[tokio::test]
async fn test_create_table_hnsw() {
    let table = "test_create_hnsw";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Verify table exists by inserting a document
    let id = store
        .insert(make_doc("hello", 1, None))
        .await
        .expect("insert");
    assert!(id > 0);

    // Cleanup
    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_create_table_hybrid() {
    let table = "test_create_hybrid";
    drop_table_direct(table).await;

    let config = test_config_hybrid(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Verify the tsvector column exists by inserting and doing keyword search
    let id = store
        .insert(make_doc("PostgreSQL is a relational database", 1, None))
        .await
        .expect("insert");
    assert!(id > 0);

    let keyword_results = store.search_keyword("relational database", 10, None).await;
    assert!(
        keyword_results.is_ok(),
        "keyword search should work on hybrid table"
    );

    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_create_table_no_index() {
    let table = "test_create_noindex";
    drop_table_direct(table).await;

    let mut config = test_config(table);
    config.embeddings.index_type = "none".to_string();
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    let id = store
        .insert(make_doc("no index test", 1, None))
        .await
        .expect("insert");
    assert!(id > 0);

    drop_table(&store, table).await;
}

// =============================================================================
// Insert, Get, Delete
// =============================================================================

#[tokio::test]
async fn test_insert_get_delete() {
    let table = "test_insert_get_delete";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Insert
    let metadata = json!({"source": "test.txt", "page": 1});
    let id = store
        .insert(make_doc("The quick brown fox", 42, Some(metadata.clone())))
        .await
        .expect("insert");
    assert!(id > 0);

    // Get
    let doc = store.get(id).await.expect("get").expect("doc should exist");
    assert_eq!(doc.id, id);
    assert_eq!(doc.content, "The quick brown fox");
    assert_eq!(doc.metadata.unwrap()["source"], "test.txt");

    // Count
    let count = store.count().await.expect("count");
    assert_eq!(count, 1);

    // Delete
    let deleted = store.delete(id).await.expect("delete");
    assert!(deleted);

    // Verify deleted
    let gone = store.get(id).await.expect("get after delete");
    assert!(gone.is_none());

    let count = store.count().await.expect("count after delete");
    assert_eq!(count, 0);

    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_insert_dimension_mismatch() {
    let table = "test_dim_mismatch";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    let bad_doc = NewDocument {
        content: "wrong dim".to_string(),
        embedding: vec![1.0, 2.0, 3.0], // 3 != DIM (8)
        metadata: None,
    };
    let result = store.insert(bad_doc).await;
    assert!(result.is_err(), "should reject wrong dimension");

    drop_table(&store, table).await;
}

// =============================================================================
// Upsert
// =============================================================================

#[tokio::test]
async fn test_upsert_insert_and_update() {
    let table = "test_upsert";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Upsert without ID → insert
    let id = store
        .upsert(None, make_doc("original content", 1, Some(json!({"v": 1}))))
        .await
        .expect("upsert insert");
    assert!(id > 0);

    let doc = store.get(id).await.expect("get").unwrap();
    assert_eq!(doc.content, "original content");

    // Upsert with existing ID → update
    let same_id = store
        .upsert(
            Some(id),
            make_doc("updated content", 2, Some(json!({"v": 2}))),
        )
        .await
        .expect("upsert update");
    assert_eq!(same_id, id);

    let updated = store.get(id).await.expect("get updated").unwrap();
    assert_eq!(updated.content, "updated content");
    assert_eq!(updated.metadata.unwrap()["v"], 2);

    // Count should still be 1
    assert_eq!(store.count().await.expect("count"), 1);

    drop_table(&store, table).await;
}

// =============================================================================
// Batch Insert
// =============================================================================

#[tokio::test]
async fn test_batch_insert() {
    let table = "test_batch_insert";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    let docs: Vec<NewDocument> = (0..150)
        .map(|i| {
            make_doc(
                &format!("Document number {}", i),
                i,
                Some(json!({"idx": i})),
            )
        })
        .collect();

    let ids = store.insert_batch(docs).await.expect("batch insert");
    assert_eq!(ids.len(), 150);

    // All IDs should be unique
    let mut unique = ids.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), 150);

    let count = store.count().await.expect("count");
    assert_eq!(count, 150);

    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_batch_insert_empty() {
    let table = "test_batch_empty";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    let ids = store.insert_batch(vec![]).await.expect("empty batch");
    assert!(ids.is_empty());

    drop_table(&store, table).await;
}

// =============================================================================
// Vector Similarity Search (Cosine)
// =============================================================================

#[tokio::test]
async fn test_vector_search_cosine() {
    let table = "test_search_cosine";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Insert documents with distinct embeddings
    store
        .insert(make_doc("Rust programming language", 10, None))
        .await
        .expect("insert 1");
    store
        .insert(make_doc("Python programming language", 20, None))
        .await
        .expect("insert 2");
    store
        .insert(make_doc("JavaScript framework", 30, None))
        .await
        .expect("insert 3");

    // Search with embedding close to seed=10
    let query = make_embedding(10);
    let results = store.search(&query, Some(3)).await.expect("search");

    assert!(!results.is_empty(), "should find results");
    // The first result should be the one with matching embedding (seed=10)
    assert_eq!(results[0].content, "Rust programming language");
    // Score should be close to 1.0 (identical vector)
    assert!(
        results[0].score.unwrap() > 0.99,
        "exact match should have high score, got {}",
        results[0].score.unwrap()
    );

    // All results should have scores
    for doc in &results {
        assert!(doc.score.is_some());
    }

    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_search_with_limit() {
    let table = "test_search_limit";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    for i in 0..10 {
        store
            .insert(make_doc(&format!("Doc {}", i), i, None))
            .await
            .expect("insert");
    }

    let results = store
        .search(&make_embedding(0), Some(3))
        .await
        .expect("search");
    assert_eq!(results.len(), 3, "should respect limit");

    drop_table(&store, table).await;
}

// =============================================================================
// Search with Metadata Filters
// =============================================================================

#[tokio::test]
async fn test_search_with_eq_filter() {
    let table = "test_search_eq_filter";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    store
        .insert(make_doc(
            "Rust docs",
            1,
            Some(json!({"type": "docs", "lang": "rust"})),
        ))
        .await
        .expect("insert");
    store
        .insert(make_doc(
            "Python docs",
            2,
            Some(json!({"type": "docs", "lang": "python"})),
        ))
        .await
        .expect("insert");
    store
        .insert(make_doc(
            "Rust tutorial",
            3,
            Some(json!({"type": "tutorial", "lang": "rust"})),
        ))
        .await
        .expect("insert");

    let filter = MetadataFilter::eq("lang", "rust");
    let results = store
        .search_with_filter(&make_embedding(1), Some(10), Some(filter))
        .await
        .expect("filtered search");

    assert_eq!(results.len(), 2, "should find 2 rust docs");
    for doc in &results {
        assert!(
            doc.content.contains("Rust"),
            "all results should be Rust docs"
        );
    }

    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_search_with_and_filter() {
    let table = "test_search_and_filter";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    store
        .insert(make_doc(
            "Rust docs",
            1,
            Some(json!({"type": "docs", "lang": "rust"})),
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "Python docs",
            2,
            Some(json!({"type": "docs", "lang": "python"})),
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "Rust tutorial",
            3,
            Some(json!({"type": "tutorial", "lang": "rust"})),
        ))
        .await
        .unwrap();

    let filter = MetadataFilter::and(vec![
        MetadataFilter::eq("lang", "rust"),
        MetadataFilter::eq("type", "docs"),
    ]);
    let results = store
        .search_with_filter(&make_embedding(1), Some(10), Some(filter))
        .await
        .expect("and filter search");

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].content, "Rust docs");

    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_search_with_exists_filter() {
    let table = "test_search_exists_filter";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    store
        .insert(make_doc("With tag", 1, Some(json!({"tag": "important"}))))
        .await
        .unwrap();
    store
        .insert(make_doc("Without tag", 2, Some(json!({"other": true}))))
        .await
        .unwrap();
    store
        .insert(make_doc("No metadata", 3, None))
        .await
        .unwrap();

    let filter = MetadataFilter::exists("tag");
    let results = store
        .search_with_filter(&make_embedding(1), Some(10), Some(filter))
        .await
        .expect("exists filter");

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].content, "With tag");

    drop_table(&store, table).await;
}

// =============================================================================
// Count and Delete with Filters
// =============================================================================

#[tokio::test]
async fn test_count_and_delete_with_filter() {
    let table = "test_count_delete_filter";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    for i in 0..5 {
        let cat = if i < 3 { "alpha" } else { "beta" };
        store
            .insert(make_doc(
                &format!("Doc {} category {}", i, cat),
                i,
                Some(json!({"category": cat})),
            ))
            .await
            .unwrap();
    }

    // Count with filter
    let alpha_filter = MetadataFilter::eq("category", "alpha");
    let alpha_count = store
        .count_with_filter(Some(alpha_filter))
        .await
        .expect("count filtered");
    assert_eq!(alpha_count, 3);

    // Total count
    let total = store.count().await.expect("total count");
    assert_eq!(total, 5);

    // Delete alpha
    let delete_filter = MetadataFilter::eq("category", "alpha");
    let deleted = store
        .delete_with_filter(delete_filter)
        .await
        .expect("delete filtered");
    assert_eq!(deleted, 3);

    let remaining = store.count().await.expect("remaining count");
    assert_eq!(remaining, 2);

    drop_table(&store, table).await;
}

// =============================================================================
// Clear
// =============================================================================

#[tokio::test]
async fn test_clear() {
    let table = "test_clear";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    for i in 0..5 {
        store
            .insert(make_doc(&format!("Doc {}", i), i, None))
            .await
            .unwrap();
    }
    assert_eq!(store.count().await.unwrap(), 5);

    let cleared = store.clear().await.expect("clear");
    assert_eq!(cleared, 5);
    assert_eq!(store.count().await.unwrap(), 0);

    drop_table(&store, table).await;
}

// =============================================================================
// List Metadata Values
// =============================================================================

#[tokio::test]
async fn test_list_metadata_values() {
    let table = "test_list_metadata";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    let categories = ["api", "docs", "tutorial"];
    for (i, cat) in categories.iter().enumerate() {
        store
            .insert(make_doc(
                &format!("{} content", cat),
                i as u32,
                Some(json!({"category": *cat})),
            ))
            .await
            .unwrap();
    }

    let values = store
        .list_metadata_values("category", None)
        .await
        .expect("list values");
    assert_eq!(values.len(), 3);
    assert!(values.contains(&"api".to_string()));
    assert!(values.contains(&"docs".to_string()));
    assert!(values.contains(&"tutorial".to_string()));

    drop_table(&store, table).await;
}

// =============================================================================
// Hybrid Search (Semantic + Keyword with RRF)
// =============================================================================

#[tokio::test]
async fn test_hybrid_search() {
    let table = "test_hybrid_search";
    drop_table_direct(table).await;

    let config = test_config_hybrid(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Insert documents with varying semantic and keyword relevance
    store
        .insert(make_doc(
            "PostgreSQL is the best relational database for production workloads",
            1,
            None,
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "Redis is an in-memory data structure store used as a cache",
            2,
            None,
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "Database management systems handle transaction processing",
            3,
            None,
        ))
        .await
        .unwrap();

    // Keyword search should find "database" mentions
    let keyword_results = store
        .search_keyword("database", 10, None)
        .await
        .expect("keyword search");
    assert!(
        keyword_results.len() >= 2,
        "keyword search should find at least 2 docs with 'database', found {}",
        keyword_results.len()
    );

    // Hybrid search combines both signals
    let query_emb = make_embedding(1); // close to the PostgreSQL doc
    let hybrid_results = store
        .search_hybrid(&query_emb, "database", Some(5), None)
        .await
        .expect("hybrid search");

    assert!(
        !hybrid_results.is_empty(),
        "hybrid search should return results"
    );
    // All results should have fused scores
    for doc in &hybrid_results {
        assert!(doc.score.is_some());
        assert!(doc.score.unwrap() > 0.0);
    }

    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_keyword_search_standalone() {
    let table = "test_keyword_standalone";
    drop_table_direct(table).await;

    let config = test_config_hybrid(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    store
        .insert(make_doc(
            "Rust is a systems programming language focused on safety",
            1,
            None,
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "Python is great for machine learning and data science",
            2,
            None,
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "JavaScript runs in the browser and on the server with Node.js",
            3,
            None,
        ))
        .await
        .unwrap();

    let results = store
        .search_keyword("programming language", 10, None)
        .await
        .expect("keyword search");
    // Should find the Rust doc (has both "programming" and "language")
    assert!(!results.is_empty());
    // The Rust doc should rank highest
    let top_id = results[0].0;
    let top_doc = store.get(top_id).await.unwrap().unwrap();
    assert!(
        top_doc.content.contains("Rust"),
        "top keyword result should be the Rust doc"
    );

    drop_table(&store, table).await;
}

// =============================================================================
// Different Distance Metrics
// =============================================================================

#[tokio::test]
async fn test_search_l2_distance() {
    let table = "test_search_l2";
    drop_table_direct(table).await;

    let config = test_config_metric(table, DistanceMetric::L2);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    store
        .insert(make_doc("close vector", 5, None))
        .await
        .unwrap();
    store
        .insert(make_doc("far vector", 100, None))
        .await
        .unwrap();

    let query = make_embedding(5);
    let results = store.search(&query, Some(2)).await.expect("l2 search");

    assert_eq!(results.len(), 2);
    // The closer vector should be first
    assert_eq!(results[0].content, "close vector");
    assert!(results[0].score.unwrap() > results[1].score.unwrap());

    drop_table(&store, table).await;
}

#[tokio::test]
async fn test_search_inner_product() {
    let table = "test_search_ip";
    drop_table_direct(table).await;

    let config = test_config_metric(table, DistanceMetric::InnerProduct);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    store
        .insert(make_doc("matching direction", 7, None))
        .await
        .unwrap();
    store
        .insert(make_doc("different direction", 77, None))
        .await
        .unwrap();

    let query = make_embedding(7);
    let results = store.search(&query, Some(2)).await.expect("ip search");

    assert_eq!(results.len(), 2);
    assert_eq!(results[0].content, "matching direction");

    drop_table(&store, table).await;
}

// =============================================================================
// HNSW ef_search Parameter
// =============================================================================

#[tokio::test]
async fn test_set_hnsw_ef_search() {
    let table = "test_hnsw_ef";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Should not error
    store.set_hnsw_ef_search(200).await.expect("set ef_search");

    drop_table(&store, table).await;
}

// =============================================================================
// Context Builder
// =============================================================================

#[tokio::test]
async fn test_context_builder() {
    let table = "test_ctx_builder";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    for i in 0..3 {
        store
            .insert(make_doc(&format!("Context chunk {}", i), i, None))
            .await
            .unwrap();
    }

    let results = store
        .search(&make_embedding(0), Some(3))
        .await
        .expect("search");

    // Build context string
    let context = RagContextBuilder::new(results.clone()).build();
    assert!(context.contains("Context chunk"));

    // Build with scores
    let context_with_scores = RagContextBuilder::new(results.clone())
        .with_scores(true)
        .build();
    assert!(context_with_scores.contains("["));

    // Build prompt
    let prompt = RagContextBuilder::new(results.clone()).build_prompt("What are the chunks about?");
    assert!(prompt.contains("Question:"));
    assert!(prompt.contains("Context chunk"));

    // Build with token limit
    let short = RagContextBuilder::new(results)
        .with_max_tokens(5) // ~20 chars
        .build();
    assert!(short.len() < 200, "token limit should truncate");

    drop_table(&store, table).await;
}

// =============================================================================
// Recreate Index
// =============================================================================

#[tokio::test]
async fn test_recreate_index() {
    let table = "test_recreate_idx";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Insert some data
    for i in 0..20 {
        store
            .insert(make_doc(&format!("Indexed doc {}", i), i, None))
            .await
            .unwrap();
    }

    // Recreate index after bulk insert
    store.create_index().await.expect("recreate index");

    // Search should still work
    let results = store
        .search(&make_embedding(0), Some(5))
        .await
        .expect("search after reindex");
    assert_eq!(results.len(), 5);

    drop_table(&store, table).await;
}

// =============================================================================
// MetadataFilter::parse
// =============================================================================

#[tokio::test]
async fn test_filter_parse_against_db() {
    let table = "test_filter_parse";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    store
        .insert(make_doc(
            "Version 3 doc",
            1,
            Some(json!({"version": "3", "status": "published"})),
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "Version 1 doc",
            2,
            Some(json!({"version": "1", "status": "draft"})),
        ))
        .await
        .unwrap();

    // Parse a filter string and use it
    let filter = MetadataFilter::parse("status=published").expect("parse filter");
    let results = store
        .search_with_filter(&make_embedding(1), Some(10), Some(filter))
        .await
        .expect("filtered search");

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].content, "Version 3 doc");

    // Parse combined filters
    let filter = MetadataFilter::parse_many("status=published;version=3").expect("parse many");
    let results = store
        .search_with_filter(&make_embedding(1), Some(10), Some(filter))
        .await
        .expect("multi-filter search");
    assert_eq!(results.len(), 1);

    drop_table(&store, table).await;
}

// =============================================================================
// Search Ordering Correctness
// =============================================================================

#[tokio::test]
async fn test_search_ordering_by_similarity() {
    let table = "test_search_ordering";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    // Insert with known seeds — seed 5 should be closest to query seed 5
    for seed in [1u32, 5, 10, 50, 100] {
        store
            .insert(make_doc(&format!("seed_{}", seed), seed, None))
            .await
            .unwrap();
    }

    let query = make_embedding(5);
    let results = store.search(&query, Some(5)).await.expect("search");

    assert_eq!(results.len(), 5);
    // First result should be the exact match
    assert_eq!(results[0].content, "seed_5");

    // Scores should be in descending order
    for i in 1..results.len() {
        assert!(
            results[i - 1].score.unwrap() >= results[i].score.unwrap(),
            "results should be ordered by descending score"
        );
    }

    drop_table(&store, table).await;
}

// =============================================================================
// Hybrid Search with Metadata Filter
// =============================================================================

#[tokio::test]
async fn test_hybrid_search_with_filter() {
    let table = "test_hybrid_filter";
    drop_table_direct(table).await;

    let config = test_config_hybrid(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    store
        .insert(make_doc(
            "Rust programming guide for systems developers",
            1,
            Some(json!({"lang": "rust"})),
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "Python programming tutorial for beginners",
            2,
            Some(json!({"lang": "python"})),
        ))
        .await
        .unwrap();
    store
        .insert(make_doc(
            "Rust async programming with tokio",
            3,
            Some(json!({"lang": "rust"})),
        ))
        .await
        .unwrap();

    let filter = MetadataFilter::eq("lang", "rust");
    let results = store
        .search_hybrid(&make_embedding(1), "programming", Some(10), Some(filter))
        .await
        .expect("hybrid search with filter");

    // Should only return Rust docs
    for doc in &results {
        assert!(
            doc.content.contains("Rust"),
            "filtered hybrid results should only contain Rust docs, got: {}",
            doc.content
        );
    }

    drop_table(&store, table).await;
}

// =============================================================================
// Search Dimension Mismatch
// =============================================================================

#[tokio::test]
async fn test_search_dimension_mismatch() {
    let table = "test_search_dim_mismatch";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    let wrong_dim_query = vec![1.0f32; DIM + 5];
    let result = store.search(&wrong_dim_query, Some(5)).await;
    assert!(result.is_err(), "should reject wrong query dimension");

    drop_table(&store, table).await;
}

// =============================================================================
// Delete Non-existent Document
// =============================================================================

#[tokio::test]
async fn test_delete_nonexistent() {
    let table = "test_delete_none";
    drop_table_direct(table).await;

    let config = test_config(table);
    let store = RagStore::connect(config).await.expect("connect");
    store.create_table().await.expect("create_table");

    let deleted = store.delete(999999).await.expect("delete nonexistent");
    assert!(!deleted, "deleting nonexistent should return false");

    drop_table(&store, table).await;
}

// =============================================================================
// Knowledge-base isolation
// =============================================================================

/// Two declared knowledge bases live in separate tables: a document
/// ingested into one is never returned by a search of the other, and
/// clearing one leaves the other intact.
#[tokio::test]
async fn test_knowledge_bases_are_isolated() {
    let base = RagConfig {
        knowledge_bases: vec!["iso_hr".into(), "iso_public".into()],
        ..test_config("kb")
    };
    base.validate_knowledge_bases().expect("valid ids");
    let hr_config = base.for_knowledge_base("iso_hr");
    let public_config = base.for_knowledge_base("iso_public");
    assert_ne!(hr_config.table_name(), public_config.table_name());
    drop_table_direct(hr_config.table_name()).await;
    drop_table_direct(public_config.table_name()).await;

    let hr = RagStore::connect(hr_config.clone())
        .await
        .expect("connect hr");
    hr.create_table().await.expect("create hr");
    let public = RagStore::connect(public_config.clone())
        .await
        .expect("connect public");
    public.create_table().await.expect("create public");

    hr.insert(make_doc("salary bands", 7, None))
        .await
        .expect("insert hr");
    public
        .insert(make_doc("office hours", 9, None))
        .await
        .expect("insert public");

    let from_public = public
        .search(&make_embedding(7), Some(100))
        .await
        .expect("search");
    assert!(
        from_public.iter().all(|d| d.content != "salary bands"),
        "an hr document leaked into the public knowledge base"
    );
    assert_eq!(hr.count().await.expect("count hr"), 1);

    hr.clear().await.expect("clear hr");
    assert_eq!(hr.count().await.expect("count hr"), 0);
    assert_eq!(
        public.count().await.expect("count public"),
        1,
        "clearing hr left public intact"
    );

    drop_table_direct(hr_config.table_name()).await;
    drop_table_direct(public_config.table_name()).await;
}

/// Whether relation `name` exists (a test-side catalog check).
async fn relation_exists(name: &str) -> bool {
    let (client, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect for check");
    tokio::spawn(connection);
    client
        .query_one("SELECT to_regclass($1) IS NOT NULL", &[&name])
        .await
        .expect("query")
        .get::<_, bool>(0)
}

/// `ensure_table` creates only a missing table (an existing one is left
/// alone), and the IVFFlat index of a table it created is built from the
/// database's own state once there are rows -- by a fresh store too (a
/// restarted server) -- while an operator's own table is never indexed.
#[tokio::test]
async fn test_ensure_table_and_deferred_ivfflat_index() {
    let table = "test_ensure_ivfflat";
    drop_table_direct(table).await;
    let mut config = test_config(table);
    config.embeddings.index_type = "ivfflat".to_string();
    config.embeddings.ivfflat_lists = 1; // built at 10 rows (10 per list)
    let store = RagStore::connect(config.clone()).await.expect("connect");

    assert!(store.ensure_table().await.expect("ensure"), "created");
    assert!(
        !store.ensure_table().await.expect("ensure again"),
        "left alone"
    );
    let index = format!("{table}_embedding_idx");
    assert!(
        !relation_exists(&index).await,
        "no IVFFlat index on an empty table"
    );
    assert_eq!(
        store.ensure_indexes().await.expect("still empty"),
        IndexState::Waiting
    );

    for seed in 0..9 {
        store
            .insert(make_doc("row", seed, None))
            .await
            .expect("insert");
    }
    assert!(
        store.ensure_indexes().await.expect("too few rows") == IndexState::Waiting,
        "nine rows do not train one list's worth"
    );
    assert!(!relation_exists(&index).await);
    store
        .insert(make_doc("tenth", 9, None))
        .await
        .expect("insert");
    // A fresh store (no process state, as after a restart) builds it.
    let restarted = RagStore::connect(config.clone()).await.expect("reconnect");
    assert_eq!(
        restarted.ensure_indexes().await.expect("build"),
        IndexState::Complete
    );
    assert!(
        relation_exists(&index).await,
        "built once the table has rows"
    );
    drop_table_direct(table).await;

    // An operator's table (created outside `ensure_table`, unmarked) is
    // never altered, even with the index missing.
    let own = "test_operator_owned";
    drop_table_direct(own).await;
    let mut own_config = test_config(own);
    own_config.embeddings.index_type = "none".to_string();
    let creator = RagStore::connect(own_config).await.expect("connect");
    creator.create_table().await.expect("operator creates");
    let mut ivf = test_config(own);
    ivf.embeddings.index_type = "ivfflat".to_string();
    let server = RagStore::connect(ivf).await.expect("connect");
    assert!(!server.ensure_table().await.expect("exists"));
    server
        .insert(make_doc("two", 2, None))
        .await
        .expect("insert");
    assert_eq!(
        server.ensure_indexes().await.expect("untouched"),
        IndexState::Unmanaged
    );
    assert!(!relation_exists(&format!("{own}_embedding_idx")).await);
    drop_table_direct(own).await;
}

/// Two stores creating one missing table at the same time both succeed
/// (exactly one reports having created it): a concurrent CREATE by another
/// session counts as success, never a failed request.
#[tokio::test]
async fn test_concurrent_ensure_table_both_succeed() {
    let table = "test_concurrent_ensure";
    drop_table_direct(table).await;
    let a = RagStore::connect(test_config(table))
        .await
        .expect("connect a");
    let b = RagStore::connect(test_config(table))
        .await
        .expect("connect b");
    let (ra, rb) = tokio::join!(a.ensure_table(), b.ensure_table());
    let (ca, cb) = (ra.expect("a"), rb.expect("b"));
    assert!(ca || cb, "one of them created the table");
    assert_eq!(a.count().await.expect("count"), 0);

    // A store for another table shares the pool and reaches its own table.
    let other = "test_concurrent_ensure_other";
    drop_table_direct(other).await;
    let shared = a.for_table_config(test_config(other));
    assert!(shared.ensure_table().await.expect("ensure other"));
    shared.insert(make_doc("x", 3, None)).await.expect("insert");
    assert_eq!(a.count().await.expect("count a"), 0, "tables stay apart");

    drop_table_direct(table).await;
    drop_table_direct(other).await;
}

/// While another session holds a table's index-build lock (a replica
/// building it), `ensure_indexes` leaves the work alone -- never dropping an
/// index under construction -- and builds once the lock is free.
#[tokio::test]
async fn test_index_build_defers_to_the_lock_holder() {
    let table = "test_index_lock";
    drop_table_direct(table).await;
    let mut config = test_config(table);
    config.embeddings.index_type = "ivfflat".to_string();
    config.embeddings.ivfflat_lists = 1;
    let store = RagStore::connect(config).await.expect("connect");
    assert!(store.ensure_table().await.expect("ensure"));
    for seed in 0..10 {
        store
            .insert(make_doc("row", seed, None))
            .await
            .expect("insert");
    }

    let (holder, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect holder");
    tokio::spawn(connection);
    let key = format!("llama-rs index build: {table}");
    holder
        .query_one("SELECT pg_advisory_lock(hashtext($1))", &[&key])
        .await
        .expect("take the lock");
    assert!(
        store.ensure_indexes().await.expect("deferred") == IndexState::Busy,
        "the lock holder builds, not this session"
    );
    assert!(!relation_exists(&format!("{table}_embedding_idx")).await);
    holder
        .query_one("SELECT pg_advisory_unlock(hashtext($1))", &[&key])
        .await
        .expect("release");
    assert_eq!(
        store.ensure_indexes().await.expect("build"),
        IndexState::Complete
    );
    assert!(relation_exists(&format!("{table}_embedding_idx")).await);
    drop_table_direct(table).await;
}

// =============================================================================
// Knowledge bases with an embedder
// =============================================================================

/// A deterministic bag-of-words embedder: each word adds to one of `DIM`
/// buckets, then the vector is L2-normalized -- texts sharing words score
/// close, unrelated ones far.
struct WordBuckets;

impl llama_rs::rag::TextEmbedder for WordBuckets {
    fn embed(&self, text: &str) -> llama_rs::rag::RagResult<Vec<f32>> {
        let mut v = vec![0.0f32; DIM];
        for word in text.split_whitespace() {
            let word = word.to_lowercase();
            let bucket = word
                .bytes()
                .fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b)));
            v[bucket as usize % DIM] += 1.0;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        Ok(v.into_iter().map(|x| x / norm).collect())
    }

    fn dimension(&self) -> usize {
        DIM
    }
}

fn embedder() -> std::sync::Arc<dyn llama_rs::rag::TextEmbedder> {
    std::sync::Arc::new(WordBuckets)
}

async fn kb_over(config: RagConfig, with_embedder: bool) -> llama_rs::rag::KnowledgeBase {
    let kb = llama_rs::rag::KnowledgeBase::create(llama_rs::rag::KnowledgeBaseConfig {
        name: config.table_name().to_string(),
        retrieval: llama_rs::rag::RetrievalConfig::for_store(&config),
        storage: config,
        ..Default::default()
    })
    .await
    .expect("create knowledge base");
    if with_embedder {
        kb.with_embedder(embedder())
    } else {
        kb
    }
}

async fn ingest_text(kb: &llama_rs::rag::KnowledgeBase, content: &str, source: &str) {
    let result = kb
        .ingest(llama_rs::rag::DataSource::Text {
            content: content.to_string(),
            source_id: source.to_string(),
            metadata: None,
        })
        .await
        .expect("ingest");
    assert!(result.failures.is_empty(), "{:?}", result.failures);
    assert_eq!(result.chunks_created, 1);
}

/// Ingest and retrieve embed for real: the matching document ranks first,
/// and a retrieval's own `min_score` can widen past the store's threshold.
#[tokio::test]
async fn knowledge_base_embeds_and_retrieves() {
    let table = "test_kb_embedder";
    drop_table_direct(table).await;
    // A store threshold no unrelated text reaches.
    let kb = kb_over(test_config(table).with_min_similarity(0.99), true).await;
    ingest_text(&kb, "postgres database tables", "pg").await;
    ingest_text(&kb, "redis cache memory", "redis").await;

    let hits = kb.retrieve("postgres database tables", None).await.unwrap();
    assert_eq!(hits.chunks.len(), 1, "only the exact match clears 0.99");
    assert!(hits.chunks[0].content.contains("postgres"));

    let wide = llama_rs::rag::RetrievalConfig {
        min_score: -1.0,
        ..llama_rs::rag::RetrievalConfig::for_store(&kb.config().storage)
    };
    let all = kb
        .retrieve("postgres database tables", Some(wide))
        .await
        .unwrap();
    assert_eq!(
        all.chunks.len(),
        2,
        "the request's min_score widens the search"
    );
    assert!(all.chunks[0].content.contains("postgres"));

    let too_many = llama_rs::rag::RetrievalConfig {
        max_results: llama_rs::rag::MAX_RETRIEVAL_RESULTS + 1,
        ..llama_rs::rag::RetrievalConfig::for_store(&kb.config().storage)
    };
    assert!(matches!(
        kb.retrieve("postgres", Some(too_many)).await,
        Err(llama_rs::rag::RagError::Unsupported(_))
    ));
    drop_table_direct(table).await;
}

/// Without an embedder nothing is stored or searched with a made-up vector.
#[tokio::test]
async fn knowledge_base_without_embedder_refuses() {
    let table = "test_kb_no_embedder";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), false).await;
    let ingest = kb
        .ingest(llama_rs::rag::DataSource::Text {
            content: "some text".into(),
            source_id: "s".into(),
            metadata: None,
        })
        .await;
    let failed = match ingest {
        Err(_) => true,
        Ok(result) => !result.failures.is_empty() && result.chunks_created == 0,
    };
    assert!(failed, "ingest must not store zero vectors");
    assert!(matches!(
        kb.retrieve("anything", None).await,
        Err(llama_rs::rag::RagError::EmbeddingError(_))
    ));
    assert_eq!(kb.stats().await.unwrap().document_count, 0);
    drop_table_direct(table).await;
}

/// Hybrid results are rank-fusion scores, never filtered by a similarity
/// threshold; a hybrid request on a table created as semantic is refused
/// as unsupported (a 400 on the server), not a database error.
#[tokio::test]
async fn hybrid_retrieval_scores_and_semantic_tables() {
    let table = "test_kb_hybrid_embedder";
    drop_table_direct(table).await;
    let kb = kb_over(test_config_hybrid(table), true).await;
    ingest_text(&kb, "postgres database tables", "pg").await;
    let strict = llama_rs::rag::RetrievalConfig {
        min_score: 0.9,
        ..llama_rs::rag::RetrievalConfig::for_store(&kb.config().storage)
    };
    let hits = kb
        .retrieve("postgres database", Some(strict))
        .await
        .unwrap();
    assert_eq!(hits.chunks.len(), 1, "a fused score is not held to 0.9");
    drop_table_direct(table).await;

    let table = "test_kb_semantic_then_hybrid";
    drop_table_direct(table).await;
    let semantic = kb_over(test_config(table), true).await;
    ingest_text(&semantic, "postgres database tables", "pg").await;
    let hybrid = kb_over(test_config_hybrid(table), true).await;
    assert!(matches!(
        hybrid.retrieve("postgres", None).await,
        Err(llama_rs::rag::RagError::Unsupported(_))
    ));
    drop_table_direct(table).await;
}

/// The metadata a client ingests is what its filters see: at the top level
/// (a dotted key reaches nested values), `LIKE` operators match their text
/// literally, and a numeric comparison skips rows whose value is not a
/// number instead of failing the search.
#[tokio::test]
async fn filters_see_ingested_metadata_literally() {
    let table = "test_kb_filter_metadata";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    for (content, metadata) in [
        (
            "alpha report one",
            json!({"tenant": "a_1", "year": 2020, "org": {"unit": "hr"}, "tags": ["ab", "cd"]}),
        ),
        (
            "alpha report two",
            json!({"tenant": "ab1", "year": "unknown"}),
        ),
        (
            "alpha report three",
            json!({"tenant": "100%", "year": 2024.0, "doc-type": "memo"}),
        ),
    ] {
        let result = kb
            .ingest(llama_rs::rag::DataSource::Text {
                content: content.into(),
                source_id: content.into(),
                metadata: Some(metadata),
            })
            .await
            .expect("ingest");
        assert!(result.failures.is_empty(), "{:?}", result.failures);
    }
    let with = |filter: MetadataFilter| llama_rs::rag::RetrievalConfig {
        min_score: -1.0,
        filter: Some(filter),
        ..llama_rs::rag::RetrievalConfig::for_store(&kb.config().storage)
    };
    let count = |hits: llama_rs::rag::RetrievalResponse| hits.chunks.len();

    let tenant = kb
        .retrieve(
            "alpha report",
            Some(with(MetadataFilter::eq("tenant", "ab1"))),
        )
        .await
        .unwrap();
    assert_eq!(count(tenant), 1, "a top-level ingested key is filterable");
    let nested = kb
        .retrieve(
            "alpha report",
            Some(with(MetadataFilter::eq("org.unit", "hr"))),
        )
        .await
        .unwrap();
    assert_eq!(count(nested), 1, "a dotted key reaches a nested value");
    let underscore = kb
        .retrieve(
            "alpha report",
            Some(with(MetadataFilter::starts_with("tenant", "a_"))),
        )
        .await
        .unwrap();
    assert_eq!(count(underscore), 1, "`_` is literal, not a wildcard");
    let percent = kb
        .retrieve(
            "alpha report",
            Some(with(MetadataFilter::contains("tenant", "%"))),
        )
        .await
        .unwrap();
    assert_eq!(count(percent), 1, "`%` is literal, not a wildcard");
    let recent = kb
        .retrieve(
            "alpha report",
            Some(with(MetadataFilter::gte("year", 2021))),
        )
        .await
        .unwrap();
    assert_eq!(
        count(recent),
        1,
        "a non-numeric year is skipped, not an error"
    );
    assert!(matches!(
        kb.retrieve(
            "alpha report",
            Some(with(MetadataFilter::gt("year", "abc")))
        )
        .await,
        Err(llama_rs::rag::RagError::Unsupported(_))
    ));
    let hits = |filter| async {
        count(
            kb.retrieve("alpha report", Some(with(filter)))
                .await
                .unwrap(),
        )
    };
    assert_eq!(
        hits(MetadataFilter::eq("year", 2024)).await,
        1,
        "2024 equals a stored 2024.0"
    );
    assert_eq!(
        hits(MetadataFilter::eq("doc-type", "memo")).await,
        1,
        "a hyphenated key is filterable"
    );
    assert_eq!(
        hits(MetadataFilter::ne("doc-type", "memo")).await,
        2,
        "rows without the key are not equal too"
    );
    assert_eq!(
        hits(MetadataFilter::not_in("doc-type", vec![json!("memo")])).await,
        2,
        "notIn agrees with notEquals"
    );
    assert_eq!(
        hits(MetadataFilter::eq("year", "unknown")).await,
        1,
        "a string matches a string"
    );
    assert_eq!(
        hits(MetadataFilter::eq("year", "2020")).await,
        1,
        "a string matches a stored number of the same text"
    );
    assert_eq!(
        hits(MetadataFilter::in_values(
            "year",
            vec![json!("unknown"), json!(2024), json!(true)]
        ))
        .await,
        2,
        "a mixed-type list matches each type"
    );
    assert_eq!(
        hits(MetadataFilter::not(MetadataFilter::eq("doc-type", "memo"))).await,
        2,
        "Not(Eq) selects what Ne does"
    );
    assert_eq!(
        hits(MetadataFilter::in_array("tags", "ab")).await,
        1,
        "listContains finds an array element"
    );
    assert_eq!(
        hits(MetadataFilter::in_array("org", "unit")).await,
        0,
        "listContains never tests an object's keys"
    );
    assert_eq!(
        hits(MetadataFilter::contains("tags", ",")).await,
        0,
        "text operators never match an array's JSON text"
    );
    assert_eq!(
        hits(MetadataFilter::contains("tags", "b")).await,
        1,
        "stringContains finds a list member containing the text"
    );
    assert_eq!(
        hits(MetadataFilter::parse("year=2020.0").unwrap()).await,
        1,
        "a number written another way still matches numerically"
    );
    assert_eq!(
        hits(MetadataFilter::not(MetadataFilter::contains(
            "tenant", "zz"
        )))
        .await,
        3,
        "a negated text condition holds where the key is missing or differs"
    );
    assert!(matches!(
        kb.retrieve("   ", None).await,
        Err(llama_rs::rag::RagError::Unsupported(_))
    ));
    drop_table_direct(table).await;
}

/// An HNSW index scan is not capped at pgvector's default 40 candidates:
/// a limit above it returns that many rows, and a selective filter finds
/// its rows even when none is among the nearest candidates.
#[tokio::test]
async fn indexed_search_is_not_capped_by_the_candidate_list() {
    // Database-wide settings: one such test at a time.
    let _settings = DATABASE_SETTINGS.lock().await;
    let table = "test_hnsw_candidates";
    drop_table_direct(table).await;
    // On a table this small the planner prefers an exact sequential scan
    // for a selective filter, which would hide the index's behaviour: new
    // connections (this store's) are steered to the index. Reset before
    // any assertion, so a failure never leaves the database altered.
    set_database_seqscan(false).await;
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    store
        .create_table()
        .await
        .expect("create_table with its HNSW index");
    // Many rows near the query, a few matching the filter far from it.
    let mut docs: Vec<NewDocument> = (0..3000u32)
        .map(|i| {
            let mut doc = make_doc(&format!("common {i}"), 1, Some(json!({"tenant": "common"})));
            doc.embedding[(i as usize) % DIM] += 0.001 * (i % 97) as f32;
            doc
        })
        .collect();
    docs.extend((0..3u32).map(|i| {
        make_doc(
            &format!("rare {i}"),
            700 + i,
            Some(json!({"tenant": "rare"})),
        )
    }));
    for batch in docs.chunks(500) {
        store.insert_batch(batch.to_vec()).await.expect("insert");
    }

    let query = make_embedding(1);
    let all = store.search(&query, Some(100)).await;
    let rare = store
        .search_with_filter(&query, Some(10), Some(MetadataFilter::eq("tenant", "rare")))
        .await;
    set_database_seqscan(true).await;
    let all = all.expect("search");
    let rare = rare.expect("filtered search");
    assert_eq!(all.len(), 100, "a limit above 40 is honoured");
    assert_eq!(rare.len(), 3, "a selective filter finds its rows");
    assert!(
        rare.windows(2).all(|w| w[0].score >= w[1].score),
        "nearest first"
    );
    drop_table_direct(table).await;
}

/// Re-ingesting a document replaces its chunks (never the old version
/// beside the new), and an empty version removes them.
#[tokio::test]
async fn reingesting_a_document_replaces_its_chunks() {
    let table = "test_kb_reingest";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    ingest_text(&kb, "first version text", "doc1").await;
    ingest_text(&kb, "other document", "doc2").await;
    ingest_text(&kb, "second version text", "doc1").await;
    let all = llama_rs::rag::RetrievalConfig {
        min_score: -1.0,
        ..llama_rs::rag::RetrievalConfig::for_store(&kb.config().storage)
    };
    let hits = kb
        .retrieve("version text", Some(all.clone()))
        .await
        .unwrap();
    let contents: Vec<&str> = hits.chunks.iter().map(|c| c.content.as_str()).collect();
    assert_eq!(hits.chunks.len(), 2, "{contents:?}");
    assert!(contents.contains(&"second version text"));
    assert!(!contents.contains(&"first version text"));

    let emptied = kb
        .ingest(llama_rs::rag::DataSource::Text {
            content: "   ".into(),
            source_id: "doc1".into(),
            metadata: None,
        })
        .await
        .unwrap();
    assert_eq!(emptied.chunks_created, 0);
    let hits = kb.retrieve("version text", Some(all)).await.unwrap();
    assert_eq!(hits.chunks.len(), 1, "only doc2 is left");
    drop_table_direct(table).await;
}

/// Listing a key's values quotes the key like the filters do: an
/// apostrophe is part of the name, a dotted key is a nested path.
#[tokio::test]
async fn listing_values_quotes_the_key() {
    let table = "test_list_values_quoted";
    drop_table_direct(table).await;
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    store.create_table().await.expect("create_table");
    store
        .insert(make_doc(
            "a",
            1,
            Some(json!({"it's": "x", "org": {"unit": "hr"}})),
        ))
        .await
        .unwrap();
    assert_eq!(
        store.list_metadata_values("it's", None).await.unwrap(),
        ["x"]
    );
    assert_eq!(
        store.list_metadata_values("org.unit", None).await.unwrap(),
        ["hr"]
    );
    assert!(
        store
            .list_metadata_values("x' OR 1=1; DROP TABLE t; --", None)
            .await
            .unwrap()
            .is_empty(),
        "an injection-shaped key is just a key no row has"
    );
    drop_table_direct(table).await;
}

/// A filter key cannot break out of its quoting even on a server with
/// `standard_conforming_strings` off (where a backslash escapes a quote in
/// a plain literal): the key is an escape string either way.
#[tokio::test]
async fn filter_keys_stay_quoted_without_standard_strings() {
    // Database-wide settings: one such test at a time.
    let _settings = DATABASE_SETTINGS.lock().await;
    let table = "test_filter_nonstandard_strings";
    drop_table_direct(table).await;
    let (admin, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let db: String = admin
        .query_one("SELECT current_database()", &[])
        .await
        .unwrap()
        .get(0);
    admin
        .execute(
            &format!("ALTER DATABASE \"{db}\" SET standard_conforming_strings = off"),
            &[],
        )
        .await
        .unwrap();
    let store = RagStore::connect(test_config(table)).await;
    let outcome = async {
        let store = store?;
        store.create_table().await?;
        store
            .insert(make_doc("secret", 1, Some(json!({"tenant": "other"}))))
            .await?;
        let filter = MetadataFilter::eq(r"\' OR TRUE) OR (TRUE", "x");
        store
            .search_with_filter(&make_embedding(1), Some(10), Some(filter))
            .await
    }
    .await;
    admin
        .execute(
            &format!("ALTER DATABASE \"{db}\" RESET standard_conforming_strings"),
            &[],
        )
        .await
        .unwrap();
    let rows = outcome.expect("the filter runs as a filter");
    assert!(rows.is_empty(), "the injected OR TRUE never ran");
    drop_table_direct(table).await;
}

/// Concurrent replacements of one source serialize: however they
/// interleave, exactly one version's chunks remain.
#[tokio::test]
async fn concurrent_reingests_leave_one_version() {
    let table = "test_concurrent_reingest";
    drop_table_direct(table).await;
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    store.create_table().await.expect("create_table");
    let version = |tag: u32| -> Vec<NewDocument> {
        (0..5u32)
            .map(|i| {
                make_doc(
                    &format!("v{tag} chunk {i}"),
                    tag * 10 + i,
                    Some(json!({"source": "doc", "origin": "document"})),
                )
            })
            .collect()
    };
    let mut jobs = Vec::new();
    for tag in 0..8u32 {
        let store = store.clone();
        let docs = version(tag);
        jobs.push(tokio::spawn(async move {
            store.replace_source("doc", "document", docs).await
        }));
    }
    for job in jobs {
        job.await.expect("join").expect("replace");
    }
    assert_eq!(store.count().await.unwrap(), 5, "one version, not several");
    drop_table_direct(table).await;
}

/// An unfiltered IVFFlat search asking for more rows than its probed
/// lists hold still returns them all (the short result is rerun exactly).
#[tokio::test]
async fn unfiltered_ivfflat_search_returns_its_limit() {
    // Database-wide settings: one such test at a time.
    let _settings = DATABASE_SETTINGS.lock().await;
    let table = "test_ivfflat_large_limit";
    drop_table_direct(table).await;
    let mut config = test_config(table);
    config.embeddings.index_type = "ivfflat".to_string();
    config.embeddings.ivfflat_lists = 16;
    set_database_seqscan(false).await;
    let store = RagStore::connect(config).await.expect("connect");
    let outcome = async {
        store.create_table().await?;
        let docs: Vec<NewDocument> = (0..400u32)
            .map(|i| make_doc(&format!("row {i}"), i, None))
            .collect();
        store.insert_batch(docs).await?;
        store.create_index().await?;
        store.search(&make_embedding(3), Some(300)).await
    }
    .await;
    set_database_seqscan(true).await;
    assert_eq!(outcome.expect("search").len(), 300);
    drop_table_direct(table).await;
}

/// One file is one source however its path is written: ingesting it
/// through a relative and an absolute path replaces, never duplicates.
#[tokio::test]
async fn a_file_is_one_source_whatever_its_path() {
    let table = "test_kb_file_source";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let dir = std::env::temp_dir().join(format!("llama-rs-src-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("a.md");
    std::fs::write(&file, "the handbook text").unwrap();
    let dotted = dir.join(".").join("a.md");
    for path in [file.clone(), dotted] {
        kb.ingest(llama_rs::rag::DataSource::File { path })
            .await
            .expect("ingest");
    }
    assert_eq!(kb.stats().await.unwrap().document_count, 1);
    // A client document named like the file is another origin: emptying
    // it never deletes the file's chunks.
    let stored = std::fs::canonicalize(&file).unwrap();
    kb.ingest(llama_rs::rag::DataSource::Text {
        content: " ".into(),
        source_id: stored.to_string_lossy().into_owned(),
        metadata: None,
    })
    .await
    .expect("ingest");
    assert_eq!(kb.stats().await.unwrap().document_count, 1);
    std::fs::remove_dir_all(&dir).unwrap();
    drop_table_direct(table).await;
}

/// Concurrent replacements still leave one version when the database's
/// default isolation is REPEATABLE READ (the replacement states READ
/// COMMITTED itself).
#[tokio::test]
async fn concurrent_reingests_under_repeatable_read_leave_one_version() {
    // Database-wide settings: one such test at a time.
    let _settings = DATABASE_SETTINGS.lock().await;
    let table = "test_concurrent_reingest_rr";
    drop_table_direct(table).await;
    let (admin, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let db: String = admin
        .query_one("SELECT current_database()", &[])
        .await
        .unwrap()
        .get(0);
    admin
        .execute(
            &format!(
                "ALTER DATABASE \"{db}\" SET default_transaction_isolation = 'repeatable read'"
            ),
            &[],
        )
        .await
        .unwrap();
    let outcome = async {
        let store = RagStore::connect(test_config(table)).await?;
        store.create_table().await?;
        let mut jobs = Vec::new();
        for tag in 0..8u32 {
            let store = store.clone();
            let docs: Vec<NewDocument> = (0..5u32)
                .map(|i| {
                    make_doc(
                        &format!("v{tag} chunk {i}"),
                        tag * 10 + i,
                        Some(json!({"source": "doc", "origin": "document"})),
                    )
                })
                .collect();
            jobs.push(tokio::spawn(async move {
                store.replace_source("doc", "document", docs).await
            }));
        }
        for job in jobs {
            job.await.expect("join")?;
        }
        store.count().await
    }
    .await;
    admin
        .execute(
            &format!("ALTER DATABASE \"{db}\" RESET default_transaction_isolation"),
            &[],
        )
        .await
        .unwrap();
    assert_eq!(
        outcome.expect("replacements"),
        5,
        "one version, not several"
    );
    drop_table_direct(table).await;
}

/// Filter text written as a reformatted number (`02134`) finds the exact
/// text and numbers of equal value -- never a different string ("2134").
#[tokio::test]
async fn reformatted_number_text_never_matches_another_string() {
    let table = "test_filter_reformatted_number";
    drop_table_direct(table).await;
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    store.create_table().await.expect("create_table");
    for (seed, zip) in [(1, json!("02134")), (2, json!("2134")), (3, json!(2134))] {
        store
            .insert(make_doc(
                &format!("zip {zip}"),
                seed,
                Some(json!({ "zip": zip })),
            ))
            .await
            .unwrap();
    }
    let filter = MetadataFilter::parse("zip=02134").unwrap();
    let hits = store
        .search_with_filter(&make_embedding(1), Some(10), Some(filter))
        .await
        .unwrap();
    let mut found: Vec<&str> = hits.iter().map(|d| d.content.as_str()).collect();
    found.sort_unstable();
    assert_eq!(found, ["zip \"02134\"", "zip 2134"]);
    drop_table_direct(table).await;
}

/// A file re-ingest also replaces rows of its source that carry no origin
/// (another pipeline's, or older ones); a client document never touches
/// them; `delete_source` removes one source whatever its origin.
#[tokio::test]
async fn file_reingest_replaces_originless_rows() {
    let table = "test_kb_originless";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let dir = std::env::temp_dir().join(format!("llama-rs-originless-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("a.md");
    std::fs::write(&file, "the policy text").unwrap();
    let source = std::fs::canonicalize(&file)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    store
        .insert(make_doc(
            "legacy chunk",
            1,
            Some(json!({ "source": source })),
        ))
        .await
        .unwrap();

    // A client document of the same name leaves the origin-less row.
    kb.ingest(llama_rs::rag::DataSource::Text {
        content: "client text".into(),
        source_id: source.clone(),
        metadata: None,
    })
    .await
    .unwrap();
    assert_eq!(store.count().await.unwrap(), 2);

    // The file's ingest replaces it (the client's document stays).
    kb.ingest(llama_rs::rag::DataSource::File { path: file.clone() })
        .await
        .unwrap();
    assert_eq!(store.count().await.unwrap(), 2, "legacy row replaced");
    let contents = store
        .search(&make_embedding(1), Some(10))
        .await
        .unwrap()
        .into_iter()
        .map(|d| d.content)
        .collect::<Vec<_>>();
    assert!(
        !contents.iter().any(|c| c == "legacy chunk"),
        "{contents:?}"
    );

    // The file's path means the file's chunks; the client's document of
    // the same name is another namespace and stays -- and is deleted by
    // its source, exactly as stored.
    assert_eq!(kb.delete_path(&file).await.unwrap(), 1);
    assert_eq!(store.count().await.unwrap(), 1);
    assert_eq!(kb.delete_source(&source).await.unwrap(), 1);
    assert_eq!(store.count().await.unwrap(), 0);
    assert!(
        kb.delete_source("").await.is_err(),
        "an empty source is refused"
    );
    assert!(kb.delete_path(std::path::Path::new("")).await.is_err());
    std::fs::remove_dir_all(&dir).unwrap();
    drop_table_direct(table).await;
}

/// `delete_source` resolves a path as ingest stored it: a directory means
/// every file ingested from under it, a relative path its canonical file.
#[tokio::test]
async fn delete_source_resolves_paths_like_ingest() {
    let table = "test_kb_delete_paths";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let dir = std::env::temp_dir().join(format!("llama-rs-del-{}", std::process::id()));
    let sub = dir.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(dir.join("a.md"), "alpha text").unwrap();
    std::fs::write(sub.join("b.md"), "beta text").unwrap();
    let other = std::env::temp_dir().join(format!("llama-rs-del-other-{}.md", std::process::id()));
    std::fs::write(&other, "other text").unwrap();
    kb.ingest(llama_rs::rag::DataSource::Directory {
        path: dir.clone(),
        pattern: None,
        recursive: true,
        prune: false,
    })
    .await
    .unwrap();
    kb.ingest(llama_rs::rag::DataSource::File {
        path: other.clone(),
    })
    .await
    .unwrap();
    assert_eq!(kb.stats().await.unwrap().document_count, 3);

    let dotted = dir.join(".").join("sub").join("..").join("a.md");
    assert_eq!(kb.delete_path(&dotted).await.unwrap(), 1);
    assert_eq!(kb.delete_path(&dir).await.unwrap(), 1, "sub/b.md");
    assert_eq!(
        kb.stats().await.unwrap().document_count,
        1,
        "the other file stays"
    );

    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::remove_file(&other).unwrap();
    drop_table_direct(table).await;
}

/// Filter text compares numbers exactly as written (beyond f64), and
/// `true` finds a stored string "true" too; `stringContains` on a key that
/// holds objects for some rows and arrays for others never errors.
#[tokio::test]
async fn filter_text_numbers_and_booleans_match_as_written() {
    let table = "test_filter_text_exact";
    drop_table_direct(table).await;
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    store.create_table().await.expect("create_table");
    // serde_json (no arbitrary precision) would round this to an f64, so the
    // exact value is written with SQL below.
    let big = json!(0);
    for (seed, metadata) in [
        (
            1,
            json!({"id": big, "published": "true", "mixed": {"k": "v"}}),
        ),
        (2, json!({"id": 1, "published": true, "mixed": ["finance"]})),
        (3, json!({"id": 2, "published": false, "mixed": "plain"})),
    ] {
        store
            .insert(make_doc(&format!("doc {seed}"), seed, Some(metadata)))
            .await
            .unwrap();
    }
    let (admin, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    admin
        .execute(
            &format!(
                "UPDATE {table} SET metadata = jsonb_set(metadata, '{{id}}', \
                 '12345678901234567890123'::jsonb) WHERE content = 'doc 1'"
            ),
            &[],
        )
        .await
        .unwrap();
    let count = |filter: &str| {
        let store = store.clone();
        let filter = MetadataFilter::parse(filter).unwrap();
        async move {
            store
                .search_with_filter(&make_embedding(1), Some(10), Some(filter))
                .await
                .unwrap()
                .len()
        }
    };
    assert_eq!(count("id=12345678901234567890123").await, 1, "beyond f64");
    assert_eq!(count("published=true").await, 2, "boolean or its text");
    assert_eq!(
        count("mixed~fin").await,
        1,
        "a list member; objects never error"
    );
    drop_table_direct(table).await;
}

/// A directory's sources all live under its prefix: a re-ingest drops the
/// chunks of files deleted since, a symlinked file is stored under the
/// directory (not its target), and deleting a directory that is gone from
/// disk still removes everything ingested from it.
#[tokio::test]
async fn directory_sources_follow_the_directory() {
    let table = "test_kb_directory_sources";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let base = std::env::temp_dir().join(format!("llama-rs-dirsrc-{}", std::process::id()));
    let dir = base.join("docs");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.md"), "alpha text").unwrap();
    std::fs::write(dir.join("b.md"), "beta text").unwrap();
    let outside = base.join("shared.md");
    std::fs::write(&outside, "shared text").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, dir.join("link.md")).unwrap();
    let ingest_dir = || {
        kb.ingest(llama_rs::rag::DataSource::Directory {
            path: dir.clone(),
            pattern: None,
            recursive: true,
            prune: true,
        })
    };
    ingest_dir().await.unwrap();
    let expected = if cfg!(unix) { 3 } else { 2 };
    assert_eq!(kb.stats().await.unwrap().document_count, expected);

    std::fs::remove_file(dir.join("b.md")).unwrap();
    ingest_dir().await.unwrap();
    assert_eq!(
        kb.stats().await.unwrap().document_count,
        expected - 1,
        "the deleted file's chunks went with the re-ingest"
    );

    let dir_text = std::fs::canonicalize(&dir)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(
        kb.delete_path(std::path::Path::new(&dir_text))
            .await
            .unwrap(),
        (expected - 1) as u64,
        "a vanished directory's chunks (the symlinked one included)"
    );
    assert_eq!(kb.stats().await.unwrap().document_count, 0);
    drop_table_direct(table).await;
}

/// One file is one source by every route: a symlinked directory member
/// and the same path ingested alone agree, a deleted file's relative path
/// still resolves, and a symlink loop in a recursive walk is skipped.
#[cfg(unix)]
#[tokio::test]
async fn symlinked_and_deleted_paths_resolve_like_ingest() {
    let table = "test_kb_symlink_routes";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let base = std::env::temp_dir().join(format!("llama-rs-routes-{}", std::process::id()));
    let real = base.join("real");
    let dir = base.join("docs");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(real.join("a.txt"), "linked text").unwrap();
    std::os::unix::fs::symlink(&real, dir.join("sub")).unwrap();
    // A cycle: `real/loop` is `real` itself (reached as `docs/sub/loop`).
    std::os::unix::fs::symlink(".", real.join("loop")).unwrap();
    kb.ingest(llama_rs::rag::DataSource::Directory {
        path: dir.clone(),
        pattern: None,
        recursive: true,
        prune: false,
    })
    .await
    .expect("a symlink loop never recurses forever");
    let member = dir.join("sub").join("a.txt");
    kb.ingest(llama_rs::rag::DataSource::File {
        path: member.clone(),
    })
    .await
    .unwrap();
    assert_eq!(
        kb.stats().await.unwrap().document_count,
        1,
        "the member and the file ingested alone are one source"
    );
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(
        kb.delete_path(&member).await.unwrap(),
        1,
        "a deleted file still resolves"
    );
    drop_table_direct(table).await;
}

/// Pruning deleted files is opt-in and never touches origin-less rows; a
/// file reachable as a real directory and as a symlink to it is stored
/// under the real route.
#[tokio::test]
async fn directory_prune_is_opt_in_and_routes_are_stable() {
    let table = "test_kb_prune_opt_in";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let base = std::env::temp_dir().join(format!("llama-rs-prune-{}", std::process::id()));
    let dir = base.join("docs");
    std::fs::create_dir_all(dir.join("real")).unwrap();
    std::fs::write(dir.join("real").join("x.md"), "x text").unwrap();
    std::fs::write(dir.join("gone.md"), "gone text").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.join("real"), dir.join("alias")).unwrap();
    let ingest = |prune: bool| {
        kb.ingest(llama_rs::rag::DataSource::Directory {
            path: dir.clone(),
            pattern: None,
            recursive: true,
            prune,
        })
    };
    ingest(false).await.unwrap();
    assert_eq!(
        kb.stats().await.unwrap().document_count,
        2,
        "x.md once, by one route"
    );
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    let real_source = dir.join("real").join("x.md").to_string_lossy().into_owned();
    let sources = store.list_metadata_values("source", None).await.unwrap();
    assert!(
        sources.contains(&real_source),
        "the real route: {sources:?}"
    );
    // Another loader's origin-less row under the directory.
    let foreign = dir.join("elsewhere.md").to_string_lossy().into_owned();
    store
        .insert(make_doc("foreign", 9, Some(json!({ "source": foreign }))))
        .await
        .unwrap();

    std::fs::remove_file(dir.join("gone.md")).unwrap();
    ingest(false).await.unwrap();
    assert_eq!(
        kb.stats().await.unwrap().document_count,
        3,
        "no prune: nothing removed"
    );
    ingest(true).await.unwrap();
    assert_eq!(
        kb.stats().await.unwrap().document_count,
        2,
        "prune removed gone.md, kept the origin-less row"
    );
    std::fs::remove_dir_all(&base).unwrap();
    drop_table_direct(table).await;
}

/// The real route wins across directories too (a symlink in an earlier-
/// sorted directory never claims a real directory first), and a file
/// symlink beside its target is taken once.
#[cfg(unix)]
#[tokio::test]
async fn walk_takes_each_file_once_by_its_real_route() {
    let table = "test_kb_walk_real_route";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let base = std::env::temp_dir().join(format!("llama-rs-walk-{}", std::process::id()));
    let root = base.join("root");
    std::fs::create_dir_all(root.join("a")).unwrap();
    std::fs::create_dir_all(root.join("z")).unwrap();
    std::fs::write(root.join("z").join("f.md"), "z text").unwrap();
    std::fs::write(root.join("guide.md"), "guide text").unwrap();
    std::os::unix::fs::symlink(root.join("z"), root.join("a").join("link")).unwrap();
    std::os::unix::fs::symlink(root.join("guide.md"), root.join("latest.md")).unwrap();
    kb.ingest(llama_rs::rag::DataSource::Directory {
        path: root.clone(),
        pattern: None,
        recursive: true,
        prune: false,
    })
    .await
    .unwrap();
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    let mut sources = store.list_metadata_values("source", None).await.unwrap();
    sources.sort();
    let expected = [
        root.join("guide.md").to_string_lossy().into_owned(),
        root.join("z").join("f.md").to_string_lossy().into_owned(),
    ];
    assert_eq!(sources, expected, "each file once, by its real path");
    std::fs::remove_dir_all(&base).unwrap();
    drop_table_direct(table).await;
}

/// A pattern that only a symlink route matches still takes the file; a
/// prune never removes another loader's origin-less rows of the source;
/// deleting a directory with many files removes them all (batched).
#[cfg(unix)]
#[tokio::test]
async fn patterns_prune_and_batched_deletes() {
    let table = "test_kb_walk_pattern_prune";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let base = std::env::temp_dir().join(format!("llama-rs-pattern-{}", std::process::id()));
    let root = base.join("root");
    std::fs::create_dir_all(root.join("archive").join("v3")).unwrap();
    std::fs::write(root.join("archive").join("v3").join("x.md"), "x text").unwrap();
    std::os::unix::fs::symlink(root.join("archive").join("v3"), root.join("current")).unwrap();
    let pattern = format!("{}/current/*", root.display());
    kb.ingest(llama_rs::rag::DataSource::Directory {
        path: root.clone(),
        pattern: Some(pattern),
        recursive: true,
        prune: false,
    })
    .await
    .unwrap();
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    assert_eq!(
        store.list_metadata_values("source", None).await.unwrap(),
        [root
            .join("current")
            .join("x.md")
            .to_string_lossy()
            .into_owned()],
        "the symlink route that matches"
    );
    store.clear().await.unwrap();

    // Prune: an origin-less row of a pruned source stays.
    let many = root.join("many");
    std::fs::create_dir_all(&many).unwrap();
    for i in 0..30 {
        std::fs::write(many.join(format!("f{i:02}.md")), format!("text {i}")).unwrap();
    }
    let ingest_many = |prune: bool| {
        kb.ingest(llama_rs::rag::DataSource::Directory {
            path: many.clone(),
            pattern: None,
            recursive: true,
            prune,
        })
    };
    ingest_many(false).await.unwrap();
    let gone = many.join("f00.md");
    store
        .insert(make_doc(
            "foreign",
            9,
            Some(json!({ "source": gone.to_string_lossy() })),
        ))
        .await
        .unwrap();
    std::fs::remove_file(&gone).unwrap();
    ingest_many(true).await.unwrap();
    assert_eq!(
        store.count().await.unwrap(),
        30,
        "29 files + the origin-less row"
    );

    // A directory delete over many files.
    assert_eq!(
        kb.delete_path(&many).await.unwrap(),
        30,
        "29 file rows + origin-less"
    );
    assert_eq!(store.count().await.unwrap(), 0);
    std::fs::remove_dir_all(&base).unwrap();
    drop_table_direct(table).await;
}

/// A source index built with the default operator class (by an earlier
/// version) is replaced by the `text_pattern_ops` one.
#[tokio::test]
async fn outdated_source_index_is_rebuilt() {
    let table = "test_outdated_source_index";
    drop_table_direct(table).await;
    let store = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    store.ensure_table().await.expect("ensure_table");
    let (admin, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    admin
        .execute(
            &format!("CREATE INDEX {table}_source_idx ON {table} ((metadata->>'source'))"),
            &[],
        )
        .await
        .unwrap();
    store.ensure_indexes().await.expect("ensure_indexes");
    let definition: String = admin
        .query_one(
            &format!("SELECT pg_get_indexdef('{table}_source_idx'::regclass)"),
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert!(definition.contains("text_pattern_ops"), "{definition}");
    drop_table_direct(table).await;
}

/// A hybrid search's vector leg follows the request's `min_score`, not the
/// store's: lowering it lets vector-only candidates into the fusion. An
/// invalid file pattern is refused, never "matches nothing".
#[tokio::test]
async fn hybrid_vector_leg_follows_the_request_threshold() {
    let table = "test_kb_hybrid_threshold";
    drop_table_direct(table).await;
    let kb = kb_over(test_config_hybrid(table).with_min_similarity(0.99), true).await;
    ingest_text(&kb, "alpha beta gamma", "one").await;
    ingest_text(&kb, "delta epsilon", "two").await;
    let with = |min_score: f32| llama_rs::rag::RetrievalConfig {
        min_score,
        ..llama_rs::rag::RetrievalConfig::for_store(&kb.config().storage)
    };
    // No keyword overlap with either document: only the vector leg can
    // contribute.
    let strict = kb.retrieve("omega", Some(with(0.99))).await.unwrap();
    let open = kb.retrieve("omega", Some(with(-1.0))).await.unwrap();
    assert!(
        open.chunks.len() > strict.chunks.len(),
        "{} vs {}",
        open.chunks.len(),
        strict.chunks.len()
    );
    assert_eq!(open.chunks.len(), 2);

    let invalid = kb
        .ingest(llama_rs::rag::DataSource::Directory {
            path: std::env::temp_dir(),
            pattern: Some("[".into()),
            recursive: false,
            prune: false,
        })
        .await;
    assert!(invalid.is_err(), "an invalid pattern is refused");
    drop_table_direct(table).await;
}

/// A prune never takes an unreachable directory for a deletion: a
/// symlinked directory whose target is gone (an unmounted share) and a
/// removed subdirectory keep their chunks; a file deleted from a directory
/// that is still there is pruned.
#[cfg(unix)]
#[tokio::test]
async fn prune_keeps_unreachable_directories() {
    let table = "test_kb_prune_unreachable";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let base = std::env::temp_dir().join(format!("llama-rs-unreach-{}", std::process::id()));
    let docs = base.join("docs");
    let share = base.join("share");
    std::fs::create_dir_all(docs.join("sub")).unwrap();
    std::fs::create_dir_all(&share).unwrap();
    std::fs::write(docs.join("keep.md"), "keep text").unwrap();
    std::fs::write(docs.join("drop.md"), "drop text").unwrap();
    std::fs::write(docs.join("sub").join("s.md"), "sub text").unwrap();
    std::fs::write(share.join("n.md"), "share text").unwrap();
    std::os::unix::fs::symlink(&share, docs.join("shared")).unwrap();
    let ingest = |prune: bool| {
        kb.ingest(llama_rs::rag::DataSource::Directory {
            path: docs.clone(),
            pattern: None,
            recursive: true,
            prune,
        })
    };
    ingest(false).await.unwrap();
    assert_eq!(kb.stats().await.unwrap().document_count, 4);

    std::fs::remove_dir_all(&share).unwrap(); // the "share" is gone
    std::fs::remove_dir_all(docs.join("sub")).unwrap(); // a whole subdirectory
    std::fs::remove_file(docs.join("drop.md")).unwrap(); // one file
    let result = ingest(true).await.unwrap();
    assert!(
        result.failures.keys().any(|k| k.ends_with("shared")),
        "the dangling link is a failure: {:?}",
        result.failures
    );
    assert_eq!(
        kb.stats().await.unwrap().document_count,
        3,
        "only drop.md pruned; the share's and sub's chunks kept"
    );
    std::fs::remove_dir_all(&base).unwrap();
    drop_table_direct(table).await;
}

/// A vector index built for another configuration (a changed distance
/// metric) is only reported by `ensure_indexes` -- two processes with
/// different settings never rebuild it back and forth -- and rebuilt by
/// `reindex`, aside and swapped in; a temporary index a cut-off rebuild
/// left behind is dropped by the next check.
#[tokio::test]
async fn reconfigured_vector_index_is_rebuilt_on_request() {
    let table = "test_reconfigured_vector_index";
    drop_table_direct(table).await;
    let cosine = RagStore::connect(test_config_metric(table, DistanceMetric::Cosine))
        .await
        .expect("connect");
    cosine.ensure_table().await.expect("ensure_table");
    cosine.ensure_indexes().await.expect("ensure_indexes");
    let l2 = RagStore::connect(test_config_metric(table, DistanceMetric::L2))
        .await
        .expect("connect");
    let (admin, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let definition_sql = format!("SELECT pg_get_indexdef('{table}_embedding_idx'::regclass)");
    let oid_sql = format!("SELECT '{table}_embedding_idx'::regclass::oid");
    let before: u32 = admin.query_one(&oid_sql, &[]).await.unwrap().get(0);
    l2.ensure_indexes().await.expect("ensure_indexes");
    let after: u32 = admin.query_one(&oid_sql, &[]).await.unwrap().get(0);
    assert_eq!(before, after, "ensure_indexes only reports it");

    l2.reindex().await.expect("reindex");
    let definition: String = admin.query_one(&definition_sql, &[]).await.unwrap().get(0);
    assert!(definition.contains("vector_l2_ops"), "{definition}");
    let rebuilt: u32 = admin.query_one(&oid_sql, &[]).await.unwrap().get(0);
    assert_eq!(
        l2.reindex().await.expect("reindex"),
        llama_rs::rag::IndexState::Complete
    );
    let again: u32 = admin.query_one(&oid_sql, &[]).await.unwrap().get(0);
    assert_eq!(rebuilt, again, "as configured now: not rebuilt again");
    let temporaries: i64 = admin
        .query_one(
            // This table's indexes only: other tests make their own.
            &format!(
                "SELECT count(*) FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid \
                 WHERE i.indrelid = '{table}'::regclass AND c.relname LIKE 'llama\\_rs\\_%'"
            ),
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(temporaries, 0, "the swap left no temporary index");

    // A cut-off rebuild's leftover (the hashed staging name) is dropped.
    let qualified = format!("{table}_embedding_idx");
    let hash = qualified
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    let leftover = format!("llama_rs_n_{hash:016x}");
    admin
        .execute(
            &format!("CREATE INDEX {leftover} ON {table} ((metadata->>'x'))"),
            &[],
        )
        .await
        .unwrap();
    l2.ensure_indexes().await.expect("ensure_indexes");
    let present: bool = admin
        .query_one(
            &format!("SELECT to_regclass('{leftover}') IS NOT NULL"),
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert!(!present, "the leftover was dropped");
    drop_table_direct(table).await;
}

/// With the index type switched to `none`, the old vector index is only
/// reported, and `reindex` drops it.
#[tokio::test]
async fn reindex_drops_a_vector_index_no_longer_configured() {
    let table = "test_reindex_drops_obsolete";
    drop_table_direct(table).await;
    let hnsw = RagStore::connect(test_config(table))
        .await
        .expect("connect");
    hnsw.ensure_table().await.expect("ensure_table");
    hnsw.ensure_indexes().await.expect("ensure_indexes");
    let mut none = test_config(table);
    none.embeddings.index_type = "none".to_string();
    let none = RagStore::connect(none).await.expect("connect");
    let (admin, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let exists_sql = format!("SELECT to_regclass('{table}_embedding_idx') IS NOT NULL");
    none.ensure_indexes().await.expect("ensure_indexes");
    let exists: bool = admin.query_one(&exists_sql, &[]).await.unwrap().get(0);
    assert!(exists, "only reported");
    none.reindex().await.expect("reindex");
    let exists: bool = admin.query_one(&exists_sql, &[]).await.unwrap().get(0);
    assert!(!exists, "dropped by reindex");
    drop_table_direct(table).await;
}

/// A prune never takes an empty directory (an unmounted share's mount
/// point) for its files' deletion.
#[tokio::test]
async fn prune_keeps_files_of_an_empty_directory() {
    let table = "test_kb_prune_empty_mount";
    drop_table_direct(table).await;
    let kb = kb_over(test_config(table), true).await;
    let base = std::env::temp_dir().join(format!("llama-rs-mount-{}", std::process::id()));
    let mount = base.join("mnt");
    std::fs::create_dir_all(&mount).unwrap();
    std::fs::write(base.join("top.md"), "top text").unwrap();
    std::fs::write(mount.join("a.md"), "share text").unwrap();
    let ingest = |prune: bool| {
        kb.ingest(llama_rs::rag::DataSource::Directory {
            path: base.clone(),
            pattern: None,
            recursive: true,
            prune,
        })
    };
    ingest(false).await.unwrap();
    assert_eq!(kb.stats().await.unwrap().document_count, 2);
    std::fs::remove_file(mount.join("a.md")).unwrap(); // the share "unmounted"
    ingest(true).await.unwrap();
    assert_eq!(
        kb.stats().await.unwrap().document_count,
        2,
        "the empty mount point's file is kept"
    );
    std::fs::remove_dir_all(&base).unwrap();
    drop_table_direct(table).await;
}

/// Every store index the configuration no longer has is reported and
/// dropped by `reindex` -- the GIN index once the store is not hybrid --
/// and a cut-off rebuild's temporary index is dropped even when its index
/// is no longer configured.
#[tokio::test]
async fn reindex_drops_every_index_no_longer_configured() {
    let table = "test_reindex_drops_gin";
    drop_table_direct(table).await;
    let hybrid = RagStore::connect(test_config_hybrid(table))
        .await
        .expect("connect");
    hybrid.ensure_table().await.expect("ensure_table");
    hybrid.ensure_indexes().await.expect("ensure_indexes");
    let mut plain = test_config(table);
    plain.embeddings.index_type = "none".to_string();
    let plain = RagStore::connect(plain).await.expect("connect");
    let (admin, connection) = tokio_postgres::connect(&test_db_url(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    // A leftover staging copy of the vector index (a cut-off rebuild).
    let qualified = format!("{table}_embedding_idx");
    let hash = qualified
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    let leftover = format!("llama_rs_n_{hash:016x}");
    admin
        .execute(
            &format!("CREATE INDEX {leftover} ON {table} ((metadata->>'y'))"),
            &[],
        )
        .await
        .unwrap();
    let exists = |name: String| {
        let admin = &admin;
        async move {
            admin
                .query_one(&format!("SELECT to_regclass('{name}') IS NOT NULL"), &[])
                .await
                .unwrap()
                .get::<_, bool>(0)
        }
    };
    plain.ensure_indexes().await.expect("ensure_indexes");
    assert!(
        exists(format!("{table}_content_tsv_idx")).await,
        "only reported"
    );
    assert!(
        !exists(leftover.clone()).await,
        "a leftover is dropped by any check"
    );
    plain.reindex().await.expect("reindex");
    assert!(
        !exists(format!("{table}_content_tsv_idx")).await,
        "GIN dropped"
    );
    assert!(
        !exists(format!("{table}_embedding_idx")).await,
        "vector index dropped"
    );
    assert!(
        exists(format!("{table}_source_idx")).await,
        "the source index stays"
    );
    drop_table_direct(table).await;
}
