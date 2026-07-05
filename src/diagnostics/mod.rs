//! Model profile diagnostics.
//!
//! Given a GGUF or SafeTensors model file, compare its tensor inventory
//! and metadata against a declarative architecture profile and report
//! the deltas. The tool operates purely on tensor *descriptors*
//! (name, shape, dtype) and metadata — tensor data is never read, so
//! the classifier runs in milliseconds even on 50 GB files.
//!
//! The diagnostic path is independent of `ModelLoader`: a broken
//! loader must not block diagnostics. Profile ↔ loader consistency is
//! enforced by CI fixture tests.

pub mod compare;
pub mod error;
pub mod generate;
pub mod model_source;
pub mod profile;
pub mod render;
pub mod report;
pub mod shape;
pub mod types;

pub use compare::{ReportContext, compare};
pub use error::DiagnosticError;
pub use generate::generate_profile;
pub use model_source::{GgufSource, ModelSource, SafetensorsSource};
pub use profile::{
    Profile, SymbolSource, find_profile_for_architecture, list_builtin_profile_names,
    load_builtin_profile, load_profile_file,
};
pub use render::{MAX_TENSOR_LIST, render_json, render_text};
pub use report::{
    ArchitectureInfo, DiagnosticReport, FormatInfo, Hypothesis, HypothesisTriggers, MetadataDelta,
    MetadataDeltas, MissingTensor, ProfileRef, ResolvedSymbol, SCHEMA_VERSION,
    ShapeComparisonSkipped, ShapeMismatch, Summary, TensorPattern, UnexpectedTensor, Verdict,
    Warning,
};
pub use shape::{ShapeExpr, SymbolTable};
pub use types::{MetadataBundle, MetadataValue, TensorDtype, TensorInventory, TensorRecord};
