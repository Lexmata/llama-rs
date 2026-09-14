## Clean Room Policy

Since v0.2.0, all new code is written clean room. Do NOT read, inspect, grep, or reference the llama.cpp source code (or any other inference engine source) for implementation guidance. Design from our own GGUF/SafeTensors inspection, model cards, published papers, and first-principles reasoning. This applies to all model support, backend ops, and format parsing.

## Model Support Completeness

A new model support branch is never complete with CPU inference alone. Both CPU and GPU (CUDA) inference must work before the branch is considered done. CPU-only model support is a work-in-progress, not a deliverable.
