#pragma once

#include "ggml-cpp.h"
#include "llama.h"

#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace recgen {

using tokens = std::vector<int32_t>;
using tensor = ggml_tensor *;

struct file {
    gguf_context_ptr meta;
    ggml_context_ptr tensors;
    std::string path;
    std::unordered_map<std::string, tensor> by_name;
    explicit file(const std::string & path);
    int integer(const std::string & key) const;
    float real(const std::string & key) const;
    tokens indices(const std::string & key) const;
    tensor find(const std::string & key, bool required = true) const;
    void quantize(const std::string & output, const std::string & format) const;
};

struct stack {
    struct layer { tensor k, v; int window; };
    std::string name;
    int count, physical, dim, heads, kv_heads, width, rotary, loop, row_limit;
    float theta, eps;
    std::vector<layer> layers;
    stack(const file & f, ggml_context * ctx, const std::string & name, int capacity, ggml_type type, int batch = 1);
    size_t bytes(int positions) const;
    size_t allocated_bytes() const;
};

struct prediction {
    tokens drafts, ids;
    std::vector<float> logits;
};

class graph;

class runtime {
    friend class graph;
    const file & f;
    ggml_backend_ptr backend, cpu;
    ggml_backend_buffer_ptr weights, host_embedding;
    ggml_context_ptr state;
    ggml_backend_buffer_ptr memory;
    tensor embed, top, local_cache;
    tokens taps;
    std::vector<tensor> hidden;
    int last = -1, active = 0, committed = 0;
    using decode_key = std::tuple<int, int, int, int, bool>;
    std::map<decode_key, std::unique_ptr<graph>> decoders;
    std::map<std::pair<int, bool>, std::unique_ptr<graph>> proposers;
    std::unique_ptr<graph> single, prefill;
    float eps;
public:
    const int chunk, overlap, prefix, vocab, drafts, capacity, batch_chunks;
    stack enc, early, dec;
    int position = 0;
    size_t weight_bytes = 0, host_bytes = 0, graph_builds = 0, graph_runs = 0, readback_bytes = 0;
    int max_splits = 0;
    size_t local_capacity_bytes() const { return ggml_nbytes(local_cache); }
    const char * device_name() const { return ggml_backend_name(backend.get()); }
    runtime(const file & f, int capacity, int threads, const std::string & device,
            ggml_type kv_type = GGML_TYPE_F16, int batch = 256, bool cpu_embd = false);
    ~runtime();
    void commit(const tokens & block);
    void commit_batch(const tokens & blocks);
    void reset() { position = 0; last = -1; active = 0; committed = 0; }
    // Select the prefix after a chunk in the most recent batch for teacher forcing.
    void select_chunk(int index, int token);
    // Populate local KV for a partial prompt without computing the output projection.
    void prime(const tokens & input);
    // At offset zero, prepend the latent prefix and overlap. Otherwise input
    // starts with y[offset-1]. Reusing an earlier offset rolls back drafts.
    // candidates: 0 = full logits, 1 = greedy IDs, >1 = top-k IDs and scores.
    const prediction & decode(int offset, const tokens & input, int candidates = 0, int draft_count = 0);
};

} // namespace recgen
