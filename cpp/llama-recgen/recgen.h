#pragma once

#include "ggml-cpp.h"
#include "llama.h"

#include <cstdint>
#include <string>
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
    int count, physical, dim, heads, kv_heads, width, rotary, loop;
    float theta, eps;
    std::vector<layer> layers;
    stack(const file & f, ggml_context * ctx, const std::string & name, int capacity);
    size_t bytes(int positions) const;
};

class graph;

class runtime {
    friend class graph;
    const file & f;
    ggml_backend_ptr backend;
    ggml_backend_buffer_ptr weights;
    ggml_gallocr_ptr allocator;
    ggml_context_ptr state;
    ggml_backend_buffer_ptr memory;
    tensor embed, top;
    tokens taps;
    std::vector<tensor> hidden;
    int last = -1;
    float eps;
public:
    const int chunk, overlap, prefix, vocab, drafts, capacity;
    stack enc, early, dec;
    int position = 0;
    size_t weight_bytes = 0;
    runtime(const file & f, int capacity, int threads, const std::string & device);
    void commit(const tokens & block);
    tokens draft(int n);
    // At offset zero, prepend the latent prefix and overlap. Otherwise input
    // starts with y[offset-1]. Reusing an earlier offset rolls back drafts.
    std::vector<float> decode(int offset, const tokens & input);
};

} // namespace recgen
