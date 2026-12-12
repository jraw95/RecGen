#include "recgen.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace recgen {

using std::string;
using std::to_string;
using std::vector;

static void check(bool valid, const string & message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

file::file(const string & filename) : path(filename) {
    ggml_context * ctx = nullptr;
    meta.reset(gguf_init_from_file(path.c_str(), {true, &ctx}));
    tensors.reset(ctx);
    check(meta && tensors, "Cannot load GGUF");
    for (auto t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        by_name.emplace(t->name, t);
    }
    int id = gguf_find_key(meta.get(), "general.architecture");
    check(id >= 0 && gguf_get_kv_type(meta.get(), id) == GGUF_TYPE_STRING &&
          string(gguf_get_val_str(meta.get(), id)) == "nanbeige_recgen", "Expected nanbeige_recgen");
}

static int key_id(gguf_context * meta, const string & key, gguf_type type) {
    int id = gguf_find_key(meta, ("nanbeige_recgen." + key).c_str());
    check(id >= 0 && gguf_get_kv_type(meta, id) == type, "Invalid metadata: " + key);
    return id;
}

int file::integer(const string & key) const {
    int value = gguf_get_val_u32(meta.get(), key_id(meta.get(), key, GGUF_TYPE_UINT32));
    check(value >= 0, "Invalid value: " + key);
    return value;
}

float file::real(const string & key) const {
    return gguf_get_val_f32(meta.get(), key_id(meta.get(), key, GGUF_TYPE_FLOAT32));
}

tokens file::indices(const string & key) const {
    auto m = meta.get();
    if (gguf_find_key(m, ("nanbeige_recgen." + key).c_str()) < 0) {
        return {};
    }
    int id = key_id(m, key, GGUF_TYPE_ARRAY);
    check(gguf_get_arr_type(m, id) == GGUF_TYPE_INT32, "Invalid array: " + key);
    auto p = static_cast<const int32_t *>(gguf_get_arr_data(m, id));
    return tokens(p, p + gguf_get_arr_n(m, id));
}

tensor file::find(const string & key, bool required) const {
    auto entry = by_name.find(key);
    auto t = entry == by_name.end() ? nullptr : entry->second;
    check(t || !required, "Missing tensor: " + key);
    return t;
}

static ggml_type target_type(tensor t, bool mixed) {
    string name = t->name;
    bool vocab = name == "token_embd.weight" || name == "dec_embd.weight" || name == "output.weight";
    bool proj = name.find(".self_attn.") != string::npos || name.find(".mlp.") != string::npos;
    if ((!vocab && !proj) || ggml_n_dims(t) != 2) {
        return t->type;
    }
    // Protect the vocabulary, attention values and FFN contractions in the mixed preset.
    bool sensitive = vocab || name.find(".v_proj.") != string::npos || name.find(".down_proj.") != string::npos;
    if (mixed && t->ne[0] % 256 == 0) {
        return sensitive ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K;
    }
    return t->ne[0] % 32 == 0 ? GGML_TYPE_Q8_0 : t->type;
}

void file::quantize(const string & output, const string & format) const {
    check(format == "q4_k_m" || format == "q8_0", "Expected q4_k_m or q8_0");
    check(!std::filesystem::exists(output) || !std::filesystem::equivalent(output, path), "Refusing to overwrite input");
    gguf_context_ptr dst(gguf_init_empty());
    gguf_set_kv(dst.get(), meta.get());
    gguf_set_val_u32(dst.get(), "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(dst.get(), "general.file_type", format == "q4_k_m" ?
            LLAMA_FTYPE_MOSTLY_Q4_K_M : LLAMA_FTYPE_MOSTLY_Q8_0);
    vector<tensor> src;
    for (int i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
        auto t = find(gguf_get_tensor_name(meta.get(), i));
        src.push_back(t);
        gguf_add_tensor(dst.get(), t);
        gguf_set_tensor_type(dst.get(), t->name, target_type(t, format == "q4_k_m"));
    }
    std::ifstream in(path, std::ios::binary);
    std::ofstream out(output, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    vector<char> header(gguf_get_meta_size(dst.get()));
    gguf_get_meta_data(dst.get(), header.data());
    out.write(header.data(), header.size());
    for (size_t i = 0; i < src.size(); ++i) {
        auto t = src[i];
        auto type = gguf_get_tensor_type(dst.get(), i);
        in.seekg(gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), i));
        out.seekp(header.size() + gguf_get_tensor_offset(dst.get(), i));
        const int64_t width = t->ne[0], batch = std::min<int64_t>(256, ggml_nrows(t));
        vector<char> raw(batch * t->nb[1]), packed(batch * ggml_row_size(type, width));
        vector<float> values(batch * width);
        for (int64_t start = 0; start < ggml_nrows(t); start += batch) {
            auto n = std::min(batch, ggml_nrows(t) - start);
            in.read(raw.data(), n * t->nb[1]);
            if (t->type == type) {
                out.write(raw.data(), n * t->nb[1]);
                continue;
            }
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(values.data(), raw.data(), n * t->nb[1]);
            } else {
                auto convert = ggml_get_type_traits(t->type)->to_float;
                check(convert != nullptr, "Unsupported input dtype");
                convert(raw.data(), values.data(), n * width);
            }
            auto size = ggml_quantize_chunk(type, values.data(), packed.data(), 0, n, width, nullptr);
            out.write(packed.data(), size);
        }
    }
    size_t alignment = gguf_get_alignment(dst.get());
    for (size_t n = size_t(out.tellp()) % alignment; n && n < alignment; ++n) {
        out.put(0);
    }
    out.close();
}

stack::stack(const file & f, ggml_context * ctx, const string & label, int capacity) : name(label) {
    string key = label == "enc" ? "encoder_" : "decoder_";
    count = f.integer(label == "early" ? "early_token_layers" : key + "n_layer");
    physical = f.integer(label == "early" ? "early_n_layer_phys" : key + "n_layer_phys");
    dim = f.integer(key + "dim");
    heads = f.integer(key + "n_head");
    kv_heads = f.integer(key + "n_head_kv");
    width = f.integer(key + "head_dim");
    rotary = f.integer(key + "rotary_dim");
    loop = f.integer(key + "loop_norm_every");
    theta = f.real(key + "rope_theta");
    eps = f.real(key + "eps");
    auto globals = f.indices(key + "global_layers");
    int window = f.integer(key + "sliding_window");
    check(count <= 128 && (!count ? label == "early" : (physical > 0 && physical <= count)) && dim && heads && kv_heads &&
          heads % kv_heads == 0 && rotary && rotary % 2 == 0 && rotary <= width && width % 4 == 0 && capacity > 0,
          "Invalid transformer geometry: " + name);
    for (int i = 0; i < count; ++i) {
        int win = std::find(globals.begin(), globals.end(), i) == globals.end() ? window : 0;
        int length = label == "enc" && win ? std::min(capacity, win) : capacity;
        auto k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, kv_heads, length);
        layers.push_back({k, ggml_dup_tensor(ctx, k), win});
    }
}

size_t stack::bytes(int positions) const {
    size_t result = 0;
    for (auto & slot : layers) {
        result += 2 * slot.k->nb[2] * std::min<int64_t>(positions, slot.k->ne[2]);
    }
    return result;
}

runtime::runtime(const file & model, int limit, int threads, const string & device) :
    f(model), state(ggml_init({4 << 20, nullptr, true})), taps(f.indices("encoder_tap_layers")),
    eps(f.real("eps")), chunk(f.integer("chunk_size")), overlap(f.integer("decoder_overlap_width")),
    prefix(f.integer("converter_prefix_len")), vocab(f.integer("vocab_size")), drafts(f.integer("mtp_draft_steps")),
    capacity(limit), enc(f, state.get(), "enc", limit), early(f, state.get(), "early", overlap + chunk - 1),
    dec(f, state.get(), "dec", prefix + overlap + chunk - 1) {
    check((taps.empty() || prefix % taps.size() == 0) && chunk >= 2 && overlap <= 1 && prefix && vocab && drafts < chunk && drafts <= 3,
          "Invalid chunk or vocabulary dimensions");
    backend.reset(ggml_backend_init_by_name(device.c_str(), nullptr));
    check(bool(backend), "Unavailable backend: " + device);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (set_threads) {
        set_threads(backend.get(), threads);
    }
    allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
    top = ggml_new_tensor_1d(state.get(), GGML_TYPE_F32, enc.dim);
    for (int i : taps) {
        check(i >= 0 && i < enc.count, "Invalid tap");
        hidden.push_back(ggml_dup_tensor(state.get(), top));
    }
    memory.reset(ggml_backend_alloc_ctx_tensors(state.get(), backend.get()));
    weights.reset(ggml_backend_alloc_ctx_tensors(f.tensors.get(), backend.get()));
    check(memory && weights, "Failed to allocate weights or KV");
    ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream in(f.path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    vector<char> buf(4 << 20);
    for (int i = 0; i < gguf_get_n_tensors(f.meta.get()); ++i) {
        auto t = f.find(gguf_get_tensor_name(f.meta.get(), i));
        in.seekg(gguf_get_data_offset(f.meta.get()) + gguf_get_tensor_offset(f.meta.get(), i));
        weight_bytes += ggml_nbytes(t);
        for (size_t start = 0; start < ggml_nbytes(t); start += buf.size()) {
            size_t n = std::min(buf.size(), ggml_nbytes(t) - start);
            in.read(buf.data(), n);
            ggml_backend_tensor_set(t, buf.data(), start, n);
        }
    }
    embed = f.find("dec_embd.weight", false);
    if (!embed) {
        embed = f.find("token_embd.weight");
    }
    check(embed->ne[1] == vocab && embed->ne[0] == dec.dim && f.find("output.weight")->ne[1] == vocab,
          "Incompatible embedding or output dimensions");
}

// A graph owns temporary tensor descriptors. Weights, KV and encoder taps
// are backend tensors that survive graph allocation and speculative rollback.
class graph {
    runtime & r;
    const file & f;
    ggml_context_ptr ctx;
    ggml_cgraph * gf;
    vector<std::pair<tensor, vector<char>>> inputs;
public:
    ggml_context * c;
    explicit graph(runtime & model) : r(model), f(model.f),
        ctx(ggml_init({8 << 20, nullptr, true})), gf(ggml_new_graph_custom(ctx.get(), 8192, false)), c(ctx.get()) {}

    template<class T>
    tensor input(ggml_type type, const vector<T> & values, int rows = 1) {
        auto x = ggml_new_tensor_2d(c, type, values.size() / rows, rows);
        ggml_set_input(x);
        auto ptr = reinterpret_cast<const char *>(values.data());
        inputs.emplace_back(x, vector<char>(ptr, ptr + values.size() * sizeof(T)));
        return x;
    }

    void save(tensor x, tensor dst) {
        ggml_build_forward_expand(gf, ggml_cpy(c, x, dst));
    }

    vector<float> run(tensor out = nullptr) {
        if (out) {
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);
        }
        check(ggml_gallocr_alloc_graph(r.allocator.get(), gf), "Graph allocation failed");
        for (auto & item : inputs) {
            ggml_backend_tensor_set(item.first, item.second.data(), 0, item.second.size());
        }
        check(ggml_backend_graph_compute(r.backend.get(), gf) == GGML_STATUS_SUCCESS, "Graph evaluation failed");
        vector<float> result;
        if (out) {
            result.resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        }
        return result;
    }

    tensor linear(tensor x, const string & name) {
        auto w = f.find(name + ".weight");
        check(w->ne[0] == x->ne[0], "Invalid linear input: " + name);
        auto y = ggml_mul_mat(c, w, x);
        auto bias = f.find(name + ".bias", false);
        return bias ? ggml_add(c, y, bias) : y;
    }

    tensor norm(tensor x, const string & name, float eps) {
        return ggml_mul(c, ggml_rms_norm(c, x, eps), f.find(name + ".weight"));
    }

    tensor swiglu(tensor x, const string & name) {
        auto gate = ggml_silu(c, linear(x, name + ".gate_proj"));
        return linear(ggml_mul(c, gate, linear(x, name + ".up_proj")), name + ".down_proj");
    }

    tensor cat(tensor a, tensor b, int axis = 1) {
        return a && b ? ggml_concat(c, a, b, axis) : (a ? a : b);
    }

    tensor rows(tensor table, const tokens & ids) {
        return ggml_get_rows(c, table, input(GGML_TYPE_I32, ids));
    }

    tensor prefix() {
        auto start = f.find("start_latent");
        if (r.taps.empty()) {
            auto x = linear(r.position ? r.top : start, "converter.proj");
            return ggml_reshape_2d(c, x, r.dec.dim, r.prefix);
        }
        tensor result = nullptr;
        for (size_t i = 0; i < r.taps.size(); ++i) {
            auto x = norm(r.position ? r.hidden[i] : start, "converter.tap_norms." + to_string(i), r.eps);
            x = linear(x, "converter.tap_projs." + to_string(i));
            result = cat(result, ggml_reshape_2d(c, x, r.dec.dim, r.prefix / r.taps.size()));
        }
        return result;
    }

    tensor lift(tensor x) {
        if (!f.find("adapter.proj.weight", false)) {
            return x;
        }
        auto unit = ggml_rms_norm(c, x, r.eps);
        auto y = linear(ggml_mul(c, unit, f.find("adapter.norm.weight")), "adapter.proj");
        return f.find("adapter.gate_proj.weight", false) ? ggml_add(c, y, swiglu(unit, "adapter")) : y;
    }

    tensor transform(tensor x, const stack & s, int past) {
        if (!s.count) {
            return x;
        }
        int n = x->ne[1];
        tokens positions(n);
        std::iota(positions.begin(), positions.end(), past);
        auto pos = input(GGML_TYPE_I32, positions);
        std::unordered_map<int, tensor> masks;
        for (int i = 0; i < s.count; ++i) {
            auto & slot = s.layers[i];
            string layer = s.name + "." + to_string(i % s.physical);
            string attn = layer + ".self_attn.";
            auto h = norm(x, layer + ".input_layernorm", s.eps);
            auto project = [&](const string & key, int heads) {
                auto p = linear(h, attn + key + "_proj");
                p = ggml_reshape_3d(c, p, s.width, heads, n);
                if (key == "v") {
                    return p;
                }
                if (f.find(attn + key + "_norm.weight", false)) {
                    p = norm(p, attn + key + "_norm", s.eps);
                }
                return ggml_rope_ext(c, p, pos, nullptr, s.rotary, GGML_ROPE_TYPE_NEOX,
                                     0, s.theta, 1, 0, 1, 0, 0);
            };
            auto q = project("q", s.heads);
            // Encoder updates are single rows. Absolute RoPE positions make
            // attention independent of the order of slots in the ring.
            int cap = slot.k->ne[2], offset = past % cap, length = std::min(past + n, cap);
            check(offset + n <= cap && (s.name == "enc" || past + n <= cap), "KV overflow");
            auto update = [&](tensor cache, tensor current) {
                auto view = [&](int start, int count) {
                    return ggml_view_3d(c, cache, s.width, s.kv_heads, count,
                                        cache->nb[1], cache->nb[2], start * cache->nb[2]);
                };
                save(current, view(offset, n));
                return ggml_permute(c, view(0, length), 0, 2, 1, 3);
            };
            auto k = update(slot.k, project("k", s.kv_heads));
            auto v = update(slot.v, project("v", s.kv_heads));
            auto & mask = masks[slot.window];
            if (!mask && (n > 1 || (slot.window && length > slot.window))) {
                vector<ggml_fp16_t> values(length * n);
                for (int row = 0; row < n; ++row) {
                    for (int j = 0; j < length; ++j) {
                        int age = past + row - j;
                        if (age < 0 || (slot.window && age >= slot.window)) {
                            values[row * length + j] = ggml_fp32_to_fp16(-INFINITY);
                        }
                    }
                }
                mask = input(GGML_TYPE_F16, values, n);
            }
            q = ggml_permute(c, q, 0, 2, 1, 3);
            auto y = ggml_flash_attn_ext(c, q, k, v, mask, 1.0f / std::sqrt(float(s.width)), 0, 0);
            y = ggml_reshape_2d(c, y, s.width * s.heads, n);
            x = ggml_add(c, x, linear(y, attn + "o_proj"));
            h = norm(x, layer + ".post_attention_layernorm", s.eps);
            x = ggml_add(c, x, swiglu(h, layer + ".mlp"));
            if (s.loop && (i + 1) % s.loop == 0 && i + 1 < s.count) {
                x = norm(x, s.name + ".loop_norm", s.eps);
            }
            if (s.name == "enc") {
                if (i == s.count - 1) {
                    x = norm(x, "enc.norm", s.eps);
                }
                for (size_t j = 0; j < r.taps.size(); ++j) {
                    if (r.taps[j] == i) {
                        save(x, r.hidden[j]);
                    }
                }
            }
        }
        return x;
    }
};

void runtime::commit(const tokens & block) {
    check(position < capacity && int(block.size()) == chunk, "Invalid commit or context full");
    graph g(*this);
    auto x = g.rows(f.find("token_embd.weight"), block);
    x = ggml_reshape_1d(g.c, x, ggml_nelements(x));
    if (f.find("chunker.proj.weight", false)) {
        x = g.norm(x, "chunker.in_norm", eps);
        x = g.norm(g.linear(x, "chunker.proj"), "chunker.out_norm", eps);
    }
    g.save(g.transform(x, enc, position), top);
    g.run();
    ++position;
    last = block.back();
}

vector<float> runtime::decode(int offset, const tokens & input) {
    graph g(*this);
    tensor raw = nullptr;
    if (!offset && overlap) {
        raw = last < 0 ? f.find("start_overlap_embed") : g.rows(embed, {last});
    }
    if (!input.empty()) {
        raw = g.cat(raw, g.rows(embed, input));
    }
    int past = offset ? overlap + offset - 1 : 0;
    auto lifted = raw ? g.lift(g.transform(raw, early, past)) : nullptr;
    auto x = offset ? lifted : g.cat(g.prefix(), lifted);
    x = g.transform(x, dec, offset ? prefix + past : 0);
    if (!offset) {
        int start = prefix + overlap - 1;
        x = ggml_view_2d(g.c, x, dec.dim, x->ne[1] - start, x->nb[1], start * x->nb[1]);
    }
    return g.run(g.linear(g.norm(x, "output_norm", eps), "output"));
}

tokens runtime::draft(int n) {
    graph g(*this);
    auto z = position ? top : f.find("start_latent");
    auto e = last < 0 ? f.find(overlap ? "start_overlap_embed" : "mtp.start_emb") : g.rows(embed, {last});
    tensor batch = nullptr;
    for (int i = 0; i < n; ++i) {
        string head = "mtp.boundary_heads." + to_string(i);
        auto in = g.cat(g.norm(z, head + ".base_norm", eps), g.norm(e, head + ".emb_norm", eps), 0);
        auto base = f.find(head + ".base_proj.weight", false) ? g.linear(z, head + ".base_proj") : z;
        batch = g.cat(batch, ggml_add(g.c, base, g.swiglu(in, head)));
    }
    auto logits = g.run(g.linear(batch, "output"));
    tokens ids;
    for (int i = 0; i < n; ++i) {
        auto row = logits.data() + i * vocab;
        ids.push_back(std::max_element(row, row + vocab) - row);
    }
    return ids;
}

} // namespace recgen
