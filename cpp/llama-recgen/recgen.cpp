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

static ggml_type target_type(tensor t, const string & format) {
    const string name = t->name;
    const bool vocab = name == "token_embd.weight" || name == "dec_embd.weight" || name == "output.weight";
    const bool body = name.rfind("enc.", 0) == 0 || name.rfind("dec.", 0) == 0;
    const bool mtp = name.rfind("mtp.", 0) == 0 && name.find("_heads.") != string::npos;
    const bool early = name.rfind("early.", 0) == 0;
    if (ggml_n_dims(t) != 2 || !(vocab || body || early || mtp) || t->ne[0] % 32) {
        return t->type;
    }
    if (format == "q8_0" || (early && format == "q4_k_pro") || t->ne[0] % 256) {
        return GGML_TYPE_Q8_0;
    }
    if (early) {
        return GGML_TYPE_Q5_K;
    }
    if (vocab) {
        return GGML_TYPE_Q6_K;
    }
    if (format == "q4_k_pro") {
        if (mtp) {
            return GGML_TYPE_Q8_0;
        }
        if (name.find(".v_proj.") != string::npos || name.find(".down_proj.") != string::npos) {
            return GGML_TYPE_Q5_K;
        }
    }
    return GGML_TYPE_Q4_K;
}

void file::quantize(const string & output, const string & format) const {
    check(format == "q4_k_m" || format == "q4_k_pro" || format == "q8_0", "Expected q4_k_m, q4_k_pro or q8_0");
    check(!std::filesystem::exists(output) || !std::filesystem::equivalent(output, path), "Refusing to overwrite input");
    gguf_context_ptr dst(gguf_init_empty());
    gguf_set_kv(dst.get(), meta.get());
    gguf_set_val_u32(dst.get(), "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(dst.get(), "general.file_type", format != "q8_0" ?
            LLAMA_FTYPE_MOSTLY_Q4_K_M : LLAMA_FTYPE_MOSTLY_Q8_0);
    vector<tensor> src;
    for (int i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
        auto t = find(gguf_get_tensor_name(meta.get(), i));
        src.push_back(t);
        gguf_add_tensor(dst.get(), t);
        gguf_set_tensor_type(dst.get(), t->name, target_type(t, format));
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

// Match FATTN_KQ_STRIDE without including backend-specific headers.
static constexpr int kv_stride = 256;

static int padded(int64_t length) {
    check(length > 0 && length <= INT32_MAX - kv_stride + 1, "Invalid KV length");
    return GGML_PAD(length, kv_stride);
}

static int bucket_size(int length, int capacity) {
    int64_t size = kv_stride;
    while (size < length) {
        size *= 2;
    }
    return std::min<int64_t>(size, padded(capacity));
}

stack::stack(const file & f, ggml_context * ctx, const string & label, int capacity, ggml_type type, int batch) :
        name(label), row_limit(capacity) {
    string key = label == "enc" ? "encoder_" : "decoder_";
    count = f.integer(label == "early" ? "early_token_layers" : key + "n_layer");
    physical = f.integer(label == "early" ? "early_n_layer_phys" : key + "n_layer_phys");
    // Older exporters sometimes wrote the deep decoder count for the early stack.
    if (label == "early") {
        physical = std::min(count, physical);
        // A looped early stack may have fewer distinct weights than logical layers.
        int shared = f.integer("decoder_n_layer_phys");
        if (shared > 0 && shared < physical && !f.find("early." + to_string(shared) + ".input_layernorm.weight", false)) {
            physical = shared;
        }
    }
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
    check(!count || width % ggml_blck_size(type) == 0, "KV type incompatible with head dimension: " + name);
    check(batch > 0, "Invalid batch size");
    for (int i = 0; i < count; ++i) {
        int win = std::find(globals.begin(), globals.end(), i) == globals.end() ? window : 0;
        if (label != "enc") {
            // Both local stacks share one allocation after backend selection.
            layers.push_back({nullptr, nullptr, win});
            continue;
        }
        // Keep W-1 old rows until every query in the new batch has attended.
        int length = padded(win ? std::min<int64_t>(capacity, int64_t(win) + batch - 1) : capacity);
        // Flatten heads in storage so ROPE -> VIEW -> SET_ROWS stays consecutive.
        auto k = ggml_new_tensor_2d(ctx, type, int64_t(width) * kv_heads, length);
        layers.push_back({k, ggml_dup_tensor(ctx, k), win});
    }
}

size_t stack::bytes(int positions) const {
    size_t result = 0;
    for (auto & slot : layers) {
        int used = name == "enc" && slot.window ? std::min(positions, slot.window) : positions;
        result += 2 * slot.k->nb[1] * std::min<int64_t>(used, slot.k->ne[1]);
    }
    return result;
}

size_t stack::allocated_bytes() const {
    size_t result = 0;
    for (auto & slot : layers) {
        result += 2 * ggml_nbytes(slot.k);
    }
    return result;
}

static ggml_backend_t select_backend(const string & name) {
    if (name != "auto") {
        return ggml_backend_init_by_name(name.c_str(), nullptr);
    }
    for (auto type : {GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU, GGML_BACKEND_DEVICE_TYPE_CPU}) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == type) {
                if (auto backend = ggml_backend_dev_init(dev, nullptr)) {
                    return backend;
                }
            }
        }
    }
    return nullptr;
}

runtime::runtime(const file & model, int limit, int threads, const string & device, ggml_type kv_type,
                 int batch, bool cpu_embd) :
    f(model), state(ggml_init({4 << 20, nullptr, true})), taps(f.indices("encoder_tap_layers")),
    eps(f.real("eps")), chunk(f.integer("chunk_size")), overlap(f.integer("decoder_overlap_width")),
    prefix(f.integer("converter_prefix_len")), vocab(f.integer("vocab_size")), drafts(f.integer("mtp_draft_steps")),
    capacity(limit), batch_chunks(std::min(limit, batch)), enc(f, state.get(), "enc", limit, kv_type, batch_chunks),
    early(f, state.get(), "early", overlap + chunk - 1, GGML_TYPE_F16),
    dec(f, state.get(), "dec", prefix + overlap + chunk - 1, GGML_TYPE_F16) {
    check((taps.empty() || prefix % taps.size() == 0) && chunk >= 2 && overlap <= 1 && prefix && vocab && drafts < chunk && drafts <= 3,
          "Invalid chunk or vocabulary dimensions");
    backend.reset(select_backend(device));
    check(bool(backend), "Unavailable backend: " + device);
    auto dev = ggml_backend_get_device(backend.get());
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        cpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        check(bool(cpu), "CPU fallback unavailable");
    }
    // Keep the explicit CPU F32 reference path. Local GPU attention always uses F16.
    const auto local_type = !cpu && kv_type == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
    const int64_t width = int64_t(dec.width) * dec.kv_heads;
    const int64_t live = 2LL * early.count * early.row_limit + 2LL * dec.count * dec.row_limit;
    // SET_ROWS only writes live slots. Each attention view can read a full stride
    // because its causal mask hides all following slots and the shared zero tail.
    local_cache = ggml_new_tensor_2d(state.get(), local_type, width, live + padded(dec.row_limit) - dec.row_limit);
    size_t offset = 0;
    auto allocate_local = [&](stack & s) {
        auto view = [&]() {
            auto t = ggml_view_2d(state.get(), local_cache, width, padded(s.row_limit), local_cache->nb[1], offset);
            offset += s.row_limit * local_cache->nb[1];
            return t;
        };
        for (auto & slot : s.layers) {
            slot.k = view();
            slot.v = view();
        }
    };
    allocate_local(early);
    allocate_local(dec);
    auto host = cpu ? cpu.get() : backend.get();
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(host));
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (set_threads) {
        set_threads(host, threads);
    }
    if (cpu_embd) {
        auto table = f.find("token_embd.weight");
        check(table->ne[1] == vocab && (table->type == GGML_TYPE_F32 || ggml_get_type_traits(table->type)->to_float),
              "Incompatible host embedding");
        host_embedding.reset(ggml_backend_buft_alloc_buffer_n(ggml_backend_cpu_buffer_type(), &table, 1));
        check(bool(host_embedding), "Failed to allocate host embedding");
        ggml_backend_buffer_set_usage(host_embedding.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        host_bytes = ggml_nbytes(table);
    }
    top = ggml_new_tensor_2d(state.get(), GGML_TYPE_F32, enc.dim, batch_chunks);
    for (int i : taps) {
        check(i >= 0 && i < enc.count, "Invalid tap");
        hidden.push_back(ggml_dup_tensor(state.get(), top));
    }
    memory.reset(ggml_backend_alloc_ctx_tensors(state.get(), backend.get()));
    weights.reset(ggml_backend_alloc_ctx_tensors(f.tensors.get(), backend.get()));
    check(memory && weights, "Failed to allocate weights or KV");
    ggml_backend_buffer_clear(memory.get(), 0);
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

// A scheduler owns the gallocr and invokes the private ggml_backend_graph_optimize
// before allocation. Keep it and its graph splits alive across replays.
class graph {
    runtime & r;
    const file & f;
    ggml_context_ptr ctx;
    ggml_cgraph * gf;
    ggml_backend_sched_ptr sched;
    struct lookup {
        tensor table = nullptr, data = nullptr;
        vector<float> staging;

        void upload(ggml_backend_t backend, const int32_t * tokens, size_t count) {
            if (!data) {
                return;
            }
            if (!table) {
                check(count == size_t(data->ne[0]), "Unexpected token count");
                ggml_backend_tensor_set_async(backend, data, tokens, 0, ggml_nbytes(data));
                return;
            }
            check(count == size_t(data->ne[1]), "Unexpected embedding count");
            auto convert = ggml_get_type_traits(table->type)->to_float;
            staging.resize(ggml_nelements(data));
            for (size_t i = 0; i < count; ++i) {
                if (tokens[i] < 0 || tokens[i] >= table->ne[1]) {
                    throw std::invalid_argument("Token outside embedding table");
                }
                auto src = static_cast<const char *>(table->data) + tokens[i] * table->nb[1];
                auto dst = staging.data() + i * table->ne[0];
                if (table->type == GGML_TYPE_F32) {
                    std::memcpy(dst, src, table->nb[1]);
                } else {
                    convert(src, dst, table->ne[0]);
                }
            }
            ggml_backend_tensor_set_async(backend, data, staging.data(), 0, ggml_nbytes(data));
        }
    };
    lookup ids, previous;
    tensor selected = nullptr;
    tensor proposals = nullptr, indices = nullptr, scores = nullptr, tie_scores = nullptr;
    prediction result;
    struct attention {
        tensor pos, rows, mask;
        int past, capacity, window;
        bool coarse;
        tokens positions;
        vector<int64_t> slots;
        vector<ggml_fp16_t> values;

        void upload(ggml_backend_t backend, int position) {
            const int start = coarse ? position : past;
            const int n = pos->ne[0], length = mask->ne[0];
            positions.resize(n);
            slots.resize(n);
            values.assign(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
            std::iota(positions.begin(), positions.end(), start);
            for (int i = 0; i < n; ++i) {
                slots[i] = positions[i] % capacity;
                // The visible causal interval maps to at most two spans in the ring.
                const int count = window ? std::min(window, positions[i] + 1) : positions[i] + 1;
                const int first = (positions[i] + 1 - count) % capacity;
                const int span = std::min(count, capacity - first);
                auto row = values.data() + size_t(i) * length;
                std::fill_n(row + first, span, 0);
                std::fill_n(row, count - span, 0);
            }
            if (mask->ne[2] == 2) {
                std::copy_n(values.begin(), size_t(length) * n, values.begin() + size_t(length) * n);
            }
            ggml_backend_tensor_set_async(backend, pos, positions.data(), 0, ggml_nbytes(pos));
            ggml_backend_tensor_set_async(backend, rows, slots.data(), 0, ggml_nbytes(rows));
            ggml_backend_tensor_set_async(backend, mask, values.data(), 0, ggml_nbytes(mask));
        }
    };
    vector<attention> inputs;
    bool initialized = false;

    tensor input(ggml_type type, int columns, int rows = 1, int heads = 1) {
        auto x = ggml_new_tensor_3d(c, type, columns, rows, heads);
        ggml_set_input(x);
        ggml_set_output(x); // preserve static masks and positions between executions
        ggml_backend_sched_set_tensor_backend(sched.get(), x, r.backend.get());
        return x;
    }

    void output(tensor x) {
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
    }

    void save(tensor x, tensor dst) {
        auto rows = ggml_view_2d(c, dst, dst->ne[0], x->ne[1], dst->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(c, x, rows));
    }

    tensor latent(tensor table) {
        if (!r.position) {
            return f.find("start_latent");
        }
        if (!selected) {
            selected = input(GGML_TYPE_I32, 1);
        }
        return ggml_get_rows(c, table, selected);
    }

    tensor last_embedding() {
        if (r.last < 0) {
            return f.find(r.overlap ? "start_overlap_embed" : "mtp.start_emb");
        }
        return rows(previous, r.embed, 1);
    }

    tensor rows(lookup & source, tensor table, int n) {
        if (table->buffer == r.host_embedding.get()) {
            source.table = table;
            source.data = input(GGML_TYPE_F32, table->ne[0], n);
            return source.data;
        }
        source.data = input(GGML_TYPE_I32, n);
        return ggml_get_rows(c, table, source.data);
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
        auto gate = linear(x, name + ".gate_proj");
        auto up = linear(x, name + ".up_proj");
        return linear(ggml_swiglu_split(c, gate, up), name + ".down_proj");
    }

    tensor cat(tensor a, tensor b, int axis = 1) {
        return a && b ? ggml_concat(c, a, b, axis) : (a ? a : b);
    }

    tensor prefix() {
        if (r.taps.empty()) {
            auto x = linear(latent(r.top), "converter.proj");
            return ggml_reshape_2d(c, x, r.dec.dim, r.prefix);
        }
        tensor result = nullptr;
        for (size_t i = 0; i < r.taps.size(); ++i) {
            auto x = norm(latent(r.hidden[i]), "converter.tap_norms." + to_string(i), r.eps);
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
        const bool coarse = s.name == "enc";
        std::map<int, size_t> masks;
        for (int i = 0; i < s.count; ++i) {
            auto & slot = s.layers[i];
            if (!masks.count(slot.window)) {
                int cap = slot.k->ne[1];
                int length = coarse ? std::min(bucket, cap) : cap;
                check(n <= cap && past + n <= s.row_limit, "KV overflow");
                int mask_heads = 1;
#if defined(GGML_USE_HIP)
                // RDNA dispatches one-row F16 GQA to tile with a shared mask.
                // Two identical head masks select vec. Keep shared masks for WMMA batches.
                if (!coarse && r.cpu && n == 1 && s.heads % 2 == 0 && s.heads > s.kv_heads &&
                        (s.width == 64 || s.width == 128 || s.width == 256)) {
                    mask_heads = 2;
                }
#endif
                masks[slot.window] = inputs.size();
                inputs.push_back({input(GGML_TYPE_I32, n), input(GGML_TYPE_I64, n),
                                  input(GGML_TYPE_F16, length, n, mask_heads), past, cap, slot.window, coarse, {}, {}, {}});
            }
            const auto & att = inputs[masks.at(slot.window)];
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
                return ggml_rope_ext(c, p, att.pos, nullptr, s.rotary, GGML_ROPE_TYPE_NEOX,
                                     0, s.theta, 1, 0, 1, 0, 0);
            };
            auto q = project("q", s.heads);
            auto update = [&](tensor cache, tensor current) {
                const int width = s.width * s.kv_heads;
                auto data = ggml_view_2d(c, current, width, n, current->nb[2], 0);
                auto written = ggml_set_rows(c, cache, data, att.rows);
                auto view = ggml_view_3d(c, written, s.width, s.kv_heads, att.mask->ne[0],
                                         ggml_row_size(cache->type, s.width), cache->nb[1], 0);
                return ggml_permute(c, view, 0, 2, 1, 3);
            };
            auto k = update(slot.k, project("k", s.kv_heads));
            auto v = update(slot.v, project("v", s.kv_heads));
            q = ggml_permute(c, q, 0, 2, 1, 3);
            auto y = ggml_flash_attn_ext(c, q, k, v, att.mask, 1.0f / std::sqrt(float(s.width)), 0, 0);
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

    void draft(int count, tensor e) {
        auto z = latent(r.top);
        tensor batch = nullptr;
        for (int i = 0; i < count; ++i) {
            string head = "mtp.boundary_heads." + to_string(i);
            auto in = cat(norm(z, head + ".base_norm", r.eps), norm(e, head + ".emb_norm", r.eps), 0);
            auto base = f.find(head + ".base_proj.weight", false) ? linear(z, head + ".base_proj") : z;
            batch = cat(batch, ggml_add(c, base, swiglu(in, head)));
        }
        auto logits = linear(batch, "output");
        // CPU argmax resolves ties to the last index. Top-1 retains the first.
        proposals = r.cpu ? ggml_argmax(c, logits) : ggml_reshape_1d(c, ggml_top_k(c, logits, 1), count);
        output(proposals);
    }

    ggml_context * c;
public:
    const int chunks, bucket;
    explicit graph(runtime & model, int n = 0) : r(model), f(model.f),
        ctx(ggml_init({8 << 20, nullptr, true})), gf(ggml_new_graph_custom(ctx.get(), 8192, false)),
        c(ctx.get()), chunks(n), bucket(n ? bucket_size(r.position + n, r.capacity) : 0) {
        ggml_backend_t backends[] = {r.backend.get(), r.cpu.get()};
        sched.reset(ggml_backend_sched_new(backends, nullptr, r.cpu ? 2 : 1, ggml_graph_size(gf), false, false));
        ++r.graph_builds;
    }

    void build_commit() {
        auto x = rows(ids, f.find("token_embd.weight"), chunks * r.chunk);
        x = ggml_reshape_2d(c, x, ggml_nelements(x) / chunks, chunks);
        if (f.find("chunker.proj.weight", false)) {
            x = norm(x, "chunker.in_norm", r.eps);
            x = norm(linear(x, "chunker.proj"), "chunker.out_norm", r.eps);
        }
        save(transform(x, r.enc, r.position), r.top);
    }

    void build_proposals(int count) {
        draft(count, last_embedding());
    }

    void build_decode(int offset, int n, int candidates, int draft_count, bool kv_only = false) {
        tensor raw = nullptr;
        if (!offset) {
            auto e = r.overlap || draft_count ? last_embedding() : nullptr;
            raw = r.overlap ? e : nullptr;
            if (draft_count) {
                draft(draft_count, e);
                raw = cat(raw, ggml_get_rows(c, r.embed, proposals));
            }
        }
        if (n) {
            raw = cat(raw, rows(ids, r.embed, n));
        }
        int past = offset ? r.overlap + offset - 1 : 0;
        auto lifted = raw ? lift(transform(raw, r.early, past)) : nullptr;
        auto x = offset ? lifted : cat(prefix(), lifted);
        x = transform(x, r.dec, offset ? r.prefix + past : 0);
        if (kv_only) {
            ggml_build_forward_expand(gf, x);
            return;
        }
        if (!offset) {
            int start = r.prefix + r.overlap - 1;
            x = ggml_view_2d(c, x, r.dec.dim, x->ne[1] - start, x->nb[1], start * x->nb[1]);
        }
        auto logits = linear(norm(x, "output_norm", r.eps), "output");
        if (candidates == 1) {
            indices = ggml_argmax(c, logits);
            if (!r.cpu) {
                tie_scores = logits;
                ggml_set_output(tie_scores);
            }
        } else if (candidates > 1) {
            auto top = ggml_top_k(c, logits, candidates);
            auto table = ggml_reshape_3d(c, logits, 1, r.vocab, logits->ne[1]);
            auto values = ggml_get_rows(c, table, top);
            if (ggml_backend_supports_op(r.backend.get(), top) && ggml_backend_supports_op(r.backend.get(), values)) {
                indices = top;
                scores = values;
            } else {
                scores = logits;
            }
        } else {
            scores = logits;
        }
        if (indices) {
            output(indices);
        }
        if (scores) {
            output(scores);
        }
    }

    const prediction & run(const tokens & data, bool external_drafts = false) {
        if (!initialized) {
            check(ggml_backend_sched_alloc_graph(sched.get(), gf), "Graph allocation failed");
            r.max_splits = std::max(r.max_splits, ggml_backend_sched_get_n_splits(sched.get()));
        }
        result.drafts.clear();
        if (external_drafts) {
            result.drafts = data;
        }
        ids.upload(r.backend.get(), data.data(), data.size());
        previous.upload(r.backend.get(), &r.last, 1);
        if (selected) {
            ggml_backend_tensor_set_async(r.backend.get(), selected, &r.active, 0, sizeof(r.active));
        }
        for (auto & att : inputs) {
            if (!initialized || att.coarse) {
                att.upload(r.backend.get(), r.position);
            }
        }
        initialized = true;
        auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
        if (status != GGML_STATUS_SUCCESS) {
            ggml_backend_sched_synchronize(sched.get());
            throw std::runtime_error("Graph evaluation failed");
        }
        ++r.graph_runs;
        auto read = [&](tensor out, auto & values) {
            if (out) {
                values.resize(ggml_nelements(out));
                auto backend = ggml_backend_sched_get_tensor_backend(sched.get(), out);
                ggml_backend_tensor_get_async(backend, out, values.data(), 0, ggml_nbytes(out));
                r.readback_bytes += ggml_nbytes(out);
            }
        };
        read(proposals, result.drafts);
        read(indices, result.ids);
        read(scores, result.logits);
        ggml_backend_sched_synchronize(sched.get());
        if (tie_scores) {
            // CPU logits are already mapped. Match the reference first-maximum rule.
            auto row = static_cast<const float *>(tie_scores->data);
            for (auto & id : result.ids) {
                id = std::find(row, row + id, row[id]) - row;
                row += r.vocab;
            }
        }
        return result;
    }
};

runtime::~runtime() = default;

void runtime::commit(const tokens & block) {
    check(int(block.size()) == chunk, "Invalid commit");
    commit_batch(block);
}

void runtime::commit_batch(const tokens & blocks) {
    check(blocks.size() <= INT32_MAX, "Batch too large");
    int n = blocks.size() / chunk;
    check(n > 0 && blocks.size() == size_t(n) * chunk && n <= batch_chunks && n <= capacity - position,
          "Invalid batch or context full");
    // Discard older length buckets instead of retaining scratch space for the whole prompt.
    auto & plan = n == 1 ? single : prefill;
    if (!plan || plan->chunks != n || plan->bucket != bucket_size(position + n, capacity)) {
        plan = std::make_unique<graph>(*this, n);
        plan->build_commit();
    }
    plan->run(blocks);
    position += n;
    committed = n;
    select_chunk(n - 1, blocks.back());
}

void runtime::select_chunk(int index, int token) {
    check(index >= 0 && index < committed && token >= 0 && token < vocab, "Invalid prefix");
    active = index;
    last = token;
}

void runtime::prime(const tokens & input) {
    check(input.size() < size_t(chunk), "Invalid partial prompt");
    graph plan(*this);
    plan.build_decode(0, input.size(), 0, 0, true);
    plan.run(input);
}

const prediction & runtime::decode(int offset, const tokens & input, int candidates, int draft_count) {
    check(offset >= 0 && offset < chunk && (!offset || !input.empty()) &&
          input.size() <= size_t(chunk - 1 - offset + (offset != 0)) &&
          candidates >= 0 && candidates <= vocab && draft_count >= 0 && draft_count <= drafts &&
          (!draft_count || (!offset && input.empty())), "Invalid decode request");
    // Host embedding lookup needs concrete token IDs before verification.
    const tokens * external = nullptr;
    if (draft_count && embed->buffer == host_embedding.get()) {
        auto & proposer = proposers[{draft_count, !position}];
        if (!proposer) {
            proposer = std::make_unique<graph>(*this);
            proposer->build_proposals(draft_count);
        }
        external = &proposer->run({}).drafts;
        draft_count = 0;
    }
    const tokens & data = external ? *external : input;
    auto & plan = decoders[{offset, int(data.size()), candidates, draft_count, !position && !offset}];
    if (!plan) {
        plan = std::make_unique<graph>(*this);
        plan->build_decode(offset, data.size(), candidates, draft_count);
    }
    return plan->run(data, external != nullptr);
}

} // namespace recgen
