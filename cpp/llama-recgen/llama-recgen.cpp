#include "recgen.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

using recgen::tokens;
using std::string;

struct options {
    string model, prompt, dump, device = "auto";
    tokens ids;
    bool text = false, bench = false, mtp = false, cpu_embd = false, serve_stdio = false;
    int predict = 32, capacity = 2048, threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
    int batch = 64, top_k = 0, seed = -1;
    float temp = 0, top_p = 1;
    ggml_type kv_type = GGML_TYPE_F16;
};

static int parse_int(const string & s) {
    size_t end;
    int n = std::stoi(s, &end);
    if (end != s.size() || n < 0) {
        throw std::invalid_argument("Invalid nonnegative integer: " + s);
    }
    return n;
}

static options parse(int argc, char ** argv) {
    options o;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        auto next = [&]() -> string {
            if (++i == argc) {
                throw std::invalid_argument("Missing value for " + arg);
            }
            return argv[i];
        };
        if (arg == "--model")         { o.model = next(); }
        else if (arg == "--prompt")  { o.text = true; o.prompt = next(); }
        else if (arg == "--tokens")  {
            std::istringstream in(next());
            for (string id; std::getline(in, id, ','); ) {
                o.ids.push_back(parse_int(id));
            }
        }
        else if (arg == "--dump-logits") { o.dump = next(); }
        else if (arg == "--device")      { o.device = next(); }
        else if (arg == "--cpu-embd")    { o.cpu_embd = true; }
        else if (arg == "--batch-chunks") { o.batch = parse_int(next()); }
        else if (arg == "--top-k")       { o.top_k = parse_int(next()); }
        else if (arg == "--top-p")       { o.top_p = std::stof(next()); }
        else if (arg == "--seed")        { o.seed = parse_int(next()); }
        else if (arg == "--kv-type") {
            auto type = next();
            if (type == "f16")       { o.kv_type = GGML_TYPE_F16; }
            else if (type == "f32")  { o.kv_type = GGML_TYPE_F32; }
            else if (type == "q8_0") { o.kv_type = GGML_TYPE_Q8_0; }
            else { throw std::invalid_argument("Expected --kv-type f16, q8_0 or f32"); }
        }
        else if (arg == "--ctx-chunks")  { o.capacity = parse_int(next()); }
        else if (arg == "--n-predict")   { o.predict = parse_int(next()); }
        else if (arg == "--threads")     { o.threads = parse_int(next()); }
        else if (arg == "--temp")        { o.temp = std::stof(next()); }
        else if (arg == "--bench")       { o.bench = true; }
        else if (arg == "--mtp")         { o.mtp = true; }
        else if (arg == "--serve-stdio") { o.serve_stdio = true; }
        else { throw std::invalid_argument("Unknown option: " + arg); }
    }
    if (o.model.empty() || (!o.serve_stdio && o.text != o.ids.empty())) {
        throw std::invalid_argument("Specify model and exactly one prompt source");
    }
    if (!o.capacity || !o.threads || !o.batch || !std::isfinite(o.temp) || o.temp < 0 ||
        !(o.top_p > 0 && o.top_p <= 1)) {
        throw std::invalid_argument("Invalid context, thread count, batch size or sampling parameters");
    }
    return o;
}

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

static model_ptr tokenizer(const recgen::file & f) {
    if (gguf_find_key(f.meta.get(), "tokenizer.ggml.model") < 0) {
        throw std::runtime_error("No tokenizer metadata. Use --tokens or export with --base-model.");
    }
    // llama's vocab-only loader needs a registered architecture. It reads
    // tokenizer.ggml.* independently of model geometry and tensor names.
    gguf_context_ptr vocab_meta(gguf_init_empty());
    gguf_set_kv(vocab_meta.get(), f.meta.get());
    gguf_set_val_str(vocab_meta.get(), "general.architecture", "llama");
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    model_ptr result(llama_model_init_from_user(vocab_meta.get(), nullptr, nullptr, params), llama_model_free);
    if (!result) {
        throw std::runtime_error("Tokenizer initialization failed");
    }
    return result;
}

static tokens tokenize(const llama_vocab * vocab, const string & text, bool add_bos = true) {
    tokens result(text.size() + 16);
    int n = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), add_bos, true);
    if (n < 0) {
        result.resize(-n + 16);
        n = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), add_bos, true);
    }
    if (n < 0) {
        throw std::runtime_error("Prompt tokenization failed");
    }
    result.resize(n);
    return result;
}

static string hex_encode(const string & s) {
    static const char hex[] = "0123456789abcdef";
    string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 0xf]);
    }
    return out;
}

static string hex_decode(const string & h) {
    if (h.size() % 2 != 0) {
        throw std::invalid_argument("Odd hex length");
    }
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::invalid_argument("Invalid hex char");
    };
    string out;
    out.reserve(h.size() / 2);
    for (size_t i = 0; i < h.size(); i += 2) {
        out.push_back(char((val(h[i]) << 4) | val(h[i + 1])));
    }
    return out;
}

static string detokenize(const llama_vocab * vocab, const tokens & ids) {
    if (ids.empty()) {
        return {};
    }
    int size = -llama_detokenize(vocab, ids.data(), ids.size(), nullptr, 0, false, true);
    string text(std::max(0, size), ' ');
    if (llama_detokenize(vocab, ids.data(), ids.size(), text.data(), text.size(), false, true) < 0) {
        throw std::runtime_error("Detokenization failed");
    }
    return text;
}

class sampler {
    struct candidate { int id; double value; };
    std::vector<candidate> pool;
    std::mt19937 rng;
    const options & opt;
public:
    explicit sampler(const options & o) : rng(o.seed < 0 ? std::random_device{}() : unsigned(o.seed)), opt(o) {}

    int sample(const recgen::prediction & pred, int row, int vocab) {
        if (pred.logits.empty()) {
            return pred.ids[row];
        }
        const int n = pred.ids.empty() ? vocab : int(pred.ids.size() / (pred.drafts.size() + 1));
        const auto logits = pred.logits.data() + row * n;
        if (opt.temp == 0) {
            return std::max_element(logits, logits + n) - logits;
        }
        pool.resize(n);
        for (int i = 0; i < n; ++i) {
            pool[i] = {pred.ids.empty() ? i : pred.ids[row * n + i], logits[i]};
        }
        int keep = opt.top_k ? std::min(opt.top_k, n) : n;
        auto better = [](const candidate & a, const candidate & b) {
            return a.value == b.value ? a.id < b.id : a.value > b.value;
        };
        // ggml_top_k does not guarantee sorted output.
        if (keep < n || opt.top_p < 1 || !pred.ids.empty()) {
            std::partial_sort(pool.begin(), pool.begin() + keep, pool.end(), better);
        }
        double best = std::min_element(pool.begin(), pool.begin() + keep, better)->value;
        double total = 0;
        for (int i = 0; i < keep; ++i) {
            total += std::exp((pool[i].value - best) / opt.temp);
            pool[i].value = total;
        }
        if (opt.top_p < 1) {
            double limit = opt.top_p * total;
            while (keep > 1 && pool[keep - 2].value >= limit) {
                --keep;
            }
            total = pool[keep - 1].value;
        }
        double draw = std::uniform_real_distribution<double>(0, total)(rng);
        for (int i = 0; i + 1 < keep; ++i) {
            if (draw < pool[i].value) {
                return pool[i].id;
            }
        }
        return pool[keep - 1].id;
    }
};

static void serve_stdio(options o) {
    recgen::file f(o.model);
    model_ptr tok = tokenizer(f);
    const llama_vocab * vocab = llama_model_get_vocab(tok.get());
    recgen::runtime r(f, o.capacity, o.threads, o.device, o.kv_type, o.batch, o.cpu_embd);
    const double mib = 1024.0 * 1024.0;
    std::cout << "READY " << r.device_name() << ' ' << (r.weight_bytes / mib) << ' ' << r.capacity * r.chunk << '\n' << std::flush;

    using clock = std::chrono::steady_clock;
    string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        try {
            std::istringstream iss(line);
            int max_tok = 256, top_k = 40, add_bos_int = 1;
            float temp = 0.6f, top_p = 0.9f;
            string hex_prompt;
            if (!(iss >> max_tok >> temp >> top_k >> top_p >> add_bos_int >> hex_prompt)) {
                std::cout << "ERR bad_request\n" << std::flush;
                continue;
            }
            string prompt = hex_decode(hex_prompt);
            tokens ids = tokenize(vocab, prompt, add_bos_int != 0);
            if (ids.empty()) {
                ids.push_back(llama_vocab_bos(vocab));
            }
            const int max_total = r.capacity * r.chunk;
            if (int(ids.size()) >= max_total) {
                ids.erase(ids.begin(), ids.end() - (max_total - std::max(1, std::min(max_tok, 64))));
            }
            max_tok = std::min(max_tok, max_total - int(ids.size()) - 1);
            r.reset();

            options req_opt = o;
            req_opt.temp = std::max(0.0f, temp);
            req_opt.top_k = std::max(0, top_k);
            req_opt.top_p = std::clamp(top_p, 0.01f, 1.0f);
            req_opt.seed = -1;
            sampler sampling(req_opt);
            int candidates = req_opt.temp == 0.0f ? 1 : (req_opt.top_k > 0 ? std::min(req_opt.top_k, r.vocab) : 0);

            auto start = clock::now();
            size_t cursor = 0;
            while (ids.size() - cursor >= size_t(r.chunk)) {
                int n = std::min<size_t>(r.batch_chunks, (ids.size() - cursor) / r.chunk);
                size_t end = cursor + size_t(n) * r.chunk;
                r.commit_batch(tokens(ids.begin() + cursor, ids.begin() + end));
                cursor = end;
            }
            tokens block(ids.begin() + cursor, ids.end());
            if (!block.empty() && max_tok > 0) {
                r.prime(tokens(block.begin(), block.end() - 1));
            }
            auto prefilled = clock::now();

            tokens generated;
            string prev_text;
            while (int(generated.size()) < max_tok) {
                int offset = int(block.size());
                tokens input;
                if (offset) input.push_back(block.back());
                int k = offset || !o.mtp ? 0 : std::min(r.drafts, max_tok - int(generated.size()) - 1);
                const auto & pred = r.decode(offset, input, candidates, k);
                bool hit_eog = false;
                for (int j = 0; j <= k; ++j) {
                    int id = sampling.sample(pred, j, r.vocab);
                    if (llama_vocab_is_eog(vocab, id)) {
                        hit_eog = true;
                        break;
                    }
                    block.push_back(id);
                    generated.push_back(id);
                    string cur_text = detokenize(vocab, generated);
                    if (cur_text.size() > prev_text.size()) {
                        string delta = cur_text.substr(prev_text.size());
                        prev_text = cur_text;
                        std::cout << "T " << hex_encode(delta) << '\n' << std::flush;
                    }
                    if (j == k || id != pred.drafts[j]) break;
                }
                if (hit_eog) break;
                if (int(block.size()) == r.chunk) {
                    r.commit(block);
                    block.clear();
                }
            }
            auto end = clock::now();
            double pre = std::chrono::duration<double>(prefilled - start).count();
            double dec = std::chrono::duration<double>(end - prefilled).count();
            double pre_tps = pre > 0 ? ids.size() / pre : 0.0;
            double dec_tps = dec > 0 ? generated.size() / dec : 0.0;
            double coarse_mib = r.enc.bytes(r.position) / mib;
            std::cout << "DONE " << pre_tps << ' ' << dec_tps << ' ' << ids.size() << ' '
                      << generated.size() << ' ' << coarse_mib << ' ' << (r.weight_bytes / mib)
                      << ' ' << r.device_name() << '\n' << std::flush;
        } catch (const std::exception & e) {
            std::cout << "ERR " << hex_encode(e.what()) << '\n' << std::flush;
        }
    }
}

static void generate(options o) {
    recgen::file f(o.model);
    model_ptr tok(nullptr, llama_model_free);
    if (o.text) {
        tok = tokenizer(f);
        o.ids = tokenize(llama_model_get_vocab(tok.get()), o.prompt);
    }
    if (f.integer("chunk_size") < 2 || (o.ids.size() + o.predict) / f.integer("chunk_size") > size_t(o.capacity)) {
        throw std::invalid_argument("Sequence exceeds --ctx-chunks");
    }
    for (int id : o.ids) {
        if (id < 0 || id >= f.integer("vocab_size")) {
            throw std::invalid_argument("Token outside vocabulary");
        }
    }
    recgen::runtime r(f, o.capacity, o.threads, o.device, o.kv_type, o.batch, o.cpu_embd);
    sampler sampling(o);
    if (o.mtp && !r.drafts) {
        throw std::invalid_argument("No MTP heads in model");
    }
    std::ofstream dump;
    if (!o.dump.empty()) {
        if (std::filesystem::exists(o.dump) && std::filesystem::equivalent(o.dump, o.model)) {
            throw std::invalid_argument("Refusing to overwrite model");
        }
        dump.exceptions(std::ios::badbit | std::ios::failbit);
        dump.open(o.dump, std::ios::binary);
    }
    size_t stride = sizeof(float) * r.vocab;
    tokens block, generated;
    int passes = 0, accepted = 0, proposed = 0;
    using clock = std::chrono::steady_clock;
    int candidates = !o.dump.empty() ? 0 : o.temp == 0 ? 1 : std::min(o.top_k, r.vocab);
    auto start = clock::now();
    auto score_prompt = [&](size_t i, int n) {
        const auto & pred = r.decode(0, tokens(o.ids.begin() + i, o.ids.begin() + i + n - 1));
        dump.write(reinterpret_cast<const char *>(pred.logits.data()), n * stride);
    };
    size_t cursor = 0;
    while (o.ids.size() - cursor >= size_t(r.chunk)) {
        int n = std::min<size_t>(r.batch_chunks, (o.ids.size() - cursor) / r.chunk);
        size_t end = cursor + size_t(n) * r.chunk;
        if (dump.is_open()) {
            score_prompt(cursor, r.chunk);
        }
        r.commit_batch(tokens(o.ids.begin() + cursor, o.ids.begin() + end));
        if (dump.is_open() && n > 1) {
            // Each prompt chunk is predicted from the preceding encoder row.
            for (int j = 1; j < n; ++j) {
                size_t i = cursor + size_t(j) * r.chunk;
                r.select_chunk(j - 1, o.ids[i - 1]);
                score_prompt(i, r.chunk);
            }
            r.select_chunk(n - 1, o.ids[end - 1]);
        }
        cursor = end;
    }
    block.assign(o.ids.begin() + cursor, o.ids.end());
    if (!block.empty()) {
        if (dump.is_open()) {
            score_prompt(cursor, block.size());
        } else if (o.predict) {
            r.prime(tokens(block.begin(), block.end() - 1));
        }
    }
    auto prefilled = clock::now();
    while (int(generated.size()) < o.predict) {
        int offset = block.size();
        tokens input;
        if (offset) {
            input.push_back(block.back());
        }
        int k = offset || !o.mtp ? 0 : std::min(r.drafts, o.predict - int(generated.size()) - 1);
        if (k) {
            ++passes;
            proposed += k;
        }
        const auto & pred = r.decode(offset, input, candidates, k);
        for (int j = 0; j <= k; ++j) {
            // Sample only the target. Reuse the next row iff its proposed prefix matches.
            int id = sampling.sample(pred, j, r.vocab);
            if (dump.is_open()) {
                dump.write(reinterpret_cast<const char *>(pred.logits.data() + j * r.vocab), stride);
            }
            block.push_back(id);
            generated.push_back(id);
            if (j == k || id != pred.drafts[j]) {
                break;
            }
            ++accepted;
        }
        if (int(block.size()) == r.chunk) {
            r.commit(block);
            block.clear();
        }
    }
    auto end = clock::now();
    if (dump.is_open()) {
        dump.close();
    }
    if (tok) {
        std::cout << detokenize(llama_model_get_vocab(tok.get()), generated) << '\n';
    } else {
        for (size_t i = 0; i < generated.size(); ++i) {
            std::cout << (i ? "," : "") << generated[i];
        }
        std::cout << '\n';
    }
    if (o.bench) {
        double pre = std::chrono::duration<double>(prefilled - start).count();
        double dec = std::chrono::duration<double>(end - prefilled).count();
        double mib = 1024 * 1024;
        auto coarse = r.enc.bytes(r.position);
        auto local = r.early.bytes(r.chunk + r.overlap - 1) + r.dec.bytes(r.prefix + r.chunk + r.overlap - 1);
        std::cerr << "prefill_tok_s=" << (pre ? o.ids.size() / pre : 0)
                  << " decode_tok_s=" << (dec ? generated.size() / dec : 0)
                  << " coarse_kv_bytes=" << coarse << " coarse_kv_MiB=" << coarse / mib
                  << " coarse_capacity_bytes=" << r.enc.allocated_bytes()
                  << " graph_builds=" << r.graph_builds << " graph_runs=" << r.graph_runs
                  << " readback_bytes=" << r.readback_bytes
                  << " host_embedding_bytes=" << r.host_bytes << " device=" << r.device_name()
                  << " kv_type=" << ggml_type_name(o.kv_type)
                  << " local_kv_bytes=" << local << " local_kv_MiB=" << local / mib
                  << " weight_bytes=" << r.weight_bytes << " weight_MiB=" << r.weight_bytes / mib
                  << " mtp_passes=" << passes << " mtp_proposed=" << proposed
                  << " mtp_accepted=" << accepted << '\n';
    }
}

int main(int argc, char ** argv) {
    if (argc == 1 || string(argv[1]) == "--help") {
        std::cout << "llama-recgen --model FILE (--prompt TEXT | --tokens 1,2,3) [--n-predict N] [--temp T]\n"
                     "  [--ctx-chunks N] [--batch-chunks 64] [--device auto|CPU|NAME] [--threads N] [--cpu-embd]\n"
                     "  [--kv-type f16|q8_0|f32] [--mtp] [--top-k K] [--top-p P] [--seed N] [--bench] [--dump-logits FILE]\n"
                     "  Logits are raw float32 [prompt + generated, vocab], one row per target token.\n"
                     "llama-recgen --list-devices\n"
                     "llama-recgen --quantize INPUT OUTPUT q4_k_m|q4_k_pro|q8_0\n";
        return 0;
    }
    llama_backend_init();
    int status = 0;
    try {
        if (argc == 2 && string(argv[1]) == "--list-devices") {
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto dev = ggml_backend_dev_get(i);
                std::cout << ggml_backend_dev_name(dev) << "  " << ggml_backend_dev_description(dev) << '\n';
            }
        } else if (argc == 5 && string(argv[1]) == "--quantize") {
            recgen::file(argv[2]).quantize(argv[3], argv[4]);
        } else {
            auto opt = parse(argc, argv);
            if (opt.serve_stdio) {
                serve_stdio(std::move(opt));
            } else {
                generate(std::move(opt));
            }
        }
    } catch (const std::exception & e) {
        std::cerr << "llama-recgen: " << e.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
