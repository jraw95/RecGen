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

using recgen::tokens;
using std::string;

struct options {
    string model, prompt, dump, device = "CPU";
    tokens ids;
    bool text = false, bench = false, mtp = false;
    int predict = 32, capacity = 2048, threads = 2;
    float temp = 0;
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
        else if (arg == "--ctx-chunks")  { o.capacity = parse_int(next()); }
        else if (arg == "--n-predict")   { o.predict = parse_int(next()); }
        else if (arg == "--threads")     { o.threads = parse_int(next()); }
        else if (arg == "--temp")        { o.temp = std::stof(next()); }
        else if (arg == "--bench")       { o.bench = true; }
        else if (arg == "--mtp")         { o.mtp = true; }
        else { throw std::invalid_argument("Unknown option: " + arg); }
    }
    if (!o.capacity || !o.threads || o.model.empty() || o.text != o.ids.empty() ||
        !std::isfinite(o.temp) || o.temp < 0 || (o.mtp && o.temp != 0)) {
        throw std::invalid_argument("Specify model and exactly one prompt source. MTP requires greedy sampling.");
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

static tokens tokenize(const llama_vocab * vocab, const string & text) {
    tokens result(text.size() + 16);
    int n = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), true, true);
    if (n < 0) {
        throw std::runtime_error("Prompt tokenization failed");
    }
    result.resize(n);
    return result;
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

static int sample(const float * logits, int vocab, float temp) {
    auto best = std::max_element(logits, logits + vocab);
    if (temp == 0) {
        return best - logits;
    }
    static std::mt19937 rng(std::random_device{}());
    std::vector<double> p(vocab);
    for (int i = 0; i < vocab; ++i) {
        p[i] = std::exp((logits[i] - *best) / temp);
    }
    return std::discrete_distribution<int>(p.begin(), p.end())(rng);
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
    recgen::runtime r(f, o.capacity, o.threads, o.device);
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
    auto start = clock::now();
    for (size_t i = 0; i < o.ids.size(); i += r.chunk) {
        int n = std::min<size_t>(r.chunk, o.ids.size() - i);
        block.assign(o.ids.begin() + i, o.ids.begin() + i + n);
        if (dump.is_open() || n != r.chunk) {
            // Row j predicts y_j before it is consumed, including at j=0.
            auto logits = r.decode(0, tokens(block.begin(), block.end() - 1));
            if (dump.is_open()) {
                dump.write(reinterpret_cast<const char *>(logits.data()), n * stride);
            }
        }
        if (n == r.chunk) {
            r.commit(block);
            block.clear();
        }
    }
    auto prefilled = clock::now();
    while (int(generated.size()) < o.predict) {
        int offset = block.size();
        tokens input;
        if (offset) {
            input.push_back(block.back());
        } else if (o.mtp) {
            int k = std::min(r.drafts, o.predict - int(generated.size()) - 1);
            if (k) {
                input = r.draft(k);
                ++passes;
                proposed += k;
            }
        }
        auto logits = r.decode(offset, input);
        int k = offset ? 0 : int(input.size());
        for (int j = 0; j <= k; ++j) {
            auto row = logits.data() + j * r.vocab;
            int id = sample(row, r.vocab, o.temp);
            if (dump.is_open()) {
                dump.write(reinterpret_cast<const char *>(row), stride);
            }
            block.push_back(id);
            generated.push_back(id);
            if (j == k || id != input[j]) {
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
                  << " coarse_capacity_bytes=" << r.enc.bytes(r.capacity)
                  << " local_kv_bytes=" << local << " local_kv_MiB=" << local / mib
                  << " weight_bytes=" << r.weight_bytes << " weight_MiB=" << r.weight_bytes / mib
                  << " mtp_passes=" << passes << " mtp_proposed=" << proposed
                  << " mtp_accepted=" << accepted << '\n';
    }
}

int main(int argc, char ** argv) {
    if (argc == 1 || string(argv[1]) == "--help") {
        std::cout << "llama-recgen --model FILE (--prompt TEXT | --tokens 1,2,3) [--n-predict N] [--temp T]\n"
                     "  [--ctx-chunks N] [--device CPU] [--threads N] [--mtp] [--bench] [--dump-logits FILE]\n"
                     "  Logits are raw float32 [prompt + generated, vocab], one row per target token.\n"
                     "llama-recgen --quantize INPUT OUTPUT q4_k_m|q8_0\n";
        return 0;
    }
    llama_backend_init();
    int status = 0;
    try {
        if (argc == 5 && string(argv[1]) == "--quantize") {
            recgen::file(argv[2]).quantize(argv[3], argv[4]);
        } else {
            generate(parse(argc, argv));
        }
    } catch (const std::exception & e) {
        std::cerr << "llama-recgen: " << e.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
