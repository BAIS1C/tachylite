// Codex Desktop GPT-6 (gpt-6). Host-only Tundra v0.2.1 GGUF regression test.
#include "strata/artifact/gguf_reader.hpp"
#include "glimmer_gguf.hpp"
#include "weights.hpp"

#include <iostream>
#include <stdexcept>
#include <string_view>

// The upstream constructor in loader.cpp also imports Linux-only facilities
// for pinned non-GGUF files. Link just its GGUF branch to the original,
// unmodified weights/gguf.cpp. No CUDA, OpenSSL or neural inference here.
namespace glimmer {
Weights::Weights(const std::filesystem::path& path, bool draft) {
    if (path.extension() != ".gguf") throw std::runtime_error("Expected a .gguf file");
    load_gguf(path, draft);
}
}  // namespace glimmer

namespace {
constexpr int kIq3Xxs = 18;
constexpr int kIq4Xs = 23;
constexpr int kBf16 = 30;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void check_qwen(const char* first_shard) {
    const auto model = strata::GgufModel::open(first_shard);
    const auto& first = model.meta();
    strata::core::ModelGeometry geometry;
    for (const auto& reason : {strata::read_geometry(first, geometry),
                               strata::geometry_unsupported(geometry),
                               strata::check_engine_architecture(first)}) {
        require(reason.empty(), reason);
    }
    require(model.size() == 2 && geometry.n_layers == 40 && geometry.n_embd == 2048 &&
            geometry.n_expert == 256 && geometry.n_vocab == 248320, "Unexpected Qwen4 geometry");
    const auto* expert = model.find("blk.0.ffn_gate_exps.weight");
    require(expert && expert->type == kIq4Xs, "Expected first Qwen4 gate expert to use IQ4_XS");
    require(model.shard(1).find("per_layer_token_embd.weight"), "Missing Qwen4 PLE in second shard");

    size_t views = 0;
    for (size_t i = 0; i < model.size(); ++i) {
        const auto& file = model.shard(i);
        require(file.data_start() <= file.file_size(), "Invalid GGUF data offset");
        const auto capacity = file.file_size() - file.data_start();
        for (const auto& tensor : file.tensors()) {
            const auto bytes = strata::tensor_payload_bytes(tensor);
            require(bytes && tensor.offset <= capacity && bytes <= capacity - tensor.offset,
                    "Invalid Qwen4 tensor span " + tensor.name);
            ++views;
        }
    }
    std::cout << "PASS Qwen4 " << strata::core::kGeometryName << " shards " << model.size()
              << " layers " << geometry.n_layers << " width " << geometry.n_embd
              << " experts " << geometry.n_expert << " vocab " << geometry.n_vocab
              << " valid tensor spans " << views << '\n';
}

void check_tensor(const strata::glimmer::GgufReader& reader, const std::string& key,
                  int type, const std::vector<uint64_t>& dims) {
    size_t shard = 0;
    const auto* tensor = reader.find_tensor(key, &shard);
    require(tensor && tensor->qtype == type && tensor->dims == dims &&
            reader.tensor_in_bounds(*tensor, shard), "Unexpected Muse tensor " + key);
    std::cout << key << " qtype " << type << " dimensions";
    for (auto dim : dims) std::cout << ' ' << dim;
    std::cout << '\n';
}

void check_standard_muse(const char* target, const char* draft) {
    const auto gm = strata::glimmer::GgufReader::open(target);
    const auto dm = strata::glimmer::GgufReader::open(draft);
    require(gm.get_str("general.architecture") == "muse-glimmer" &&
            dm.get_str("general.architecture") == "dflash", "Wrong Muse target/draft architectures");
    require(gm.get_i32("muse-glimmer.block_count") == 52 && dm.get_i32("dflash.block_count") == 5,
            "Unexpected Muse layer counts");
    require(dm.get_i32("dflash.selector_rank") == 256 &&
            dm.get_u32_array("dflash.target_layers") == std::vector<uint32_t>{2, 14, 26, 38, 50},
            "Unexpected Muse draft selector rank or layer taps");
    check_tensor(gm, "token_embd.weight", kBf16, {6656, 202048});
    check_tensor(gm, "output.weight", kIq4Xs, {6656, 202048});
    check_tensor(gm, "blk.0.attn_output.weight", kIq3Xxs, {4096, 6656});
    check_tensor(dm, "selector_hidden.weight", kBf16, {6656, 256});
    check_tensor(dm, "selector_predecessor.weight", kBf16, {256, 202048});
    check_tensor(dm, "selector_successor.weight", kBf16, {256, 202048});
    std::cout << "PASS standard Glimmer headers and selected tensor spans\n";
}

void expect_rejection(const char* path, bool draft, std::string_view reason) {
    try {
        glimmer::Weights weights(path, draft);
    } catch (const std::runtime_error& e) {
        if (reason != e.what()) throw;
        std::cout << "EXPECTED REJECTION sm86 " << (draft ? "draft" : "draft as target")
                  << " | " << e.what() << '\n';
        return;
    }
    throw std::runtime_error("The sm86 GGUF loader unexpectedly accepted the draft");
}

void check_sm86_muse(const char* target, const char* draft) {
    const glimmer::Weights weights(target, false);
    require(weights.matrices().size() == 418 && weights.views().size() == 209,
            "Unexpected sm86 target matrix or view count");
    std::cout << "PASS sm86 target matrices " << weights.matrices().size()
              << " views " << weights.views().size() << '\n';
    expect_rejection(draft, true, "Glimmer GGUF: expected Q4_K: selector_hidden");
    expect_rejection(draft, false, "Glimmer GGUF: wrong architecture");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    try {
        check_qwen(argv[1]);
        check_standard_muse(argv[2], argv[3]);
        check_sm86_muse(argv[2], argv[3]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
