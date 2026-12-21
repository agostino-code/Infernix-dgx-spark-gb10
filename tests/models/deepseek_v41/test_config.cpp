// DeepSeek-V4.1-Flash's configuration as parse_config resolves it (design §4): the architecture
// gate, the mHC/MLA/indexer/MoE/Engram/DSpark/vision/RoPE dimensions, and the refusals for a wrong
// architecture or an inconsistent mHC width. Host only, on a synthetic directory.

#include "artifact/schema.h"
#include "models/deepseek_v41/config.h"

#include <cstdio>
#include <exception>
#include <string>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

// The model's dimensions (design §4). The test checks parse_config reads them and enforces the
// geometry; it is not a numerical oracle.
artifact::Json text_config() {
    return artifact::parse_json(R"({
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "hidden_size": 5120, "vocab_size": 129280, "num_hidden_layers": 40,
        "max_position_embeddings": 1048576, "rms_norm_eps": 1e-20, "eos_token_id": 0,
        "untied_embedding": true,
        "mhc": {"streams": 4, "width": 20480, "coefficients": 24, "sinkhorn_iterations": 20,
                "sinkhorn_epsilon": 1e-6},
        "attention": {"heads": 64, "head_dim": 512, "rotated_dim": 64, "kv_lora_rank": 512,
                      "q_lora_rank": 1280, "out_groups": 8, "o_lora": 1024, "has_sink": true},
        "indexer": {"heads": 32, "head_dim": 128, "top_k": 512, "block_size": 8, "level1_blocks": 2048},
        "moe": {"experts": 384, "top_k": 6, "shared": 1, "intermediate": 2304, "swiglu_clamp": 10,
                "vq_k": 4096, "vq_k_13bit": 8192, "vq_codebook_layers_13bit": 14},
        "engram": {"layers": [1, 14], "min_order": 2, "max_order": 4, "vocab": 99092, "hash_heads": 8,
                   "rows_per_token": 24, "values_per_row": 256, "table_rows": [384006168, 384016682]},
        "dspark": {"blocks": 3, "experts": 128, "top_k": 3, "draft_positions": 5, "noise_token_id": 128799,
                   "markov_rank": 256, "condition_from": 37, "has_confidence_head": true},
        "vision": {"layers": 32, "width": 1024, "has_aligner": true},
        "rope": {"theta": 160000.0, "yarn_factor": 16.0, "original_span": 65536},
        "sparse": {"compress_ratios": [0, 2, 1], "kv_source_layers": [2, 8, 14, 20],
                   "index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36], "candidate_source_layer": 20,
                   "candidate_topk_blocks": 2048, "candidate_block_size": 8, "sliding_window": 128}
    })", "test DeepSeek text config");
}

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", label.c_str()); ++failures; }
}

artifact::Directory with_text(artifact::Json config) {
    artifact::Directory directory;
    directory.components["text"].config = std::move(config);
    return directory;
}

} // namespace

int main() {
    // The complete config parses and reads its dimensions back.
    try {
        const Config parsed = parse_config(with_text(text_config()), models::LoadOptions{});
        check(parsed.text.hidden_size == 5120, "hidden_size");
        check(parsed.text.vocab_size == 129280, "vocab_size");
        check(parsed.text.num_hidden_layers == 40, "num_hidden_layers");
        check(parsed.text.mhc.streams == 4 && parsed.text.mhc.width == 20480, "mhc geometry");
        check(parsed.text.attention.heads == 64 && parsed.text.attention.head_dim == 512, "MLA heads");
        check(parsed.text.attention.q_lora_rank == 1280, "q_lora_rank");
        check(parsed.text.indexer.top_k == 512, "indexer top_k");
        check(parsed.text.moe.experts == 384 && parsed.text.moe.top_k == 6, "MoE 384 top-6");
        check(parsed.text.moe.vq_k == 4096 && parsed.text.moe.vq_k_13bit == 8192, "VQ codebook widths");
        check(parsed.text.engram.table_rows[0] == 384006168ULL &&
                  parsed.text.engram.table_rows[1] == 384016682ULL, "Engram table rows");
        check(parsed.text.dspark.blocks == 3 && parsed.text.dspark.markov_rank == 256, "DSpark geometry");
        check(parsed.text.vision.layers == 32 && parsed.text.vision.width == 1024, "vision geometry");
        check(parsed.text.rope.yarn_factor == 16.0F, "RoPE YaRN factor");
        check(parsed.text.sparse.compress_ratios.size() == 3 &&
                  parsed.text.sparse.compress_ratios[0] == 0 &&
                  parsed.text.sparse.compress_ratios[1] == 2 &&
                  parsed.text.sparse.compress_ratios[2] == 1, "CSA2 compress ratios");
        check(parsed.text.sparse.kv_source_layers.size() == 4 &&
                  parsed.text.sparse.kv_source_layers[0] == 2 &&
                  parsed.text.sparse.kv_source_layers[3] == 20, "CSA2 kv source layers");
        check(parsed.text.sparse.index_source_layers.size() == 8, "CSA2 index source layers");
        check(parsed.text.sparse.candidate_source_layer == 20 &&
                  parsed.text.sparse.candidate_topk_blocks == 2048 &&
                  parsed.text.sparse.candidate_block_size == 8 &&
                  parsed.text.sparse.sliding_window == 128, "CSA2 candidate pool + window");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: the complete config was refused: %s\n", error.what());
        ++failures;
    }

    // A wrong architecture is refused before any dimension is read.
    try {
        artifact::Json config = text_config();
        config["architectures"] = artifact::Json::array({"Qwen4ExpForCausalLM"});
        (void)parse_config(with_text(std::move(config)), models::LoadOptions{});
        std::fprintf(stderr, "FAIL: a wrong architecture was accepted\n");
        ++failures;
    } catch (const artifact::ArtifactError&) {
        // expected
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: wrong architecture refused with the wrong error: %s\n", error.what());
        ++failures;
    }

    // An mHC width that is not hidden_size * streams is refused.
    try {
        artifact::Json config = text_config();
        config["mhc"]["width"] = 999;
        (void)parse_config(with_text(std::move(config)), models::LoadOptions{});
        std::fprintf(stderr, "FAIL: an inconsistent mHC width was accepted\n");
        ++failures;
    } catch (const artifact::ArtifactError&) {
        // expected
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: bad mHC width refused with the wrong error: %s\n", error.what());
        ++failures;
    }

    std::printf("%s DeepSeek-V4.1 config parsing\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}