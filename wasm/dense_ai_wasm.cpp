#include "../src/lerch_moe.hpp"
#include <emscripten/emscripten.h>
#include <cstring>
#include <random>
#include <string>

static dense_ai::LerchMoE g_moe;
static std::string g_gen_buf;
static std::mt19937 g_rng(42);

extern "C" {

EMSCRIPTEN_KEEPALIVE int get_state_bytes() {
    return static_cast<int>(sizeof(g_moe));
}

EMSCRIPTEN_KEEPALIVE uint8_t* get_state_ptr() {
    return reinterpret_cast<uint8_t*>(&g_moe);
}

EMSCRIPTEN_KEEPALIVE void reset_context() {
    g_moe.reset_state();
}

// Train online on a UTF-8 text chunk (returns average cross-entropy loss)
EMSCRIPTEN_KEEPALIVE double train_chunk(const char* ptr, int len, double lr) {
    if (len < 2) return 0.0;
    double sum_loss = 0.0, l = 0.0;
    int steps = 0;
    for (int i = 0; i + 1 < len; ++i) {
        int c_in  = dense_ai::LerchMoE::char_to_id(static_cast<unsigned char>(ptr[i]));
        int c_tgt = dense_ai::LerchMoE::char_to_id(static_cast<unsigned char>(ptr[i + 1]));
        g_moe.step_probs(c_in, c_tgt, true, lr, l);
        sum_loss += l;
        ++steps;
    }
    return steps > 0 ? (sum_loss / steps) : 0.0;
}

// Generate continuation from prompt with Top-5 temperature sampling
EMSCRIPTEN_KEEPALIVE const char* generate_text(const char* prompt, int gen_len, double temp) {
    g_moe.reset_state();
    double dummy = 0.0;
    std::array<double, dense_ai::LerchMoE::VOCAB> p{};
    int plen = static_cast<int>(std::strlen(prompt));
    if (plen == 0) p = g_moe.step_probs(0, -1, false, 0.0, dummy);
    for (int i = 0; i < plen; ++i)
        p = g_moe.step_probs(dense_ai::LerchMoE::char_to_id(static_cast<unsigned char>(prompt[i])), -1, false, 0.0, dummy);

    g_gen_buf.clear();
    for (int g = 0; g < gen_len; ++g) {
        std::vector<std::pair<double, int>> topk;
        for (int v = 0; v < dense_ai::LerchMoE::VOCAB; ++v)
            topk.push_back({std::pow(std::max(p[v], 1e-12), 1.0 / std::max(temp, 0.1)), v});
        std::partial_sort(topk.begin(), topk.begin() + 5, topk.end(), std::greater<>());
        double sum_t = 0.0;
        for (int k = 0; k < 5; ++k) sum_t += topk[k].first;
        double r = std::uniform_real_distribution<double>(0.0, sum_t)(g_rng), acc = 0.0;
        int chosen = topk[0].second;
        for (int k = 0; k < 5; ++k) { acc += topk[k].first; if (r <= acc) { chosen = topk[k].second; break; } }
        g_gen_buf.push_back(dense_ai::LerchMoE::id_to_char(chosen));
        p = g_moe.step_probs(chosen, -1, false, 0.0, dummy);
    }
    return g_gen_buf.c_str();
}

} // extern "C"
