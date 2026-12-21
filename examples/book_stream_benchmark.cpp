#include "../src/lerch_moe.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

int main() {
    using dense_ai::LerchMoE;
    std::ifstream ifs("/tmp/alice_full.txt");
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::string text;
    bool prev_sp = false;
    for (size_t i = 1500; i + 2000 < raw.size(); ++i) {
        int id = LerchMoE::char_to_id(raw[i]);
        if (id == 0) { if (!prev_sp) { text.push_back(' '); prev_sp = true; } }
        else { text.push_back(LerchMoE::id_to_char(id)); prev_sp = false; }
    }

    LerchMoE moe;
    auto t0 = std::chrono::high_resolution_clock::now();
    double loss_start = 0.0, loss_end = 0.0, dummy = 0.0;
    int hits_end = 0;
    const int N = static_cast<int>(text.size()) - 1;

    for (int i = 0; i < N; ++i) {
        int c_in  = LerchMoE::char_to_id(text[i]);
        int c_tgt = LerchMoE::char_to_id(text[i + 1]);
        auto probs = moe.step_probs(c_in, c_tgt, true, 0.55, dummy);
        int pred = static_cast<int>(std::max_element(probs.begin(), probs.end()) - probs.begin());
        if (i < 3000) loss_start += dummy / 3000.0;
        if (i >= N - 3000) { loss_end += dummy / 3000.0; if (pred == c_tgt) ++hits_end; }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Clean Prose Stream: " << N << " chars | Footprint: " << (moe.bytes() / 1024.0) << " KB\n";
    std::cout << "Online Training Time (whole book, 1 CPU core): " << ms << " ms (" << (ms * 1000.0 / N) << " us/char)\n";
    std::cout << "Cross-Entropy Loss: start=" << loss_start << " -> end=" << loss_end << " | True Top-1 Acc: " << (100.0 * hits_end / 3000.0) << "%\n";

    moe.reset_state();
    std::mt19937 rng(42);
    std::string prompt = "alice was beginning to get ";
    std::array<double, LerchMoE::VOCAB> p{};
    for (char c : prompt) p = moe.step_probs(LerchMoE::char_to_id(c), -1, false, 0.0, dummy);
    std::cout << "Generated (Top-5 T=0.65): \"" << prompt;
    for (int g = 0; g < 80; ++g) {
        std::vector<std::pair<double, int>> topk;
        for (int v = 0; v < LerchMoE::VOCAB; ++v) topk.push_back({std::pow(p[v], 1.0 / 0.65), v});
        std::partial_sort(topk.begin(), topk.begin() + 5, topk.end(), std::greater<>());
        double sum_t = 0.0;
        for (int k = 0; k < 5; ++k) sum_t += topk[k].first;
        double r = std::uniform_real_distribution<double>(0.0, sum_t)(rng), acc = 0.0;
        int chosen = topk[0].second;
        for (int k = 0; k < 5; ++k) { acc += topk[k].first; if (r <= acc) { chosen = topk[k].second; break; } }
        std::cout << LerchMoE::id_to_char(chosen);
        p = moe.step_probs(chosen, -1, false, 0.0, dummy);
    }
    std::cout << "\"\n";
    return 0;
}
