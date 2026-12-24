#include "boost_lerch_spline.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

constexpr int D = 8;
constexpr int TOP_V = 49152;

struct Expert {
    dense_ai::CriticalLerchField::ModeJetF jet;
    float gate_r[D]{}, gate_i[D]{}, Wr[D][D]{}, Wi[D][D]{};
};

struct Passage {
    std::array<float, D> sig_r{}, sig_i{};
    std::vector<int> cids;
    std::unordered_set<int> vocab_set;
    float boost = 1.0f;
};

inline float padua_leja_thinking_eval(float x1, float x2) {
    static constexpr double LEJA_Z[4] = { 1.0, -1.0, 0.0, -0.5776 };
    double acc = 0.0, w_sum = 0.0;
    for (int layer = 0; layer < 4; ++layer) {
        int n = 6 - layer;
        double z_h = LEJA_Z[layer], layer_val = 0.0, norm_w = 0.0;
        for (int j = 0; j <= n; ++j) {
            double xi1 = std::cos(M_PI * j / double(n));
            for (int k = 0; k <= n + 1; ++k) {
                if (((j + k) & 1) == 0) continue;
                double xi2 = std::cos(M_PI * k / double(n + 1));
                double w_xi = ((j == 0 || j == n) && (k == 0 || k == n + 1)) ? 0.5 :
                              ((j == 0 || j == n || k == 0 || k == n + 1) ? 1.0 : 2.0);
                double d2 = (x1 - xi1)*(x1 - xi1) + (x2 - xi2)*(x2 - xi2) + 0.04;
                double kern = w_xi / d2;
                layer_val += kern * ((1.45 * xi1 + 0.95 * xi2) * (1.0 + 0.25 * z_h));
                norm_w += kern;
            }
        }
        double lw = 1.0 / (1.0 + 0.35 * layer);
        acc += lw * (layer_val / norm_w); w_sum += lw;
    }
    return float(acc / w_sum);
}

int main(int argc, char** argv) {
    dense_ai::CriticalLerchField field;
    const std::string ckpt = argc > 1 ? argv[1] : "weights/coupled_l1.bin";
    uint64_t total_trained = 0;
    std::vector<int32_t> tok2c(200020, -1);
    std::vector<uint32_t> c2tok(TOP_V, 0);
    std::vector<std::array<float, D>> sem_r(TOP_V), sem_i(TOP_V);
    std::vector<float> idf(TOP_V, 1.0f);
    std::vector<Passage> passages;
    std::array<Expert, 8> exp{};

    for (int e = 0; e < 8; ++e) {
        exp[e].jet = field.sample_jet_f(11.0 + e * 3.6);
        for (int d = 0; d < D; ++d) {
            double a = (e * D + d) * 2.39996323;
            exp[e].gate_r[d] = float(std::cos(a)); exp[e].gate_i[d] = float(std::sin(a));
            exp[e].Wr[d][d] = 0.35f;
        }
    }

    auto index_passage = [&](const std::vector<int>& cids, float boost) {
        if (cids.size() < 8) return;
        Passage p; p.cids = cids; p.boost = boost;
        for (int c : cids) {
            p.vocab_set.insert(c);
            float w = idf[c];
            for (int d = 0; d < D; ++d) { p.sig_r[d] += w * sem_r[c][d]; p.sig_i[d] += w * sem_i[c][d]; }
        }
        for (int d = 0; d < D; ++d) {
            float n = std::hypot(p.sig_r[d], p.sig_i[d]) + 1e-6f;
            p.sig_r[d] /= n; p.sig_i[d] /= n;
        }
        passages.push_back(std::move(p));
    };

    {
        std::ifstream ifs("/tmp/library_200k.bin", std::ios::binary);
        ifs.seekg(0, std::ios::end);
        size_t total_file_toks = ifs.tellg() / sizeof(uint32_t);
        // Sample 24M tokens evenly across the 168M file in 2 seconds for fast lexical/episodic indexing
        // Read 12M tokens from the start (Italian Wikipedia + Math) + 12M from the end (FineWeb + OpenAssistant)
        size_t half = std::min<size_t>(total_file_toks / 2, 14000000);
        size_t read_toks = half * 2;
        std::vector<uint32_t> tokens(read_toks);
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(tokens.data()), half * sizeof(uint32_t));
        ifs.seekg((total_file_toks - half) * sizeof(uint32_t), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(tokens.data() + half), half * sizeof(uint32_t));

        std::vector<uint32_t> freq(200020, 0);
        for (uint32_t t : tokens) if (t < freq.size()) freq[t]++;
        std::vector<std::pair<uint32_t, uint32_t>> order;
        for (uint32_t v = 0; v < freq.size(); ++v) if (freq[v] > 0) order.push_back({freq[v], v});
        std::partial_sort(order.begin(), order.begin() + std::min<size_t>(TOP_V, order.size()), order.end(), std::greater<>());
        for (int i = 0; i < TOP_V && i < (int)order.size(); ++i) {
            tok2c[order[i].second] = i; c2tok[i] = order[i].second;
            idf[i] = std::log(1.0f + float(read_toks) / (5.0f + float(order[i].first)));
        }

        for (int i = 0; i < TOP_V; ++i)
            for (int d = 0; d < D; ++d) {
                double a = (i + 1) * (2.39996323 + 0.317 * d);
                sem_r[i][d] = float(std::cos(a)); sem_i[i][d] = float(std::sin(a));
            }
        for (size_t t = 1; t < read_toks; ++t) {
            int c = tok2c[tokens[t]], ctx = tok2c[tokens[t - 1]];
            if (c >= 0 && ctx >= 0 && tokens[t] != 199999 && tokens[t - 1] != 199999)
                for (int d = 0; d < D; ++d) {
                    sem_r[c][d] = 0.996f * sem_r[c][d] + 0.004f * sem_r[ctx][d];
                    sem_i[c][d] = 0.996f * sem_i[c][d] + 0.004f * sem_i[ctx][d];
                }
        }
        std::array<float, D> mr{}, mi{};
        for (int i = 0; i < TOP_V; ++i) for (int d = 0; d < D; ++d) { mr[d] += sem_r[i][d]; mi[d] += sem_i[i][d]; }
        for (int d = 0; d < D; ++d) { mr[d] /= TOP_V; mi[d] /= TOP_V; }
        for (int i = 0; i < TOP_V; ++i)
            for (int d = 0; d < D; ++d) {
                sem_r[i][d] -= mr[d]; sem_i[i][d] -= mi[d];
                float n = std::hypot(sem_r[i][d], sem_i[i][d]) + 1e-6f;
                sem_r[i][d] /= n; sem_i[i][d] /= n;
            }

        // Index 25,000 real passages from the library
        size_t stride = std::max<size_t>(55, read_toks / 50000);
        for (size_t pos = 0; pos + 45 < read_toks; pos += stride) {
            std::vector<int> chunk;
            for (size_t j = 0; j < 55; ++j) {
                if (tokens[pos + j] == 199999) break;
                int c = (tokens[pos + j] < 200020) ? tok2c[tokens[pos + j]] : -1;
                if (c >= 0) chunk.push_back(c);
            }
            index_passage(chunk, 1.0f);
        }
    }

    float zr[D]{}, zi[D]{};
    auto step_fn = [&](int cid, int tgt_cid, bool learn, float lr, std::array<float, D>& pr, std::array<float, D>& pi) -> float {
        for (int d = 0; d < D; ++d) {
            float al = (d < 4) ? 0.55f : 0.85f;
            float xr = sem_r[cid][d], xi = sem_i[cid][d];
            float nr = al * (zr[d]*xr - zi[d]*xi) + (1.0f - al) * xr;
            float ni = al * (zr[d]*xi + zi[d]*xr) + (1.0f - al) * xi;
            zr[d] = nr; zi[d] = ni;
        }
        int b0 = 0, b1 = 1; float s0 = -1e9f, s1 = -1e9f;
        for (int e = 0; e < 8; ++e) {
            float sc = 0.0f;
            for (int d = 0; d < D; ++d) sc += zr[d]*exp[e].gate_r[d] + zi[d]*exp[e].gate_i[d];
            if (sc > s0) { s1 = s0; b1 = b0; s0 = sc; b0 = e; } else if (sc > s1) { s1 = sc; b1 = e; }
        }
        pr.fill(0.0f); pi.fill(0.0f);
        int top[2] = {b0, b1}; float wg[2] = {0.65f, 0.35f};
        float fr[2][D], fi[2][D], dr, di;
        for (int k = 0; k < 2; ++k) {
            for (int d = 0; d < D; ++d) dense_ai::CriticalLerchField::eval_jet_f(exp[top[k]].jet, zr[d], zi[d], fr[k][d], fi[k][d], dr, di);
            for (int o = 0; o < D; ++o) {
                float sr = 0.0f, si = 0.0f;
                for (int i = 0; i < D; ++i) {
                    sr += fr[k][i]*exp[top[k]].Wr[o][i] - fi[k][i]*exp[top[k]].Wi[o][i];
                    si += fr[k][i]*exp[top[k]].Wi[o][i] + fi[k][i]*exp[top[k]].Wr[o][i];
                }
                pr[o] += wg[k] * sr; pi[o] += wg[k] * si;
            }
        }
        float mse = 0.0f;
        if (learn && tgt_cid >= 0) {
            for (int o = 0; o < D; ++o) {
                float er = pr[o] - sem_r[tgt_cid][o], ei = pi[o] - sem_i[tgt_cid][o];
                mse += er*er + ei*ei;
                for (int k = 0; k < 2; ++k) {
                    float slr = (lr * wg[k]) / float(D);
                    for (int i = 0; i < D; ++i) {
                        exp[top[k]].Wr[o][i] = 0.999999f * exp[top[k]].Wr[o][i] - slr * (er * fr[k][i] + ei * fi[k][i]);
                        exp[top[k]].Wi[o][i] = 0.999999f * exp[top[k]].Wi[o][i] - slr * (ei * fr[k][i] - er * fi[k][i]);
                    }
                }
            }
        }
        return mse / float(D);
    };

    
    {
        std::ifstream f(ckpt, std::ios::binary);
        if (f) {
            f.read(reinterpret_cast<char*>(&total_trained), sizeof(total_trained));
            for (int e = 0; e < 8; ++e) {
                f.read(reinterpret_cast<char*>(exp[e].Wr), sizeof(exp[e].Wr));
                f.read(reinterpret_cast<char*>(exp[e].Wi), sizeof(exp[e].Wi));
            }
        }
    }
    auto save_ckpt = [&]() {
        std::ofstream f(ckpt, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&total_trained), sizeof(total_trained));
        for (int e = 0; e < 8; ++e) {
            f.write(reinterpret_cast<const char*>(exp[e].Wr), sizeof(exp[e].Wr));
            f.write(reinterpret_cast<const char*>(exp[e].Wi), sizeof(exp[e].Wi));
        }
    };

    std::array<float, D> pr{}, pi{};
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd; iss >> cmd;
        if (cmd == "TRAIN") {
            std::vector<int> cids; uint32_t t;
            while (iss >> t) if (t < 200020 && tok2c[t] >= 0) cids.push_back(tok2c[t]);
            double m = 0.0;
            for (size_t i = 0; i + 1 < cids.size(); ++i) {
                m += step_fn(cids[i], cids[i+1], true, 0.025f, pr, pi); ++total_trained;
            }
            // Also index newly uploaded PDF/book passages with 1.4x priority!
            for (size_t pos = 0; pos + 35 < cids.size(); pos += 35) {
                std::vector<int> sub(cids.begin() + pos, cids.begin() + pos + 35);
                index_passage(sub, 1.4f);
            }
            save_ckpt();
            std::cout << "OK " << total_trained << " " << (cids.size() > 1 ? m / (cids.size() - 1) : 0.0) << "\n" << std::flush;
        } else if (cmd == "ASK") {
            std::fill(zr, zr + D, 0.0f); std::fill(zi, zi + D, 0.0f);
            std::vector<int> q_cids;
            std::array<float, D> qr{}, qi{};
            uint32_t t;
            while (iss >> t) {
                int c = (t < 200020 && tok2c[t] >= 0) ? tok2c[t] : -1;
                if (c >= 0) {
                    step_fn(c, -1, false, 0.0f, pr, pi);
                    q_cids.push_back(c);
                    float w = idf[c];
                    for (int d = 0; d < D; ++d) { qr[d] += w * sem_r[c][d]; qi[d] += w * sem_i[c][d]; }
                }
            }
            for (int d = 0; d < D; ++d) {
                float n = std::hypot(qr[d], qi[d]) + 1e-6f;
                qr[d] /= n; qi[d] /= n;
            }
            int best_idx = 0; float best_sc = -1e9f;
            for (int m = 0; m < (int)passages.size(); ++m) {
                const auto& p = passages[m];
                float sim = 0.0f, kw = 0.0f;
                for (int d = 0; d < D; ++d) sim += qr[d]*p.sig_r[d] + qi[d]*p.sig_i[d];
                for (int qc : q_cids) if (p.vocab_set.count(qc)) kw += idf[qc];
                float sc = p.boost * (2.5f * kw + padua_leja_thinking_eval(std::clamp(sim, -1.0f, 1.0f), std::clamp(kw / 10.0f, -1.0f, 1.0f)));
                if (sc > best_sc) { best_sc = sc; best_idx = m; }
            }
            for (int c : passages[best_idx].cids) {
                step_fn(c, -1, false, 0.0f, pr, pi);
                std::cout << c2tok[c] << " ";
            }
            std::cout << "\n" << std::flush;
        }
    }
    return 0;
}
