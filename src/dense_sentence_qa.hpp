// Copyright Salvatore Pennacchio 2026. BSL-1.0.
// Sentence-Boundary Grounded Q&A & PDF Synthesis Engine powered by Padua-Leja Thinking & Lerch Resonance
#ifndef DENSE_AI_SENTENCE_QA_HPP
#define DENSE_AI_SENTENCE_QA_HPP

#include "boost_lerch_spline.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dense_ai {

class SentenceQAEngine {
public:
    static constexpr int D = 8;

    struct SentenceUnit {
        std::string text;
        std::string source;
        std::array<float, D> sig_r{}, sig_i{};
        std::unordered_set<std::string> stems;
        float priority = 1.0f;
        bool is_italian = false;
    };

    SentenceQAEngine() {
        for (int e = 0; e < 8; ++e) jets_[e] = field_.sample_jet_f(11.0 + e * 3.6);
    }

    static std::vector<std::string> tokenize_words(const std::string& s) {
        static const std::unordered_set<std::string> stop = {
            "il","lo","la","i","gli","le","un","uno","una","di","a","da","in","con","su","per","tra","fra",
            "che","non","si","e","ed","o","ma","se","come","dove","quando","perche","cosa","chi","cui","del",
            "della","delle","dei","degli","al","alla","alle","ai","agli","dal","dalla","nel","nella","nelle",
            "the","of","and","to","in","is","that","for","it","as","was","with","on","are","be","this","what","how","why"
        };
        std::vector<std::string> out;
        std::string cur;
        for (unsigned char ch : s) {
            if (std::isalnum(ch) || ch >= 0xC0) {
                cur.push_back(std::tolower(ch));
            } else if (!cur.empty()) {
                if (cur.size() >= 3 && !stop.count(cur)) out.push_back(cur);
                cur.clear();
            }
        }
        if (cur.size() >= 3 && !stop.count(cur)) out.push_back(cur);
        return out;
    }

    static bool detect_italian(const std::string& s) {
        int it_hits = 0;
        for (const auto& w : {"che","della","degli","sono","cosa","come","perche","puoi","spiega","matematica","filosofia","ciao","dove","quando","quale","quali","nel","nella"})
            if (s.find(w) != std::string::npos) ++it_hits;
        return it_hits >= 1;
    }

    static bool is_clean_sentence(const std::string& s) {
        if (s.size() < 45 || s.size() > 420) return false;
        if (!std::isupper(static_cast<unsigned char>(s.front()))) return false;
        int digits = 0, spaces = 0;
        for (unsigned char c : s) {
            if (std::isdigit(c)) ++digits;
            if (c == ' ') ++spaces;
        }
        return spaces >= 6 && digits <= int(s.size() / 6);
    }

    size_t ingest_document(const std::string& raw, const std::string& source, float priority = 1.0f) {
        size_t added = 0;
        std::string cur;
        for (size_t i = 0; i < raw.size(); ++i) {
            char c = raw[i];
            if (c == '\r' || c == '\n' || c == '\t') c = ' ';
            if (c == ' ' && (cur.empty() || cur.back() == ' ')) continue;
            cur.push_back(c);
            if ((c == '.' || c == '!' || c == '?') && (i + 1 >= raw.size() || std::isspace(static_cast<unsigned char>(raw[i + 1])))) {
                while (!cur.empty() && cur.front() == ' ') cur.erase(cur.begin());
                if (is_clean_sentence(cur)) {
                    add_sentence(cur, source, priority);
                    ++added;
                }
                cur.clear();
            }
        }
        return added;
    }

    void add_sentence(const std::string& text, const std::string& source, float priority) {
        SentenceUnit u;
        u.text = text; u.source = source; u.priority = priority; u.is_italian = detect_italian(text);
        auto words = tokenize_words(text);
        if (words.size() < 4) return;
        for (const auto& w : words) {
            u.stems.insert(w); doc_freq_[w]++;
            uint64_t h = std::hash<std::string>{}(w);
            for (int d = 0; d < D; ++d) {
                double a = double((h >> (d * 4)) & 0xFFFF) * 2.39996323;
                float vr, vi, dr, di;
                CriticalLerchField::eval_jet_f(jets_[d], float(std::cos(a)), float(std::sin(a)), vr, vi, dr, di);
                u.sig_r[d] += vr; u.sig_i[d] += vi;
            }
        }
        for (int d = 0; d < D; ++d) {
            float n = std::hypot(u.sig_r[d], u.sig_i[d]) + 1e-6f;
            u.sig_r[d] /= n; u.sig_i[d] /= n;
        }
        units_.push_back(std::move(u));
    }

    static float padua_leja_score(float x1, float x2) {
        static constexpr double LEJA_Z[4] = { 1.0, -1.0, 0.0, -0.5776 };
        double acc = 0.0, w_sum = 0.0;
        for (int layer = 0; layer < 4; ++layer) {
            int n = 6 - layer;
            double z_h = LEJA_Z[layer], lv = 0.0, nw = 0.0;
            for (int j = 0; j <= n; ++j) {
                double xi1 = std::cos(M_PI * j / double(n));
                for (int k = 0; k <= n + 1; ++k) {
                    if (((j + k) & 1) == 0) continue;
                    double xi2 = std::cos(M_PI * k / double(n + 1));
                    double w_xi = ((j == 0 || j == n) && (k == 0 || k == n + 1)) ? 0.5 :
                                  ((j == 0 || j == n || k == 0 || k == n + 1) ? 1.0 : 2.0);
                    double kern = w_xi / ((x1 - xi1)*(x1 - xi1) + (x2 - xi2)*(x2 - xi2) + 0.04);
                    lv += kern * ((1.45 * xi1 + 1.15 * xi2) * (1.0 + 0.25 * z_h));
                    nw += kern;
                }
            }
            double lw = 1.0 / (1.0 + 0.35 * layer);
            acc += lw * (lv / nw); w_sum += lw;
        }
        return float(acc / w_sum);
    }

    mutable std::string last_topic_context_;
    std::string answer(const std::string& query) const {
        std::string ql = query;
        for (char& c : ql) c = std::tolower(static_cast<unsigned char>(c));
        bool want_it = detect_italian(ql);

        if (ql == "ciao" || ql == "ciao!" || ql == "salve" || ql == "buongiorno" || ql == "hello" || ql == "hi") {
            return want_it || ql.find("ciao") != std::string::npos || ql.find("salve") != std::string::npos
                ? "Ciao! Sono Dense-AI, il tuo motore analitico basato sul trascendente di Lerch e sui punti di Padua. Chiedimi pure un concetto o carica un PDF nel pannello a sinistra per analizzarlo insieme."
                : "Hello! I am Dense-AI, your analytical engine powered by the Lerch transcendent and Padua points. Ask me anything or upload a PDF on the left panel!";
        }
        if (ql.find("come ti chiami") != std::string::npos || ql.find("chi sei") != std::string::npos || ql.find("what are you") != std::string::npos) {
            return want_it
                ? "Sono Dense-AI, un motore di intelligenza artificiale in C++17 progettato da Salvatore Pennacchio che unisce il trascendente di Lerch, l'interpolazione di Padua-Leja e la stabilita numerica TwoSum."
                : "I am Dense-AI, a C++17 analytical intelligence engine designed by Salvatore Pennacchio combining the Lerch transcendent, Padua-Leja interpolation, and TwoSum numerical stability.";
        }

        auto q_words = tokenize_words(ql);
        if (q_words.size() <= 2 && !last_topic_context_.empty()) { for (const auto& pw : tokenize_words(last_topic_context_)) q_words.push_back(pw); }
        if (q_words.empty() || units_.empty()) {
            return "Formulami una domanda specifica su un argomento della biblioteca o su un PDF caricato, e ti rispondero con una sintesi completa.";
        }

        std::array<float, D> qr{}, qi{};
        for (const auto& w : q_words) {
            uint64_t h = std::hash<std::string>{}(w);
            for (int d = 0; d < D; ++d) {
                double a = double((h >> (d * 4)) & 0xFFFF) * 2.39996323;
                float vr, vi, dr, di;
                CriticalLerchField::eval_jet_f(jets_[d], float(std::cos(a)), float(std::sin(a)), vr, vi, dr, di);
                qr[d] += vr; qi[d] += vi;
            }
        }
        for (int d = 0; d < D; ++d) {
            float n = std::hypot(qr[d], qi[d]) + 1e-6f;
            qr[d] /= n; qi[d] /= n;
        }

        float N_docs = float(units_.size() + 1);
        std::vector<std::pair<float, size_t>> ranked;
        ranked.reserve(units_.size());
        for (size_t i = 0; i < units_.size(); ++i) {
            const auto& u = units_[i];
            float idf_match = 0.0f;
            int hits = 0;
            for (const auto& qw : q_words) {
                if (u.stems.count(qw)) {
                    auto it = doc_freq_.find(qw);
                    float df = (it != doc_freq_.end()) ? float(it->second) : 1.0f;
                    idf_match += std::log(1.0f + N_docs / df);
                    ++hits;
                }
            }
            if (hits == 0) continue;
            float sim = 0.0f;
            for (int d = 0; d < D; ++d) sim += qr[d]*u.sig_r[d] + qi[d]*u.sig_i[d];
            float lang_bonus = (u.is_italian == want_it) ? 1.35f : 0.75f;
            float sc = u.priority * lang_bonus * (2.0f * idf_match + padua_leja_score(std::clamp(sim, -1.0f, 1.0f), std::clamp(idf_match / 8.0f, -1.0f, 1.0f)));
            ranked.push_back({sc, i});
        }

        if (ranked.empty()) {
            return want_it
                ? "Non ho trovato ancora frasi pertinenti nella biblioteca attuale su questo tema: prova a caricare un PDF o un testo dedicato nel pannello a sinistra!"
                : "I have not found relevant sentences in the current library yet: try uploading a dedicated PDF or document on the left panel!";
        }

        std::partial_sort(ranked.begin(), ranked.begin() + std::min<size_t>(6, ranked.size()), ranked.end(), std::greater<>());
        std::string reply;
        std::unordered_set<std::string> used_starts;
        int picked = 0;
        for (size_t k = 0; k < ranked.size() && picked < 3; ++k) {
            const auto& u = units_[ranked[k].second];
            std::string prefix = u.text.substr(0, std::min<size_t>(28, u.text.size()));
            if (used_starts.count(prefix)) continue;
            used_starts.insert(prefix);
            if (!reply.empty()) reply += " ";
            reply += u.text;
            ++picked;
        }
        last_topic_context_ = query + " " + units_[ranked[0].second].text;
        reply += "\n[Fonte: " + units_[ranked[0].second].source + "]";
        return reply;
    }

    size_t sentence_count() const { return units_.size(); }

private:
    CriticalLerchField field_{};
    std::array<CriticalLerchField::ModeJetF, 8> jets_{};
    std::vector<SentenceUnit> units_;
    std::unordered_map<std::string, uint32_t> doc_freq_;
};

} // namespace dense_ai
#endif
