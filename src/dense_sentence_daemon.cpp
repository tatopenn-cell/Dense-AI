#include "dense_sentence_qa.hpp"
#include <iostream>
#include <sstream>
#include <string>

int main() {
    dense_ai::SentenceQAEngine engine;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.rfind("INGEST\t", 0) == 0) {
            // Format: INGEST\t<priority>\t<source>\t<escaped_text>
            size_t p1 = line.find('\t', 7);
            size_t p2 = (p1 != std::string::npos) ? line.find('\t', p1 + 1) : std::string::npos;
            if (p2 == std::string::npos) continue;
            float prio = std::stof(line.substr(7, p1 - 7));
            std::string src = line.substr(p1 + 1, p2 - p1 - 1);
            std::string txt = line.substr(p2 + 1);
            size_t n = engine.ingest_document(txt, src, prio);
            std::cout << "OK " << n << " " << engine.sentence_count() << "\n" << std::flush;
        } else if (line.rfind("ASK\t", 0) == 0) {
            std::string q = line.substr(4);
            std::string ans = engine.answer(q);
            // Escape newlines for single-line IPC protocol
            std::string esc;
            for (char c : ans) {
                if (c == '\n') esc += "\\n";
                else esc.push_back(c);
            }
            std::cout << "ANS\t" << esc << "\n" << std::flush;
        }
    }
    return 0;
}
