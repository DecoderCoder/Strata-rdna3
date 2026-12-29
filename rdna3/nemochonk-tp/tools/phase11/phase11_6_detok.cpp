// CPU-only tokenizer decode helper for Phase 11.6 saved token IDs.
#include "nc_tekken.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s MODEL_FILE CSV_IDS\n", argv[0]); return 2; }
    strata::nemochonk::TekkenTokenizer tok;
    std::string err;
    if (!tok.load_auto(argv[1], err)) { std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str()); return 1; }
    std::string s = argv[2];
    size_t p = 0;
    while (p < s.size()) {
        size_t e = s.find(',', p);
        if (e == std::string::npos) e = s.size();
        if (e > p) {
            int id = std::atoi(s.substr(p, e - p).c_str());
            std::string piece = tok.decode_token(id, false);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
        }
        p = e + 1;
    }
    return 0;
}
