// CPU-only Strata tokenizer dump for Phase 11.5 parity checks (no GPU / engine load).
#include "nc_tekken.hpp"
#include <cstdio>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s PACK|GGUF CORPUS\n", argv[0]); return 2; }
    strata::nemochonk::TekkenTokenizer tok;
    std::string err;
    if (!tok.load_auto(argv[1], err)) { std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str()); return 1; }
    std::ifstream in(argv[2], std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open corpus %s\n", argv[2]); return 1; }
    std::string line;
    int idx = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        auto ids = tok.encode_plain(line);
        std::printf("%d\t%zu", idx, ids.size());
        for (int id : ids) std::printf(" %d", id);
        std::printf("\n");
        ++idx;
    }
    return 0;
}
