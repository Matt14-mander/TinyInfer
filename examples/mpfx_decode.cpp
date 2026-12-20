#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <iostream>

int main(int argc, char** argv) try {
    const bool mapped = argc >= 2 && std::string(argv[1]) == "--map";
    if (argc < (mapped ? 4 : 3)) {
        std::cerr << "usage: tinyinfer_mpfx_decode [--map] model.mpf|model.mpfq token_id [token_id ...]\n";
        return 2;
    }
    std::vector<std::int32_t> ids;
    for (int i = mapped ? 3 : 2; i < argc; ++i) {
        std::size_t end = 0;
        const int id = std::stoi(argv[i], &end);
        if (argv[i][end]) throw std::invalid_argument("invalid token ID");
        ids.push_back(id);
    }
    auto model = mapped ? tinyinfer::cpu::map_mpfx_decoder(argv[2])
                        : tinyinfer::cpu::load_mpfx_decoder(argv[1]);
    auto ctx = model.plan.create_context();
    auto logits = ctx.prefill(ids);
    std::cout << "layers=" << model.config.layers << " vocab=" << model.config.vocabulary
              << " context=" << model.config.context << "\ngreedy:";
    for (int i = 0; i < 8; ++i) {
        const auto* data = logits.data<float>();
        const auto id = static_cast<std::int32_t>(std::max_element(data, data + logits.numel()) - data);
        std::cout << ' ' << id;
        if (id == model.config.eos || i == 7 || ctx.length() == static_cast<std::size_t>(model.config.context))
            break;
        logits = ctx.decode(id);
    }
    std::cout << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
