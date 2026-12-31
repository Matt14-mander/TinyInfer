#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <iostream>

int main(int argc, char** argv) try {
    using namespace tinyinfer::cpu;
    const std::string mode = argc >= 2 ? argv[1] : "";
    const bool segmented = mode == "--cost" || mode == "--async" || mode == "--adaptive" ||
                           mode == "--eager" || mode == "--demand" || mode == "--prefetch";
    const bool mapped = segmented || mode == "--map";
    if (argc < (mapped ? 4 : 3)) {
        std::cerr << "usage: tinyinfer_mpfx_decode "
                     "[--map|--eager|--demand|--prefetch|--async|--adaptive|--cost] "
                     "model.mpf|model.mpfq token_id [token_id ...]\n";
        return 2;
    }
    std::vector<std::int32_t> ids;
    for (int i = mapped ? 3 : 2; i < argc; ++i) {
        std::size_t end = 0;
        const int id = std::stoi(argv[i], &end);
        if (argv[i][end])
            throw std::invalid_argument("invalid token ID");
        ids.push_back(id);
    }
    const auto policy = mode == "--cost"       ? WeightLoading::AsyncCost
                        : mode == "--async"    ? WeightLoading::AsyncFixed
                        : mode == "--adaptive" ? WeightLoading::AsyncAdaptive
                        : mode == "--demand"   ? WeightLoading::OnDemand
                        : mode == "--prefetch" ? WeightLoading::Prefetch
                                               : WeightLoading::Eager;
    auto model = segmented ? map_segmented_mpfx(argv[2], std::nullopt, policy)
                 : mapped  ? map_mpfx_decoder(argv[2])
                           : load_mpfx_decoder(argv[1]);
    auto ctx = model.plan.create_context();
    auto logits = ctx.prefill(ids);
    std::cout << "layers=" << model.config.layers << " vocab=" << model.config.vocabulary
              << " context=" << model.config.context << "\ngreedy:";
    for (int i = 0; i < 8; ++i) {
        const auto* data = logits.data<float>();
        const auto id =
            static_cast<std::int32_t>(std::max_element(data, data + logits.numel()) - data);
        std::cout << ' ' << id;
        if (id == model.config.eos || i == 7 ||
            ctx.length() == static_cast<std::size_t>(model.config.context))
            break;
        logits = ctx.decode(id);
    }
    std::cout << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
