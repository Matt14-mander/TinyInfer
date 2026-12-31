#include "../src/backend/cpu/int4_probe.h"
#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace tinyinfer;
using namespace tinyinfer::cpu;
using Tokens = std::vector<std::int32_t>;

double log_partition(const Tensor& logits) {
    const auto* x = logits.data<float>();
    const double top = *std::max_element(x, x + logits.numel());
    double z = 0;
    for (std::size_t i = 0; i < logits.numel(); ++i)
        z += std::exp(x[i] - top);
    return top + std::log(z);
}

std::pair<double, double> measure(const Tensor& ref, const Tensor& test) {
    const auto* a = ref.data<float>();
    const auto* b = test.data<float>();
    const auto za = log_partition(ref), zb = log_partition(test);
    double kl = 0, sq = 0;
    for (std::size_t i = 0; i < ref.numel(); ++i) {
        const double d = double(a[i]) - b[i];
        kl += std::exp(a[i] - za) * (d + zb - za);
        sq += d * d;
    }
    if (!std::isfinite(kl) || kl < -1e-8)
        throw std::runtime_error("invalid KL divergence");
    return {std::max(0., kl), std::sqrt(sq / ref.numel())};
}
} // namespace

int main(int argc, char** argv) try {
    const bool labeled = argc == 5 && std::string(argv[4]) == "labeled";
    const bool joint = labeled || (argc == 5 && std::string(argv[4]) == "joint");
    if (argc != 4 && !joint)
        throw std::invalid_argument("expected model.mpf calibration.txt group [joint|labeled]");
    const auto group = std::stoul(argv[3]);
    std::ifstream input(argv[2]);
    std::vector<Tokens> probes;
    Tokens targets;
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        Tokens ids;
        for (int id; row >> id;)
            ids.push_back(id);
        if (!row.eof() || ids.empty())
            throw std::invalid_argument("invalid calibration tokens");
        if (labeled) {
            // Split before Prefill so the held-out next token is never visible.
            if (ids.size() < 2 || ids.size() > 65)
                throw std::invalid_argument("expected prefix and one target");
            targets.push_back(ids.back());
            ids.pop_back();
        }
        probes.push_back(std::move(ids));
    }
    if (probes.empty())
        throw std::invalid_argument("no calibration samples");
    auto a = load_mpfx_decoder(argv[1], 64, WeightLayout::Int8Panel64, {group, false});
    for (int id : targets)
        if (id < 0 || id >= a.config.vocabulary)
            throw std::invalid_argument("invalid calibration target");
    auto b = load_mpfx_decoder(argv[1], 64, WeightLayout::Int4K4, {group, false});
    a.plan.preinterleave_w8a8();
    const auto total = a.plan.packed_weight_bytes();
    const auto base = b.plan.packed_weight_bytes();
    auto pool = std::make_shared<ThreadPool>(16, ThreadPolicy::Hybrid, CoreAffinity::Unbound, 40);
    auto forward = [&](DecoderPlan& plan) {
        auto ctx = plan.create_context();
        ctx.set_thread_pool(pool);
        std::vector<Tensor> logits;
        for (const auto& ids : probes) {
            ctx.reset();
            logits.push_back(ctx.prefill(ids));
        }
        return logits;
    };
    const auto reference = forward(a.plan);
    if (joint) {
        // One complete mask per line. Keep both plans resident across search rounds.
        // The last bit denotes the output head. Only exchange changed matrices.
        const std::size_t count = 7 * a.config.layers;
        std::string active(count + 1, '0');
        for (std::string mask; std::getline(std::cin, mask);) {
            if (mask.size() != active.size() || mask.find_first_not_of("01") != std::string::npos)
                throw std::invalid_argument("invalid joint calibration mask");
            for (std::size_t i = 0; i <= count; ++i) {
                if (active[i] != mask[i])
                    Int4Probe::exchange(a.plan,
                                        b.plan,
                                        i / 7,
                                        i == count ? Projection::Head
                                                   : static_cast<Projection>(i % 7));
            }
            active = mask;
            const auto results = forward(b.plan);
            double loss = 0, nll = 0;
            for (std::size_t i = 0; i < probes.size(); ++i) {
                loss += measure(reference[i], results[i]).first;
                if (labeled)
                    nll += log_partition(results[i]) - results[i].data<float>()[targets[i]];
            }
            if (!std::isfinite(nll))
                throw std::runtime_error("invalid calibration NLL");
            std::cout << b.plan.packed_weight_bytes() << ' ' << std::setprecision(15)
                      << loss / probes.size();
            if (labeled)
                std::cout << ' ' << nll / probes.size();
            std::cout << std::endl;
        }
        return 0;
    }
    std::cout << std::setprecision(12)
              << "group,base_bytes,layer,projection,extra_bytes,sample,kl,rmse\n";
    const char* names[] = {"q", "k", "v", "o", "up", "gate", "down", "head", "layer"};
    auto probe = [&](int layer, int kind) {
        auto toggle = [&] {
            const int first = kind == 8 ? 0 : kind;
            const int end = kind == 8 ? 7 : kind + 1;
            for (int i = first; i < end; ++i)
                Int4Probe::exchange(a.plan, b.plan, layer, static_cast<Projection>(i));
        };
        toggle();
        const auto cost = total - a.plan.packed_weight_bytes();
        const auto results = forward(a.plan);
        toggle();
        for (std::size_t i = 0; i < probes.size(); ++i) {
            std::cout << group << ',' << base << ',' << layer << ',' << names[kind] << ',' << cost
                      << ',' << i;
            const auto [kl, rmse] = measure(reference[i], results[i]);
            std::cout << ',' << kl << ',' << rmse << '\n';
        }
        std::cout.flush();
    };
    probe(-1, 7);
    for (int layer = 0; layer < a.config.layers; ++layer) {
        for (int i = 0; i < 7; ++i)
            probe(layer, i);
        probe(layer, 8);
    }
    const auto replay = forward(a.plan);
    for (std::size_t i = 0; i < probes.size(); ++i)
        if (!std::equal(reference[i].data<float>(),
                        reference[i].data<float>() + reference[i].numel(),
                        replay[i].data<float>()))
            throw std::runtime_error("reference not restored");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
