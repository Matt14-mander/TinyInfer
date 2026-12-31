#include "tinyinfer/tinyinfer.h"

#include <charconv>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: tinyinfer_graph_transformer MODEL.onnx TOKEN0 TOKEN1 TOKEN2\n";
        return 2;
    }
    try {
        tinyinfer::Tensor tokens = tinyinfer::Tensor::from_vector({3, 5}, std::vector<float>(15));
        for (int i = 0; i < 3; ++i) {
            const std::string_view arg(argv[i + 2]);
            int token = 0;
            auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), token);
            if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || token < 0 ||
                token >= 5)
                throw std::invalid_argument("expected token ID in [0, 4]");
            tokens.at({i, token}) = 1;
        }
        const auto model = tinyinfer::onnx::OnnxImporter{}.load(argv[1]);
        const auto optimized = tinyinfer::optimizer::GemmActivationFusionPass{}.run(model);
        tinyinfer::CpuExecutionPlan plan(optimized.model);
        auto context = plan.create_context();
        context.bind_input("tokens", std::move(tokens));
        context.run();
        auto logits = context.output("logits");
        if (logits.shape() != tinyinfer::Shape{3, 5})
            throw std::invalid_argument("expected [3, 5] logits");
        std::cout << "Logits by position: " << logits << '\n';
        const auto* last = logits.data<float>() + 2 * 5;
        std::cout << "Next token: " << std::max_element(last, last + 5) - last << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
