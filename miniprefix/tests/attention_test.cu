#include "attention_cases.cuh"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    try {
        const bool required = argc == 2 && std::string(argv[1]) == "--require-device";
        if (argc != 1 && !required)
            throw std::invalid_argument("expected [--require-device]");
        int passed = 0;
        const int status = miniprefix::attention_test::run_cases(
            required, false, [&](const auto&, const auto&) { ++passed; });
        if (status == 0)
            std::cout << passed << " CUDA attention cases passed\n";
        return status;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
