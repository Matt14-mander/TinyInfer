#include "tinyinfer/backend/cpu/mpfx_decoder.h"

#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    const bool mapped = argc == 5 && std::string_view(argv[3]) == "--mapped-plan";
    const bool segmented = argc == 5 && std::string_view(argv[3]) == "--segmented-plan";
    if (segmented || mapped || (argc == 5 && std::string_view(argv[3]) == "--int4-plan")) {
        auto plan = tinyinfer::cpu::read_int4_plan(argv[4]);
        if (segmented)
            tinyinfer::cpu::export_segmented_mpfx(argv[1], argv[2], plan);
        else if (mapped)
            tinyinfer::cpu::export_mapped_mpfx(argv[1], argv[2], plan);
        else
            tinyinfer::cpu::export_int4_mpfx(argv[1], argv[2], plan);
        std::cout << (segmented ? "MPFQ0004 group="
                      : mapped  ? "MPFQ0003 group="
                                : "MPFQ0002 group=")
                  << plan.quantization.group_size
                  << " head=" << (plan.overrides.int8_head ? "int8" : "int4") << '\n';
        return 0;
    }
    if (argc < 3 || argc > 5) {
        std::cerr << "usage: tinyinfer_mpfx_quantize source.mpf new.mpfq [32|64|128] "
                     "[int8|fp32|int4] OR --int4-plan|--mapped-plan|--segmented-plan file.plan\n";
        return 2;
    }
    tinyinfer::cpu::Int8Options options;
    if (argc >= 4) {
        const std::string_view group(argv[3]);
        if (group != "32" && group != "64" && group != "128")
            throw std::invalid_argument("expected group size 32, 64 or 128");
        options.group_size = std::stoul(argv[3]);
    }
    if (argc == 5) {
        const std::string_view head(argv[4]);
        if (head == "int4") {
            tinyinfer::cpu::export_int4_mpfx(argv[1], argv[2], {options, {}});
            std::cout << "MPFQ0002 group=" << options.group_size << " head=int4\n";
            return 0;
        }
        if (head != "int8" && head != "fp32")
            throw std::invalid_argument("expected int8, fp32 or int4");
        options.fp32_head = head == "fp32";
    }
    tinyinfer::cpu::export_int8_mpfx(argv[1], argv[2], options);
    std::cout << "MPFQ0001 group=" << options.group_size
              << " head=" << (options.fp32_head ? "fp32" : "int8") << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
