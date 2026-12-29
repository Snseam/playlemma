// Only canonical, fixed-width GD108 declarations cross this offline boundary.
#include <chalkstub/record_lookup.hpp>

extern "C" int gd_lookup_v1(const std::uint8_t* table, std::size_t bytes,
                            const std::uint8_t* key, std::size_t length) noexcept {
    constexpr std::size_t width = 14;
    if (!table || !key || !bytes || bytes > width * 4096 || bytes % width ||
        length != width) return -2;
    auto index = chalkstub::first_record<width>({table, bytes}, {key, length});
    return index ? static_cast<int>(*index) : -1;
}
