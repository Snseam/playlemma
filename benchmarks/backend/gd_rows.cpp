// Experimental GD108 adapter for benchmarks/guandan/frontier/external.py.
#include <chalkstub/feature_rows.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace {
using std::size_t;
using std::uint8_t;

constexpr size_t max_actions = 4096;
constexpr size_t max_history = 440;  // Same bound as the offline DanZero replay.
constexpr size_t faces = 54;
constexpr size_t common_size = 513;
constexpr size_t action_bytes = 14;
using Row = chalkstub::CountRow<10>;

// Raw suit order is SHCD. DanZero's INDEX is rank-major, with suits HSCD.
constexpr uint8_t column(uint8_t card) noexcept {
    constexpr uint8_t suit[] = {1, 0, 2, 3};
    if (card >= 8 && card < 60)
        return static_cast<uint8_t>((card / 4 - 2) * 4 + suit[card % 4]);
    if (card == 60) return 52;
    if (card == 64) return 53;
    return faces;  // Invalid, including gaps between the jokers.
}

void wild_flags(std::span<const float, faces> hand, size_t level,
                std::span<float, 12> flags) noexcept {
    const size_t wild = (level - 2) * 4;
    if (hand[wild] == 0) return;
    flags[0] = 1;

    // Count occupied suits, even when both copies of a face are held.
    std::array<int, 52> natural{};
    std::array<int, 13> freq{};
    for (size_t i = 0; i < natural.size(); ++i) {
        natural[i] = i != wild && hand[i] > 0;
        freq[i / 4] += natural[i];
    }
    // Preserve range(32) exactly: the five-rank windows stop at K.
    for (size_t start = 0; start < 32; ++start) {
        int hits = 0;
        for (size_t i = start; i < start + 20; i += 4) hits += natural[i];
        if (hits >= 4) {
            flags[1] = 1;
            break;
        }
    }
    const int maximum = std::clamp(*std::max_element(freq.begin(), freq.end()), 1, 6);
    std::fill(flags.begin() + (8 - maximum), flags.begin() + 8, 1.0f);
    flags[8] = freq[9] && freq[10] && freq[11] && freq[12];
    for (size_t i = 1; i < freq.size(); ++i) {
        const int x = freq[i - 1], y = freq[i];
        if (std::min(x, y) == 2 && std::max(x, y) >= 3) flags[9] = 1;
        if (x == 2 && y == 2) flags[11] = 1;
    }
    for (size_t i = 2; i < freq.size(); ++i) {
        const int x = freq[i - 2], y = freq[i - 1], z = freq[i];
        if (std::min({x, y, z}) == 1 && (x >= 2) + (y >= 2) + (z >= 2) >= 2)
            flags[10] = 1;
    }
}

bool encode_view(const uint8_t* view, size_t bytes,
                 std::span<float, common_size> common) noexcept {
    if (bytes < 6 || bytes > 6 + 27 + 2 * max_history + 108) return false;
    const size_t seat = view[0], level = view[1];
    const auto counts = std::span<const uint8_t, 4>{view + 2, 4};
    if (seat >= 4 || level < 2 || level > 14) return false;
    for (auto n : counts) if (n > 27) return false;
    if (!counts[seat] || bytes - 6 < counts[seat]) return false;

    auto hand = common.first<54>();
    auto unseen = common.subspan<66, 54>();
    auto last = common.subspan<120, 54>();
    auto mate_last = common.subspan<174, 54>();
    std::fill(unseen.begin(), unseen.end(), 2.0f);
    std::fill(last.begin(), last.end(), -1.0f);
    std::fill(mate_last.begin(), mate_last.end(), -1.0f);

    size_t pos = 6;
    for (size_t i = 0; i < counts[seat]; ++i) {
        const auto col = column(view[pos++]);
        if (col >= faces || --unseen[col] < 0) return false;
        ++hand[col];
    }
    wild_flags(hand, level, common.subspan<54, 12>());

    const size_t previous = (seat + 3) % 4, mate = seat ^ 2;
    size_t records = 0, final_seat = 4;
    std::array<size_t, 4> played{};
    while (pos < bytes) {
        if (bytes - pos < 2 || ++records > max_history) return false;
        const size_t player = view[pos++];
        const size_t n = view[pos++];
        if (player >= 4 || n > 10 || n > bytes - pos) return false;
        played[player] += n;
        if (played[player] > 27) return false;
        final_seat = player;
        const size_t relative = (player + 4 - seat) % 4;
        // A pass replaces the entire preceding move with zeros.
        if (player == previous) std::fill(last.begin(), last.end(), 0.0f);
        if (player == mate && counts[mate])
            std::fill(mate_last.begin(), mate_last.end(), 0.0f);
        for (size_t i = 0; i < n; ++i) {
            const auto col = column(view[pos++]);
            if (col >= faces || --unseen[col] < 0) return false;
            if (relative) ++common[228 + (relative - 1) * faces + col];
            if (player == previous) ++last[col];
            if (player == mate && counts[mate]) ++mate_last[col];
        }
    }
    // An out previous seat is visible only immediately after its final play.
    // A live seat skipped on wind is encoded like a pass.
    if (records && final_seat != previous)
        std::fill(last.begin(), last.end(), counts[previous] ? 0.0f : -1.0f);

    for (size_t i = 0; i < 3; ++i) {
        common[390 + 28 * i + counts[(seat + i + 1) % 4]] = 1;
        common[474 + 13 * i + (level - 2)] = 1;
    }
    return true;
}

constexpr bool valid_rank(uint8_t rank) noexcept {
    return rank == 0 || (rank >= 2 && rank <= 16);
}
}  // namespace

// The caller supplies count complete 14-byte records. Move legality is checked
// by the game engine; only their packed representation is decoded here.
extern "C" int gd_rows_v1(const std::uint8_t* view, std::size_t view_bytes,
                          const std::uint8_t* actions, std::size_t count,
                          float* output, std::size_t output_floats) noexcept {
    if (!view || !actions || !output || count == 0 || count > max_actions ||
        output_floats != count * (common_size + faces))
        return -1;

    std::array<float, common_size> common{};
    if (!encode_view(view, view_bytes, common)) return -2;

    std::array<Row, max_actions> rows{};
    for (std::size_t i = 0; i < count; ++i) {
        const auto* a = actions + i * action_bytes;
        auto& row = rows[i];
        row.size = a[3];
        if (a[0] > 10 || !valid_rank(a[1]) || !valid_rank(a[2]) ||
            row.size > row.columns.size() || (a[0] == 0) != (row.size == 0))
            return -3;
        for (std::size_t j = 0; j < row.size; ++j) {
            const auto col = column(a[4 + j]);
            if (col >= faces) return -3;
            row.columns[j] = col;
        }
        for (std::size_t j = row.size; j < row.columns.size(); ++j)
            if (a[4 + j] != 0) return -3;
    }
    return chalkstub::write_count_rows<54, 10>(
               common, std::span<const Row>{rows.data(), count},
               std::span<float>{output, output_floats}) ? 0 : -4;
}
