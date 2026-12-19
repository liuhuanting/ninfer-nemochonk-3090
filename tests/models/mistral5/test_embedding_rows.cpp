#include "models/mistral5/embedding_rows.h"

int main() {
    using ninfer::models::mistral5::EmbeddingRows;
    constexpr int width = 64, rows = 262144;
    std::vector<std::uint16_t> raw(rows * width);
    for (std::size_t i = 0; i < raw.size(); ++i)
        raw[i] = std::uint16_t(0x3f00 | (i * 71 % 128) | ((i / 13 % 2) << 15));
    std::int32_t ids[]{0, 1, 131072, 262143, 0, 131072};
    std::uint16_t special[]{0, 0x8000, 1, 0x8001, 127, 0x7f80, 0xff80, 0x7fc3, 0xff81};
    for (int id : ids) std::memcpy(&raw[id * width], special, sizeof special);
    EmbeddingRows encoded;
    if (!encoded.encode(raw, width)) return 1;
    std::uint16_t decoded[std::size(ids) * width];
    encoded.gather(ids, decoded);
    for (std::size_t i = 0; i < std::size(ids); ++i)
        if (std::memcmp(decoded + i * width, &raw[ids[i] * width], width * 2)) return 2;
    for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = std::uint16_t(i);
    if (encoded.encode(raw, width)) return 3;
}
