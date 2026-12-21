#include "core/file_read_queue.h"
#include <cstring>
#include <vector>
#ifdef __linux__
#include <unistd.h>
#endif
int main() {
#ifdef __linux__
    char path[] = "cold-read-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    struct Cleanup {
        int fd;
        char* path;
        ~Cleanup() { close(fd); unlink(path); }
    } cleanup{fd, path};
    constexpr std::size_t size = 1671168;
    alignas(512) static std::uint8_t out[size];
    std::vector<std::uint8_t> input(size + 512), ref(size);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = std::uint8_t(i ^ (i >> 9) ^ (i >> 15));
    if (write(fd, input.data(), input.size()) != ssize_t(input.size()) ||
        pread(fd, ref.data(), size, 512) != ssize_t(size)) return 1;
    const std::filesystem::path paths[]{path};
    auto queue = ninfer::FileReadQueue::open(paths, true, 2);
    if (!queue) return 77;
    const ninfer::QueuedFileRead batch[]{{0, 512, out, true}};
    try { queue->read(batch); }
    catch (const ninfer::DirectReadUnsupported&) { return 77; }
    return std::memcmp(ref.data(), out, size) != 0;
#else
    return 77;
#endif
}
