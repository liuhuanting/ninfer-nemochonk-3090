#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ninfer {
// One single-sequence, single-device trace per process. Times share the
// CUPTI clock. Delivery publishes route records before releasing its caller.
class RouteTrace {
public:
    explicit RouteTrace(const std::filesystem::path& path);
    ~RouteTrace();
    void begin();
    void draft(std::uint32_t proposed, std::uint32_t accepted);
    void end(bool prompt, bool idle);
    void route(std::uint32_t layer, std::uint32_t slots, std::span<const int> ids,
               std::uint32_t hits, std::uint32_t file, std::uint64_t service_ns, float ratio);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer
