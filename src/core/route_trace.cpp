#include "core/route_trace.h"
#include <stdexcept>
#if defined(__linux__) && __has_include(<cupti.h>)
#include <cupti.h>
#endif
#if defined(__linux__) && defined(CUPTI_API_VERSION) && CUPTI_API_VERSION >= 130301
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <dlfcn.h>
#include <sys/resource.h>

namespace ninfer {
namespace {
// GPU records are 24 bytes. Other records are 64. Fixed little-endian layout.
struct Activity {
    std::uint32_t kind, reserved;
    std::uint64_t start, end;
};
struct Record {
    std::uint32_t kind, step;
    std::uint64_t a, b;
    std::uint32_t fields[4];
    std::uint16_t ids[10];
    float ratio;
};
static_assert(sizeof(Record) == 64 && sizeof(Activity) == 24);

template<class T> T symbol(void* handle, const char* name) {
    auto f = reinterpret_cast<T>(dlsym(handle, name));
    if (!f) throw std::runtime_error(name);
    return f;
}
void check(CUptiResult result) {
    if (result != CUPTI_SUCCESS)
        throw std::runtime_error("route trace: CUPTI error " + std::to_string(int(result)));
}
} // namespace

struct RouteTrace::Impl {
    void* lib = dlopen("libcupti.so.13", RTLD_NOW | RTLD_LOCAL);
#define TRACE_API(name) decltype(&name) name##_fn = symbol<decltype(&name)>(lib, #name)
    TRACE_API(cuptiActivityRegisterCallbacks);
    TRACE_API(cuptiActivityEnable);
    TRACE_API(cuptiActivityDisable);
    TRACE_API(cuptiActivityGetNextRecord);
    TRACE_API(cuptiActivityGetNumDroppedRecords);
    TRACE_API(cuptiActivityFlushAll);
    TRACE_API(cuptiGetTimestamp);
#undef TRACE_API
    inline static std::atomic<Impl*> owner{};
    std::mutex mutex;
    std::FILE* out = nullptr;
    std::filesystem::path path;
    std::uint64_t bytes = 0, last = 0;
    std::atomic<bool> failed{}, enabled{};
    Record step{};
    rusage usage{};

    void write(const void* p, std::size_t n) {
        std::lock_guard lock(mutex);
        if (failed || !out) return;
        if ((bytes += n) > (1ULL << 30) || std::fwrite(p, 1, n, out) != n) failed = true;
    }
    static void CUPTIAPI request(std::uint8_t** buf, std::size_t* size, std::size_t* records) {
        *size = 2 << 20;
        *buf = static_cast<std::uint8_t*>(std::malloc(*size));
        *records = 0;
    }
    static void CUPTIAPI complete(CUcontext ctx, std::uint32_t stream, std::uint8_t* buf,
                                  std::size_t, std::size_t valid) {
        if (auto* p = owner.load()) {
            CUpti_Activity* item = nullptr;
            CUptiResult result;
            while ((result = p->cuptiActivityGetNextRecord_fn(buf, valid, &item)) == CUPTI_SUCCESS) {
                Activity a{};
                if (item->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                    auto* k = reinterpret_cast<CUpti_ActivityKernel12*>(item);
                    a = {1, 0, k->start, k->end};
                } else if (item->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                    auto* m = reinterpret_cast<CUpti_ActivityMemcpy6*>(item);
                    if (m->copyKind != CUPTI_ACTIVITY_MEMCPY_KIND_HTOD) continue;
                    a = {2, 0, m->start, m->end};
                } else continue;
                if (a.end >= a.start && a.start) p->write(&a, sizeof a);
                else p->failed = true;
            }
            std::size_t drops = 0;
            if ((valid && result != CUPTI_ERROR_MAX_LIMIT_REACHED) ||
                p->cuptiActivityGetNumDroppedRecords_fn(ctx, stream, &drops) != CUPTI_SUCCESS ||
                drops) p->failed = true;
        }
        std::free(buf);
    }
    std::uint64_t time() {
        std::uint64_t t = 0;
        check(cuptiGetTimestamp_fn(&t));
        return t;
    }
    void finish() {
        if (!enabled.exchange(false)) return;
        cuptiActivityDisable_fn(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
        cuptiActivityDisable_fn(CUPTI_ACTIVITY_KIND_MEMCPY);
        if (cuptiActivityFlushAll_fn(0) != CUPTI_SUCCESS) failed = true;
        owner = nullptr;
        std::lock_guard lock(mutex);
        Record footer{};
        footer.kind = failed ? 9 : 5;
        std::fwrite(&footer, sizeof footer, 1, out);
        std::fflush(out);
    }
    ~Impl() {
        finish();
        if (out) std::fclose(out);
        // CUPTI retains callbacks process-wide; keep the library loaded.
    }
};

RouteTrace::RouteTrace(const std::filesystem::path& path) : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    p.path = path;
    if (Impl::owner || !(p.out = std::fopen(path.c_str(), "wbx")))
        throw std::runtime_error("route trace requires a new writable file");
    check(p.cuptiActivityRegisterCallbacks_fn(Impl::request, Impl::complete));
    Impl::owner = &p;
    p.enabled = true;
    check(p.cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(p.cuptiActivityEnable_fn(CUPTI_ACTIVITY_KIND_MEMCPY));
}
RouteTrace::~RouteTrace() = default;
void RouteTrace::begin() {
    auto& p = *impl_;
    if (!p.enabled) return;
    if (!p.last && p.step.step && !std::filesystem::exists(p.path)) {
        p.finish();
        return;
    }
    const auto id = p.step.step + 1;
    p.step = {};
    p.step.step = id;
    p.step.kind = 4;
    p.step.a = p.last ? p.last : p.time();
    if (!p.last) getrusage(RUSAGE_SELF, &p.usage);
}
void RouteTrace::draft(std::uint32_t proposed, std::uint32_t accepted) {
    impl_->step.fields[0] += proposed;
    impl_->step.fields[1] += accepted;
}
void RouteTrace::end(bool prompt, bool idle) {
    auto& p = *impl_;
    if (!p.enabled) return;
    auto& r = p.step;
    r.b = p.time();
    rusage now{};
    getrusage(RUSAGE_SELF, &now);
    r.fields[2] = std::uint32_t(now.ru_minflt - p.usage.ru_minflt);
    r.fields[3] = std::uint32_t(now.ru_majflt - p.usage.ru_majflt);
    r.ids[0] = prompt;
    r.ids[1] = idle;
    p.write(&r, sizeof r);
    p.usage = now;
    p.last = idle ? 0 : r.b;
    if (idle) {
        check(p.cuptiActivityFlushAll_fn(0));
        std::fflush(p.out);
        // Moving the trace away at a request boundary ends the capture.
        if (!std::filesystem::exists(p.path)) p.finish();
        if (p.failed) std::fprintf(stderr, "route trace: truncated or dropped activity\n");
    }
}
void RouteTrace::route(std::uint32_t layer, std::uint32_t slots, std::span<const int> ids,
                       std::uint32_t hits, std::uint32_t file, std::uint64_t ns, float ratio) {
    auto& p = *impl_;
    if (!p.enabled || !p.step.step) return;
    Record r{};
    r.kind = 3;
    r.step = p.step.step;
    r.a = ns;
    r.fields[0] = layer;
    r.fields[1] = slots;
    r.fields[2] = hits;
    r.fields[3] = file;
    for (unsigned i = 0; i < 10; ++i) r.ids[i] = std::uint16_t(ids[i]);
    r.ratio = ratio;
    p.write(&r, sizeof r);
}
} // namespace ninfer
#else
namespace ninfer {
struct RouteTrace::Impl {};
RouteTrace::RouteTrace(const std::filesystem::path&) {
    throw std::runtime_error("--route-trace requires Linux and CUDA 13.3 CUPTI");
}
RouteTrace::~RouteTrace() = default;
void RouteTrace::begin() {}
void RouteTrace::end(bool, bool) {}
void RouteTrace::draft(std::uint32_t, std::uint32_t) {}
void RouteTrace::route(std::uint32_t, std::uint32_t, std::span<const int>,
                       std::uint32_t, std::uint32_t, std::uint64_t, float) {}
} // namespace ninfer
#endif
