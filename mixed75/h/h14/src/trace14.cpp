// Runtime-switchable CUDA activity tracing for llama-server. Uses GPU activity timestamps, no HW counters.
#include <cupti.h>
#include <vector>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <string>
#include <tuple>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using Key = std::tuple<unsigned, unsigned, int, int, int, int, int, int, std::string>;
struct Total {
    unsigned id = 0;
    uint64_t calls = 0, sum = 0, peak = 0, first = UINT64_MAX, last = 0, graph_calls = 0;
};
struct Phase {
    explicit Phase(fs::path prefix): prefix(std::move(prefix)) {}
    fs::path prefix;
    std::atomic<uint64_t> start{UINT64_MAX}, stop{UINT64_MAX};
    std::mutex mutex;
    std::map<Key, Total> rows;
    struct Event { unsigned id; uint64_t start,end; };
    std::vector<Event> events;
    uint64_t dropped = 0, invalid = 0, edge = 0;
};
struct Monitor {
    fs::path control, dir;
    std::shared_ptr<Phase> phase;
    std::atomic<bool> exit{false};
    std::atomic<uint64_t> missed_allocations{0};
    bool registered = false;
    pthread_t thread{};
};
Monitor *monitor;
constexpr auto kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
constexpr size_t buffer_size = 2U << 20;

const char *describe(CUptiResult result) {
    const char *text = "unknown";
    cuptiGetResultString(result, &text);
    return text;
}

void CUPTIAPI request(uint8_t **data, size_t *size, size_t *max_records) {
    void *allocation = nullptr;
    if (posix_memalign(&allocation, 8, buffer_size)) ++monitor->missed_allocations;
    *data = static_cast<uint8_t *>(allocation);
    *size = allocation ? buffer_size : 0;
    *max_records = 0;
}

void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *data, size_t, size_t valid) {
    std::unique_ptr<uint8_t, decltype(&free)> release(data, free);
    auto p = std::atomic_load(&monitor->phase);
    if (!p) return;
    std::lock_guard<std::mutex> lock(p->mutex);
    try {
        CUpti_Activity *act = nullptr;
        while (valid) {
            CUptiResult res = cuptiActivityGetNextRecord(data, valid, &act);
            if (res == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
            if (res != CUPTI_SUCCESS) { ++p->invalid; break; }
            if (act->kind != kind) continue;
            auto &k = *reinterpret_cast<CUpti_ActivityKernel10 *>(act);
            if (!k.start || k.end < k.start) { ++p->invalid; continue; }
            if (k.start < p->start.load() || k.end > p->stop.load()) { ++p->edge; continue; }
            auto &t = p->rows[{+k.deviceId,+k.streamId,+k.gridX,+k.gridY,+k.gridZ,+k.blockX,+k.blockY,+k.blockZ,k.name ? k.name : "unknown"}];
            if (!t.calls) t.id = p->rows.size();
            p->events.push_back({t.id,k.start,k.end});
            ++t.calls;
            t.sum += k.end - k.start;
            t.peak = std::max(t.peak, k.end - k.start);
            t.first = std::min(t.first, k.start);
            t.last = std::max(t.last, k.end);
            t.graph_calls += k.graphNodeId != 0;
        }
        size_t dropped = 0;
        if (cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped) == CUPTI_SUCCESS) p->dropped += dropped;
    } catch (...) { ++p->invalid; }
}

void start(const std::string &label) {
    auto phase = std::make_shared<Phase>(monitor->dir / (label + "-" + std::to_string(getpid())));
    if (fs::exists(phase->prefix.string()+".ready") || fs::exists(phase->prefix.string()+".tsv")) {
        std::fprintf(stderr, "qwen4-cupti: refusing to reuse phase %s\n",label.c_str()); return;
    }
    CUptiResult status = CUPTI_SUCCESS;
    if (!monitor->registered) {
        status = cuptiActivityRegisterCallbacks(request,complete);
        monitor->registered = status == CUPTI_SUCCESS;
    }
    uint64_t stamp = 0;
    if (status == CUPTI_SUCCESS) status = cuptiGetTimestamp(&stamp);
    const auto mono = std::chrono::steady_clock::now().time_since_epoch();
    const auto mono_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(mono).count();
    phase->start.store(stamp);
    if (status == CUPTI_SUCCESS) {
        std::atomic_store(&monitor->phase,phase);
        status = cuptiActivityEnable(kind);
    }
    if (status != CUPTI_SUCCESS) {
        std::ofstream(phase->prefix.string()+".error") << describe(status) << '\n';
        std::atomic_store(&monitor->phase,std::shared_ptr<Phase>{});
        return;
    }
    std::ofstream(phase->prefix.string()+".ready") << stamp << " " << mono_ns << '\n';
}

void stop() {
    auto phase = std::atomic_load(&monitor->phase);
    if (!phase) return;
    uint64_t stamp = 0;
    auto status = cuptiGetTimestamp(&stamp);
    phase->stop.store(stamp);
    auto disable = cuptiActivityDisable(kind);
    auto flush = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    std::atomic_store(&monitor->phase, std::shared_ptr<Phase>{});
    std::lock_guard<std::mutex> lock(phase->mutex);
    auto path = phase->prefix.string();
    std::ofstream out(path+".partial");
    out << "# cupti_start_ns=" << phase->start << " cupti_stop_ns=" << stamp
        << " duration_ms=" << (stamp-phase->start)/1e6 << " timestamp=" << describe(status)
        << " disable=" << describe(disable) << " flush=" << describe(flush)
        << " dropped=" << phase->dropped << " invalid=" << phase->invalid
        << " boundary_excluded=" << phase->edge << " alloc_fail_process=" << monitor->missed_allocations << '\n';
    out << "id\tdevice\tstream\tgrid_x\tgrid_y\tgrid_z\tblock_x\tblock_y\tblock_z\tcalls\ttotal_ms\tmax_us\tfirst_rel_ms\tlast_rel_ms\tgraph_calls\tkernel\n";
    out << std::fixed << std::setprecision(6);
    for (const auto &[key,t] : phase->rows) {
        auto &[device,stream,gx,gy,gz,bx,by,bz,name] = key;
        out << t.id << '\t' << device << '\t' << stream << '\t' << gx << '\t' << gy << '\t' << gz << '\t'
            << bx << '\t' << by << '\t' << bz << '\t' << t.calls << '\t' << t.sum/1e6 << '\t'
            << t.peak/1e3 << '\t' << (t.first-phase->start)/1e6 << '\t' << (t.last-phase->start)/1e6
            << '\t' << t.graph_calls << '\t' << name << '\n';
    }
    std::ofstream events(path+".events");
    for (const auto &e: phase->events) events << e.id << " " << e.start-phase->start << " " << e.end-phase->start << "\n";
    events.close();
    out.close();
    if (out) fs::rename(path+".partial",path+".tsv");
}


}
extern "C" int begin_trace(const char *dir, const char *name){
 if(!monitor)monitor=new Monitor{};
 monitor->dir=dir;
 start(name);
 return std::atomic_load(&monitor->phase)?1:0;
}
extern "C" void end_trace(){stop();}
