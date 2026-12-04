#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cuda/memory.h"
#include "flashgrad/core/error.h"
#include "flashgrad/cuda/allocator.h"
#include "flashgrad/cuda/check.h"
#include "flashgrad/cuda/runtime.h"

// Caching allocator for device memory (see flashgrad/cuda/allocator.h). Every block belongs to
// the stream that was current when it was allocated, and free blocks are kept per device and
// stream in a multimap sorted by size, so lower_bound finds the smallest cached block that is
// large enough (best fit). Blocks are never split or merged.
//
// A block used on other streams too (record_stream) isn't cached right away when it's freed:
// an event is recorded on each of those streams, and the block waits in `pending` until all
// of them have completed.
namespace flashgrad::cuda {

namespace {

// A cached block may be larger than the request by at most this much (and at most the
// request's own size), so a small tensor doesn't pin a large block.
constexpr std::size_t kMaxWaste = std::size_t{16} << 20;

std::size_t round_up(std::size_t nbytes) {
  return (nbytes + kBlockRounding - 1) / kBlockRounding * kBlockRounding;
}

struct Block {
  std::size_t size;
  int device;
  cudaStream_t stream;                    // allocation stream: the free list it returns to
  std::vector<cudaStream_t> used_on;      // other streams it was recorded on
};

// A freed block waiting for the events recorded on the streams it was used on.
struct PendingBlock {
  void* ptr;
  Block block;
  std::vector<cudaEvent_t> events;
};

using FreeList = std::multimap<std::size_t, void*>;  // size -> ptr

struct DevicePool {
  std::map<cudaStream_t, FreeList> free_blocks;  // per allocation stream
  std::vector<PendingBlock> pending;
  std::vector<cudaEvent_t> spare_events;  // reused for pending blocks
  MemoryStats stats;
};

class CachingAllocator {
 public:
  CachingAllocator() {
    const char* env = std::getenv("FLASHGRAD_NO_CACHING");
    enabled_ = env == nullptr || std::strcmp(env, "0") == 0;
  }

  bool enabled() const { return enabled_; }

  void* allocate(std::size_t nbytes, int device, cudaStream_t stream) {
    std::size_t size = round_up(nbytes);
    std::lock_guard<std::mutex> lock(mutex_);
    DevicePool& pool = pool_for(device);
    collect_pending(pool, /*wait=*/false);
    void* ptr = take_cached(pool, size, stream);  // may grow `size` to the cached block's size
    if (ptr != nullptr) {
      ++pool.stats.num_cache_hits;
    } else {
      ptr = cuda_malloc(pool, size, device);
      ++pool.stats.num_cuda_mallocs;
      pool.stats.reserved_bytes += size;
      pool.stats.peak_reserved_bytes =
          std::max(pool.stats.peak_reserved_bytes, pool.stats.reserved_bytes);
    }
    pool.stats.allocated_bytes += size;
    pool.stats.peak_allocated_bytes =
        std::max(pool.stats.peak_allocated_bytes, pool.stats.allocated_bytes);
    allocated_.emplace(ptr, Block{size, device, stream, {}});
    return ptr;
  }

  void record_stream(void* ptr, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = allocated_.find(ptr);
    FG_CHECK(it != allocated_.end(), "record_stream: ", ptr,
             " is not the start of a block from the CUDA caching allocator");
    Block& block = it->second;
    if (stream == block.stream) return;
    if (std::find(block.used_on.begin(), block.used_on.end(), stream) == block.used_on.end()) {
      block.used_on.push_back(stream);
    }
  }

  // Called from Buffer's deleter, so it must not throw.
  void free(void* ptr) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = allocated_.find(ptr);
    if (it == allocated_.end()) return;  // not ours; can't happen
    Block block = std::move(it->second);
    allocated_.erase(it);
    DevicePool& pool = pools_[static_cast<std::size_t>(block.device)];
    pool.stats.allocated_bytes -= block.size;
    if (!enabled_) {
      cudaFree(ptr);  // waits for the device, including the other streams
      pool.stats.reserved_bytes -= block.size;
    } else if (block.used_on.empty()) {
      cache_or_release(pool, ptr, block);
    } else {
      free_after_streams(pool, ptr, std::move(block));
    }
  }

  void empty_cache() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (std::size_t d = 0; d < pools_.size(); ++d) {
      collect_pending(pools_[d], /*wait=*/true);
      release_cached(pools_[d], static_cast<int>(d));
    }
  }

  MemoryStats stats(int device) {
    std::lock_guard<std::mutex> lock(mutex_);
    return pool_for(device).stats;
  }

  void reset_peak_stats(int device) {
    std::lock_guard<std::mutex> lock(mutex_);
    MemoryStats& stats = pool_for(device).stats;
    stats.peak_allocated_bytes = stats.allocated_bytes;
    stats.peak_reserved_bytes = stats.reserved_bytes;
  }

 private:
  DevicePool& pool_for(int device) {
    if (pools_.empty()) pools_.resize(static_cast<std::size_t>(device_count()));
    FG_CHECK(device >= 0 && static_cast<std::size_t>(device) < pools_.size(),
             "CUDA allocator: invalid device cuda:", device, " (", pools_.size(),
             " device(s) available)");
    return pools_[static_cast<std::size_t>(device)];
  }

  // Leaves the pool unchanged if it throws (std::bad_alloc).
  static void cache(DevicePool& pool, void* ptr, const Block& block) {
    FreeList& list = pool.free_blocks[block.stream];
    // Inserted before blocks of the same size, so the most recently freed one is reused first.
    list.emplace_hint(list.lower_bound(block.size), block.size, ptr);
  }

  // cache, or if that fails, gives the block back to CUDA (cudaFree waits for the device).
  static void cache_or_release(DevicePool& pool, void* ptr, const Block& block) noexcept {
    try {
      cache(pool, ptr, block);
    } catch (...) {
      cudaFree(ptr);
      pool.stats.reserved_bytes -= block.size;
    }
  }

  // Records an event on every stream the block was used on; the block is cached once they
  // have all completed (collect_pending). Must not throw: if anything fails, waits for those
  // streams instead, after which the block can be cached right away.
  static void free_after_streams(DevicePool& pool, void* ptr, Block block) noexcept {
    PendingBlock pending{ptr, {}, {}};
    try {
      detail::DeviceGuard guard(block.device);  // events are created on the block's device
      pending.events.reserve(block.used_on.size());
      for (cudaStream_t stream : block.used_on) {
        cudaEvent_t event = nullptr;
        if (pool.spare_events.empty()) {
          FG_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        } else {
          event = pool.spare_events.back();
          pool.spare_events.pop_back();
        }
        pending.events.push_back(event);  // reserved, can't throw
        FG_CUDA_CHECK(cudaEventRecord(event, stream));
      }
      pending.block = block;
      pool.pending.push_back(std::move(pending));  // unchanged if it throws
      return;
    } catch (...) {
    }
    (void)cudaGetLastError();
    // On the block's device: there, a null handle is that device's default stream. Without the
    // check macros, which could throw.
    int previous_device = 0;
    cudaGetDevice(&previous_device);
    cudaSetDevice(block.device);
    for (cudaEvent_t event : pending.events) cudaEventDestroy(event);
    for (cudaStream_t stream : block.used_on) cudaStreamSynchronize(stream);
    cudaSetDevice(previous_device);
    (void)cudaGetLastError();
    cache_or_release(pool, ptr, block);
  }

  // Caches the pending blocks whose events have completed; with `wait`, waits for all of them.
  static void collect_pending(DevicePool& pool, bool wait) {
    auto done = [&](PendingBlock& p) {
      for (cudaEvent_t event : p.events) {
        const cudaError_t err = wait ? cudaEventSynchronize(event) : cudaEventQuery(event);
        if (err == cudaErrorNotReady) {
          (void)cudaGetLastError();
          return false;
        }
        FG_CUDA_CHECK(err);
      }
      return true;
    };
    auto it = pool.pending.begin();
    while (it != pool.pending.end()) {
      if (!done(*it)) {
        ++it;
        continue;
      }
      // Only the first two steps may throw, and they leave the block pending with its events,
      // so an event is never both pending and spare.
      pool.spare_events.reserve(pool.spare_events.size() + it->events.size());
      cache(pool, it->ptr, it->block);
      const std::vector<cudaEvent_t> events = std::move(it->events);
      it = pool.pending.erase(it);
      pool.spare_events.insert(pool.spare_events.end(), events.begin(), events.end());
    }
  }

  // The smallest cached block of `stream` with at least `size` bytes, if it doesn't waste too
  // much. Sets `size` to the block's size: the block keeps it when it goes back to the cache.
  static void* take_cached(DevicePool& pool, std::size_t& size, cudaStream_t stream) {
    const auto list_it = pool.free_blocks.find(stream);
    if (list_it == pool.free_blocks.end()) return nullptr;
    FreeList& list = list_it->second;
    const auto it = list.lower_bound(size);
    if (it == list.end() || it->first - size > std::min(size, kMaxWaste)) return nullptr;
    size = it->first;
    void* ptr = it->second;
    list.erase(it);
    return ptr;
  }

  static bool has_cached(const DevicePool& pool) {
    if (!pool.pending.empty()) return true;
    for (const auto& [stream, list] : pool.free_blocks) {
      if (!list.empty()) return true;
    }
    return false;
  }

  // cudaMalloc; when the device is out of memory, returns the cached blocks and tries again.
  void* cuda_malloc(DevicePool& pool, std::size_t size, int device) {
    detail::DeviceGuard guard(device);
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err == cudaErrorMemoryAllocation && has_cached(pool)) {
      (void)cudaGetLastError();  // clear it, so later checks don't report it again
      ++pool.stats.num_oom_retries;
      collect_pending(pool, /*wait=*/true);
      release_cached(pool, device);
      err = cudaMalloc(&ptr, size);
    }
    if (err == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      FG_THROW("CUDA out of memory: tried to allocate ", size, " bytes on cuda:", device, " (",
               pool.stats.allocated_bytes, " bytes allocated by tensors, ",
               pool.stats.reserved_bytes, " bytes reserved)");
    }
    FG_CUDA_CHECK(err);
    return ptr;
  }

  // Returns the free blocks of every stream to CUDA (not the pending ones).
  static void release_cached(DevicePool& pool, int device) {
    detail::DeviceGuard guard(device);
    for (auto& [stream, list] : pool.free_blocks) {
      for (const auto& [size, ptr] : list) {
        FG_CUDA_CHECK(cudaFree(ptr));
        pool.stats.reserved_bytes -= size;
      }
      list.clear();
    }
    pool.free_blocks.clear();
  }

  std::mutex mutex_;
  bool enabled_ = true;
  std::vector<DevicePool> pools_;              // indexed by device
  std::unordered_map<void*, Block> allocated_;  // blocks in use, on every device
};

// Never destroyed: blocks may still be freed during static destruction, and the CUDA runtime
// may already be shut down by then. The OS reclaims the memory at exit.
CachingAllocator& allocator() {
  static auto* instance = new CachingAllocator();
  return *instance;
}

void cached_free(void* ptr) { allocator().free(ptr); }

}  // namespace

MemoryStats memory_stats(int device) { return allocator().stats(device); }

void reset_peak_stats(int device) { allocator().reset_peak_stats(device); }

void empty_cache() { allocator().empty_cache(); }

bool caching_enabled() { return allocator().enabled(); }

namespace detail {

Buffer allocate(std::size_t nbytes, int device) {
  if (nbytes == 0) {
    const int count = device_count();
    FG_CHECK(device >= 0 && device < count, "allocate: invalid CUDA device cuda:", device, " (",
             count, " device(s) available)");
    return Buffer(nullptr, &cached_free);
  }
  return Buffer(allocator().allocate(nbytes, device, current_stream(device).handle()),
                &cached_free);
}

void record_stream(void* ptr, StreamHandle stream) { allocator().record_stream(ptr, stream); }

}  // namespace detail

}  // namespace flashgrad::cuda
