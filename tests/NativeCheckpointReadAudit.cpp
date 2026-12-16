#include "NativeCheckpointReadAudit.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
// The audit belongs to this test process only. Atomic state permits the
// backend's worker threads to use ordinary I/O without racing the fixture.
std::atomic<bool> active{false};
std::atomic<dev_t> device{};
std::atomic<ino_t> inode{};
std::atomic<std::size_t> accesses{};

bool matches(const struct stat& info) {
    return active.load(std::memory_order_acquire) &&
        info.st_dev == device.load(std::memory_order_relaxed) &&
        info.st_ino == inode.load(std::memory_order_relaxed);
}

void observeFd(int fd) {
    if (!active.load(std::memory_order_acquire) || fd < 0) return;
    struct stat info{};
    if (::fstat(fd, &info) == 0 && matches(info)) accesses.fetch_add(1, std::memory_order_relaxed);
}

void observePath(const char* path) {
    if (!active.load(std::memory_order_acquire) || !path) return;
    struct stat info{};
    if (::stat(path, &info) == 0 && matches(info)) accesses.fetch_add(1, std::memory_order_relaxed);
}

int auditedOpen(const char* path, int flags, ...) {
    observePath(path);
    if (flags & O_CREAT) {
        va_list arguments;
        va_start(arguments, flags);
        const auto mode = static_cast<mode_t>(va_arg(arguments, int));
        va_end(arguments);
        return ::open(path, flags, mode);
    }
    return ::open(path, flags);
}

ssize_t auditedRead(int fd, void* data, size_t size) {
    if (size) observeFd(fd);
    return ::read(fd, data, size);
}

ssize_t auditedPread(int fd, void* data, size_t size, off_t offset) {
    if (size) observeFd(fd);
    return ::pread(fd, data, size, offset);
}

void* auditedMmap(void* address, size_t size, int protection, int flags, int fd, off_t offset) {
    if (size) observeFd(fd);
    return ::mmap(address, size, protection, flags, fd, offset);
}

FILE* auditedFopen(const char* path, const char* mode) {
    observePath(path);
    return ::fopen(path, mode);
}

size_t auditedFread(void* data, size_t size, size_t count, FILE* stream) {
    if (size && count && stream) observeFd(::fileno(stream));
    return ::fread(data, size, count, stream);
}
} // namespace

extern "C" bool iildCheckpointAuditBegin(const char* path) {
    struct stat info{};
    if (!path || ::stat(path, &info) != 0) return false;
    active.store(false, std::memory_order_release);
    device.store(info.st_dev, std::memory_order_relaxed);
    inode.store(info.st_ino, std::memory_order_relaxed);
    accesses.store(0, std::memory_order_relaxed);
    active.store(true, std::memory_order_release);
    return true;
}

extern "C" std::size_t iildCheckpointAuditCount() {
    return accesses.load(std::memory_order_relaxed);
}

extern "C" void iildCheckpointAuditEnd() {
    active.store(false, std::memory_order_release);
}

// dyld applies these test-library substitutions to the executable and loaded
// libraries; each replacement calls the original function from this library.
// Mapping faults and direct kernel syscalls are outside this API-level audit.
#define IILD_INTERPOSE(replacement, original) \
    __attribute__((used)) static const struct { const void* next; const void* prior; } \
    iild_interpose_##original __attribute__((section("__DATA,__interpose"))) = { \
        reinterpret_cast<const void*>(&replacement), reinterpret_cast<const void*>(&original) }
IILD_INTERPOSE(auditedOpen, open);
IILD_INTERPOSE(auditedRead, read);
IILD_INTERPOSE(auditedPread, pread);
IILD_INTERPOSE(auditedMmap, mmap);
IILD_INTERPOSE(auditedFopen, fopen);
IILD_INTERPOSE(auditedFread, fread);
