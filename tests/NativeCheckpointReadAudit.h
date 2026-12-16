#pragma once

#include <cstddef>

// These functions are supplied only by the macOS test interposer. They watch
// one disposable fixture by device and inode; they do not affect the SDK ABI.
extern "C" bool iildCheckpointAuditBegin(const char* path);
extern "C" std::size_t iildCheckpointAuditCount();
extern "C" void iildCheckpointAuditEnd();
