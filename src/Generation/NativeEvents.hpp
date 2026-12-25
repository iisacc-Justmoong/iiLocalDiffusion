#pragma once

#include <cerrno>
#include <cstdio>
#include <functional>
#include <type_traits>
#include <utility>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#endif

namespace iiLocalDiffusion::native_detail {

/// Engine notifications are advisory. No observer or event data is retained,
/// and exceptions cannot cross a C callback or terminate a sampler thread.
/// Result sinks and cancellation predicates have different contracts.
template<class F>
bool observe(F &&delivery) noexcept {
    try {
        std::forward<F>(delivery)();
        return true;
    } catch (...) { return false; }
}

/// Borrow a single progress or preview event for the duration of delivery.
/// A missing observer is normal and a failed event is never replayed.
template<class Event>
bool notify(const std::function<void(const Event &)> &observer,
            const std::type_identity_t<Event> &event) noexcept {
    return !observer || observe([&] { observer(event); });
}

/// The caller owns the diagnostic stream, including its buffering policy.
/// Keep protection in place through flush. Preserve the caller's descriptor
/// flags, thread mask and any earlier pending SIGPIPE. Never change the
/// process-wide signal disposition.
template<class... Args>
bool diagnostic(std::FILE *output, const char *format, Args... args) noexcept {
    if (!output || !format) return false;
    const int original = errno;
#if defined(__APPLE__) && defined(F_SETNOSIGPIPE) && defined(F_GETNOSIGPIPE)
    // Darwin may deliver a pipe signal to another thread. Suppress it at
    // the source. dup() shares this flag, so serialize the whole change on
    // the supplied FILE and restore its original setting before unlocking.
    flockfile(output);
    const int fd = fileno(output);
    const int previous = fd < 0 ? -1 : fcntl(fd, F_GETNOSIGPIPE);
    if (previous < 0 || (!previous && fcntl(fd, F_SETNOSIGPIPE, 1) != 0)) {
        funlockfile(output);
        errno = original;
        return false;
    }
#elif defined(__unix__) || defined(__APPLE__)
    sigset_t pipe, before, pending;
    sigemptyset(&pipe);
    sigaddset(&pipe, SIGPIPE);
    if (pthread_sigmask(SIG_BLOCK, &pipe, &before) != 0) return false;
    if (sigpending(&pending) != 0) {
        pthread_sigmask(SIG_SETMASK, &before, nullptr);
        errno = original;
        return false;
    }
    const bool alreadyPending = sigismember(&pending, SIGPIPE) == 1;
#endif
    errno = 0;
    int written;
    if constexpr (sizeof...(Args) == 0) written = std::fputs(format, output);
    else written = std::fprintf(output, format, args...);
    [[maybe_unused]] const int writeError = errno;
    const bool flushed = std::fflush(output) == 0;
    bool restored = true;
#if defined(__APPLE__) && defined(F_SETNOSIGPIPE) && defined(F_GETNOSIGPIPE)
    if (!previous) restored = fcntl(fd, F_SETNOSIGPIPE, 0) == 0;
    funlockfile(output);
#elif defined(__unix__) || defined(__APPLE__)
    if (!alreadyPending && (writeError == EPIPE || (!flushed && errno == EPIPE))
        && sigpending(&pending) == 0 && sigismember(&pending, SIGPIPE) == 1) {
        int signal = 0;
        (void)sigwait(&pipe, &signal);
    }
    restored = pthread_sigmask(SIG_SETMASK, &before, nullptr) == 0;
#endif
    errno = original;
    return written >= 0 && flushed && restored;
}
}
