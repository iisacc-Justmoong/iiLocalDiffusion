#include "Generation/NativeTelemetry.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

// An isolated test process borrows stderr for a failed write. Keep the
// caller's mask in place and verify descriptor ownership on Darwin too.
static bool closedDiagnosticPipe(iiLocalDiffusion::native_detail::NativeTelemetry &trace) {
    int ends[2];
    if (pipe(ends) != 0) return false;
    close(ends[0]);
    sigset_t blocked, before, pending, after;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGPIPE);
    if (pthread_sigmask(SIG_BLOCK, &blocked, &before) != 0) return false;
    const int saved = dup(STDERR_FILENO);
    if (saved < 0 || dup2(ends[1], STDERR_FILENO) < 0) return false;
    close(ends[1]);
    trace.note("detached progress stream");
    std::fflush(stderr);
    bool status = !iiLocalDiffusion::native_detail::diagnostic(stderr, "still detached\n");
#if defined(__APPLE__) && defined(F_GETNOSIGPIPE)
    status = status && fcntl(STDERR_FILENO, F_GETNOSIGPIPE) == 0;
    status = status && fcntl(STDERR_FILENO, F_SETNOSIGPIPE, 1) == 0;
    trace.note("owner suppressed pipe signals");
    status = status && fcntl(STDERR_FILENO, F_GETNOSIGPIPE) == 1;
#elif defined(__linux__)
    // Previously pending signals belong to the application's caller.
    if (pthread_kill(pthread_self(), SIGPIPE) != 0) return false;
    trace.note("pending caller signal");
    sigpending(&pending);
    status = status && sigismember(&pending, SIGPIPE) == 1;
    if (sigismember(&pending, SIGPIPE) == 1) { int signal = 0; sigwait(&blocked, &signal); }
#endif
    sigpending(&pending);
    const bool leaked = sigismember(&pending, SIGPIPE) == 1;
    if (leaked) { int signal = 0; sigwait(&blocked, &signal); }
    pthread_sigmask(SIG_SETMASK, &before, &after);
    const bool restored = dup2(saved, STDERR_FILENO) >= 0;
    close(saved);
    std::clearerr(stderr);
    return status && !leaked && restored && sigismember(&after, SIGPIPE) == 1;
}
#endif
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::filesystem::create_directories(argv[1]);
    int observed = 0;
    const std::function<void(const int &)> listener = [&](int value) {
        if (!value) throw 42;
        observed += value;
    };
    if (iiLocalDiffusion::native_detail::notify(listener, 0)
        || !iiLocalDiffusion::native_detail::notify(listener, 7) || observed != 7)
        return 20;
    std::string currentTrace;
    {
        iiLocalDiffusion::native_detail::NativeTelemetry trace(argv[1]);
        currentTrace = iiLocalDiffusion::native_detail::lastNativeTrace().path;
#if defined(__unix__) || defined(__APPLE__)
        if (!closedDiagnosticPipe(trace)) {
            std::cerr << "closed diagnostic pipe escaped its write boundary\n";
            return 19;
        }
#endif
        trace.log("copied model file into anonymous memory: fixture (1024 bytes)");
        trace.log("IILD_BACKEND diffusion=Metal\n");
        trace.log("routine engine message", false);
        trace.log("model manager cannot make enough memory available on Metal: need 200 MB", true);
        trace.stage("text-encode");
        trace.stage("denoise", 0, 10);
        trace.log("IILD_WEIGHT_LOAD begin");
        trace.loading(1, 400);
        // Real stalled work must remain observable without claiming progress.
        bool heartbeat = false;
        for (int attempt = 0; attempt < 150 && !heartbeat; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            std::ifstream input(currentTrace); std::string line;
            while (std::getline(input, line)) {
                auto *event = json_tokener_parse(line.c_str());
                if (!event) continue; // The writer may still be flushing its last line.
                const auto kind = std::string(json_object_get_string(json_object_object_get(event, "event")));
                if (kind == "heartbeat") {
                    heartbeat = true;
                    if (json_object_get_double(json_object_object_get(event, "no_progress_ms")) < 4000)
                        throw std::runtime_error("heartbeat invented forward progress");
                }
                json_object_put(event);
            }
        }
        if (!heartbeat) throw std::runtime_error("stalled work did not produce a heartbeat");
        trace.log("IILD_WEIGHT_LOAD end elapsed_ms=5000 bytes=1024 success=1");
        trace.log("IILD_WEIGHT_TRANSFER begin backend=Metal tensors=1");
        trace.log("IILD_WEIGHT_TRANSFER end elapsed_ms=20");
        trace.stage("denoise", 1, 10);
        trace.log("loading tensors completed, taking 22.00s");
        trace.stage("vae-decode");
        trace.log("reused runtime anonymous model source: fixture (1024 bytes)");
        trace.stage("postprocess");
        trace.finish(false, "test failure");
    }
    bool denoiseMetal = false, weightLoad = false, failed = false, memory = false, transfer = false;
    bool resident = false, loadProgress = false, reused = false;
    bool warning = false, routine = false;
    {
        std::ifstream file(currentTrace); std::string line;
        while (std::getline(file, line)) {
            auto *event = json_tokener_parse(line.c_str());
            if (!event) throw std::runtime_error("invalid telemetry JSONL");
            const auto text = [&](const char *key) {
                auto *value = json_object_object_get(event, key);
                const char *result = value ? json_object_get_string(value) : nullptr;
                return result ? std::string(result) : std::string{};
            };
            denoiseMetal |= text("phase") == "denoise" && text("backend") == "Metal";
            weightLoad |= text("phase") == "denoise" && text("operation") == "weight-load";
            failed |= text("event") == "failed";
            resident |= text("event") == "resident-file-loaded" && text("phase") == "model-load";
            reused |= text("event") == "resident-source-reused";
            warning |= text("event") == "engine" && text("detail") ==
                "model manager cannot make enough memory available on Metal: need 200 MB";
            routine |= text("detail") == "routine engine message";
            loadProgress |= json_object_get_int(json_object_object_get(event, "load_step")) == 1
                && json_object_get_int(json_object_object_get(event, "load_total")) == 400;
            transfer |= text("phase") == "denoise" && text("operation") == "weight-transfer";
            memory |= json_object_object_get(event, "process_peak_rss_bytes") != nullptr;
            if (text("schema") != "iild-native-telemetry-v1") throw std::runtime_error("wrong schema");
            json_object_put(event);
        }
    }
    if (!denoiseMetal || !weightLoad || !failed || !transfer) throw std::runtime_error("missing timing/placement/failure evidence");
    if (!resident || !loadProgress || !reused) throw std::runtime_error("missing resident preload/reuse evidence");
    if (!warning || routine) throw std::runtime_error("engine warning filtering lost evidence or retained routine messages");
#if defined(__unix__) || defined(__APPLE__)
    if (!memory) throw std::runtime_error("missing process memory evidence");
#endif
}
