#include "Generation/NativeDiskCache.hpp"
#include <condition_variable>
#include <fstream>
#include <iostream>
#include <thread>
#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
#endif

int main(int argc, char **argv) {
    using namespace iiLocalDiffusion::native_detail;
    namespace fs = std::filesystem;
    // A fresh process must reuse the published artifact without relying on
    // the first worker's in-memory file-identity or presentation state.
    if (argc == 3 && std::string_view(argv[1]) == "--verify-reuse") {
        const fs::path directory = argv[2];
        const auto input = directory / "original.safetensors";
        bool converted = false;
        const auto cached = prepareQ8Cache(input, directory / "cache", modelIdentity(input),
            [&](const auto &) { converted = true; return false; }, [] {});
        return cached.hit && !converted ? 0 : 20;
    }
    if (argc != 2) return 1;
    const fs::path root = argv[1];
    fs::remove_all(root);
    fs::create_directories(root);
    const auto source = root / "original.safetensors";
    { std::ofstream out(source); out << "original weights"; }
    const auto original = modelIdentity(source);
    int conversions = 0;
    const auto convert = [&](const fs::path &out) {
        ++conversions;
#if defined(__unix__) || defined(__APPLE__)
        const auto shared = fs::perms::group_all | fs::perms::others_all;
        if ((fs::status(out.parent_path()).permissions() & shared) != fs::perms::none)
            throw std::runtime_error("Q8 staging directory must be private before conversion");
#endif
        std::ofstream file(out, std::ios::binary);
        file << "GGUF" << std::string(100, '\0');
        return bool(file);
    };
    const auto check = [] {};
    // Concurrent preparations must own distinct temporary directories, even
    // when neither has yet published its derivative. No global sequence is
    // needed: exclusive directory creation arbitrates a name collision.
    {
        std::mutex mutex;
        std::condition_variable ready;
        int arrivals = 0;
        fs::path parents[2];
        bool rejected[2]{};
        auto attempt = [&](int index) {
            try {
                (void)prepareQ8Cache(source, root / "parallel-cache", original, [&](const auto &path) {
                    std::unique_lock lock(mutex);
                    parents[index] = path.parent_path();
                    ++arrivals;
                    ready.notify_all();
                    if (!ready.wait_for(lock, std::chrono::seconds(10), [&] { return arrivals == 2; }))
                        throw std::runtime_error("concurrent conversion fixture timed out");
                    return false;
                }, check);
            } catch (const std::runtime_error &) { rejected[index] = true; }
        };
        std::jthread first(attempt, 0), second(attempt, 1);
        first.join();
        second.join();
        if (!rejected[0] || !rejected[1] || arrivals != 2 || parents[0] == parents[1]) return 22;
    }
    // Hold the provider's single preview worker on another file. A returned
    // private cache model must not acquire provider-owned attributes while the
    // resident loader reads it, even when its cache directory is visible.
    {
        using Presentation = iiFileProvider::native::Presentation;
        struct Gate {
            std::mutex mutex;
            std::condition_variable changed;
            bool entered = false;
            bool released = false;
            fs::path blocker;
            ~Gate() {
                release();
                Presentation::cancelPending(blocker);
                Presentation::setRenderer(".iild-block", {});
            }
            void release() {
                { std::lock_guard lock(mutex); released = true; }
                changed.notify_all();
            }
        } gate;
        gate.blocker = root / "preview.iild-block";
        { std::ofstream file(gate.blocker); file << "preview fixture"; }
        Presentation::setRenderer(".iild-block", [&](const auto &, auto &)
                -> std::optional<iiFileProvider::native::FilePreview> {
            std::unique_lock lock(gate.mutex);
            gate.entered = true;
            gate.changed.notify_all();
            gate.changed.wait(lock, [&] { return gate.released; });
            return std::nullopt;
        });
        Presentation::enqueue(gate.blocker);
        {
            std::unique_lock lock(gate.mutex);
            if (!gate.changed.wait_for(lock, std::chrono::seconds(10), [&] { return gate.entered; })) return 16;
        }
        const auto queued = prepareQ8Cache(source, root / "queued-cache", original, [&](const auto &path) {
            std::ofstream file(path, std::ios::binary);
            file << "GGUF" << std::string(100, '\0');
            return bool(file);
        }, check);
        if (!queued.path.filename().string().starts_with('.')) return 19;
        gate.release();
        if (!Presentation::waitForIdle(std::chrono::seconds(10))) return 17;
        if (fs::exists(Presentation::companionPath(queued.path))) return 18;
    }
    auto first = prepareQ8Cache(source, root / "cache", original, convert, check);
#if defined(__unix__) || defined(__APPLE__)
    auto manifest = first.path;
    manifest.replace_extension(".cache");
    const auto shared = fs::perms::group_all | fs::perms::others_all;
    if ((fs::status(first.path).permissions() & shared) != fs::perms::none ||
        (fs::status(manifest).permissions() & shared) != fs::perms::none) return 13;
    const auto executable = fs::absolute(argv[0]).string();
    const auto directory = root.string();
    const char *childArguments[]{executable.c_str(), "--verify-reuse", directory.c_str(), nullptr};
    pid_t child{};
    if (posix_spawn(&child, executable.c_str(), nullptr, nullptr,
                    const_cast<char *const *>(childArguments), environ) != 0) return 21;
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return 22;
#endif
    const auto derivativeIdentity = modelIdentity(first.path);
    (void)iiFileProvider::native::Presentation::prepare(first.path);
    if (modelIdentity(first.path) != derivativeIdentity) return 12;
    auto warm = prepareQ8Cache(source, root / "cache", original, convert, check);
    if (first.hit || !warm.hit || conversions != 1 || first.path != warm.path || first.bytes != 104) return 2;
    if (modelIdentity(source) != original) return 3;
    // A truncated/replaced derivative must be rebuilt, never accepted by name.
    { std::ofstream corrupt(first.path); corrupt << "GGUF"; }
    if (prepareQ8Cache(source, root / "cache", original, convert, check).hit || conversions != 2) return 4;
    const auto failureCache = root / "failure";
    try {
        prepareQ8Cache(source, failureCache, original, [&](const auto &path) {
            convert(path);
            throw std::runtime_error("cancelled");
            return false;
        }, check);
        return 5;
    } catch (const std::runtime_error &) {}
    if (!fs::is_empty(failureCache)) return 6;
    // Source replacement during conversion cannot publish a valid manifest.
    try {
        prepareQ8Cache(source, failureCache, original, [&](const auto &path) {
            convert(path);
            { std::ofstream changed(source); changed << "new model weights"; }
            return true;
        }, check);
        return 7;
    } catch (const std::runtime_error &) {}
    if (!fs::is_empty(failureCache)) return 8;
    const auto changed = modelIdentity(source);
    auto replacement = prepareQ8Cache(source, root / "cache", changed, convert, check);
    if (replacement.hit || replacement.path == first.path) return 9;
    // Failed conversion may create a plausible header, but must not commit it.
    try {
        prepareQ8Cache(source, failureCache, changed, [&](const auto &path) { convert(path); return false; }, check);
        return 10;
    } catch (const std::runtime_error &) {}
    if (!fs::is_empty(failureCache)) return 11;
#if defined(__unix__) || defined(__APPLE__)
    // Previously published broad permissions must not be reused for a private
    // source. A replacement is prepared privately before publication.
    fs::permissions(replacement.path, fs::perms::group_read, fs::perm_options::add);
    auto secured = prepareQ8Cache(source, root / "cache", changed, convert, check);
    if (secured.hit || (fs::status(secured.path).permissions() & shared) != fs::perms::none) return 14;
    const auto target = root / "untouched-target";
    { std::ofstream file(target); file << "user fixture"; }
    fs::remove(secured.path);
    fs::create_symlink(target, secured.path);
    auto replacedLink = prepareQ8Cache(source, root / "cache", changed, convert, check);
    std::ifstream untouched(target);
    std::string content;
    std::getline(untouched, content);
    if (replacedLink.hit || fs::is_symlink(fs::symlink_status(replacedLink.path)) || content != "user fixture") return 15;
#endif
    std::cout << "Q8 cache: reuse, source identity, corruption, cancellation and atomic publication passed\n";
}
