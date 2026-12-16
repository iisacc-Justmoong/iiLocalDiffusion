#include <iiFileProviderStorage.h>
#pragma once
#include "NativeCachePolicy.hpp"
#include <fstream>
#include <iomanip>

namespace iiLocalDiffusion::native_detail {
// A format revision is part of every key; changing converter/rules cannot reuse
// an older derivative. The full source identity is also checked in the manifest.
inline constexpr auto q8Revision = "sdcpp-d04e895-q8_0-vae-f16-v1";
struct PreparedModel {
    std::filesystem::path path;
    bool hit = false;
    std::uint64_t bytes = 0;
};
inline std::string cacheKey(std::string_view identity) {
    // This is a filename, not an integrity/authentication hash. Full identities
    // below prevent a hash collision from selecting another source's weights.
    std::uint64_t value = 14695981039346656037ull;
    for (const unsigned char byte : identity) { value ^= byte; value *= 1099511628211ull; }
    std::ostringstream out;
    out << std::hex << value;
    return out.str();
}
inline bool ggufHeader(const std::filesystem::path &path) {
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) < 24) return false;
    std::ifstream file(path, std::ios::binary);
    char magic[4]{};
    file.read(magic, 4);
    return file && std::string_view(magic, 4) == "GGUF";
}
// A derived checkpoint may be as sensitive as its source. On POSIX, never
// reuse a group/world-readable cache entry; symlinks are never cache entries.
inline bool privateQ8CacheFile(const std::filesystem::path &path) {
    std::error_code error;
    const auto status = std::filesystem::symlink_status(path, error);
    if (error || !std::filesystem::is_regular_file(status)) return false;
#if defined(__unix__) || defined(__APPLE__)
    const auto shared = std::filesystem::perms::group_all | std::filesystem::perms::others_all;
    if ((status.permissions() & shared) != std::filesystem::perms::none) return false;
#endif
    return true;
}
inline bool validQ8Cache(const std::filesystem::path &path, const std::filesystem::path &manifest,
                         const std::string &sourceIdentity) {
    try {
        if (!privateQ8CacheFile(manifest) || !privateQ8CacheFile(path)
            || std::filesystem::file_size(manifest) > 32768 || !ggufHeader(path)) return false;
        std::ifstream file(manifest);
        std::string revision, source, output;
        file >> std::quoted(revision) >> std::quoted(source) >> std::quoted(output);
        return file && revision == q8Revision && source == sourceIdentity && output == modelIdentity(path);
    } catch (const std::filesystem::filesystem_error &) { return false; }
}
template<class Convert, class Check>
PreparedModel prepareQ8Cache(const std::filesystem::path &source, const std::filesystem::path &directory,
                            const std::string &sourceIdentity, Convert convert, Check check) {
    namespace fs = std::filesystem;
    check();
    if (!directory.is_absolute()) throw std::runtime_error("Use an absolute app cache directory for Q8 models.");
    iiFileProvider::native::createDirectories(directory);
    const auto cache = fs::canonical(directory);
    const auto key = std::string(q8Revision) + '-' + cacheKey(sourceIdentity);
    // Derivatives are private runtime inputs, not user-visible documents.
    // Hidden names keep automatic provider intake from adding preview metadata
    // after publication, including in a subsequent worker process.
    const auto output = cache / ("." + key + ".gguf");
    const auto manifest = cache / ("." + key + ".cache");
    if (validQ8Cache(output, manifest, sourceIdentity)) return {output, true, fs::file_size(output)};
    // Each attempt owns a unique staging directory. Crashes never turn a
    // partially written checkpoint into a cache hit; concurrent attempts do not
    // truncate each other's output. No source file is opened for writing.
    // createDirectory is the collision arbiter across attempts and processes;
    // this counter belongs only to the current preparation.
    std::uint64_t sequence = 0;
    fs::path staging;
    do {
        staging = cache / (".prepare-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())
                           + '-' + std::to_string(sequence++));
    } while (!iiFileProvider::native::createDirectory(staging));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ignored; fs::remove_all(path, ignored); }
    } cleanup{staging};
#if defined(__unix__) || defined(__APPLE__)
    // Restrict the empty directory before the converter creates any weights.
    // The source and its derivative need not have the same parent directory.
    fs::permissions(staging, fs::perms::owner_all, fs::perm_options::replace);
#endif
    const auto temporary = staging / "model.gguf";
    if (!convert(temporary) || !ggufHeader(temporary))
        throw std::runtime_error("Could not prepare the Q8 model cache. Check available storage and try again.");
#if defined(__unix__) || defined(__APPLE__)
    fs::permissions(temporary, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
#endif
    check();
    if (modelIdentity(source) != sourceIdentity)
        throw std::runtime_error("The local model changed while preparing its Q8 cache. Try again.");
    // Another process may have completed the same deterministic conversion.
    if (validQ8Cache(output, manifest, sourceIdentity)) return {output, true, fs::file_size(output)};
    iiFileProvider::native::renameFile(temporary, output);
    // Publishing a visible file can queue provider-owned preview attributes.
    // Complete or cancel that work before recording its identity and returning
    // it to the resident loader, whose ctime check must still detect edits.
    iiFileProvider::native::Presentation::cancelPending(output);
    const auto metadata = staging / "model.cache";
    {
        iiFileProvider::native::OutputFile file(metadata, std::ios::trunc);
        file << std::quoted(q8Revision) << '\n' << std::quoted(sourceIdentity) << '\n'
             << std::quoted(modelIdentity(output)) << '\n';
        file.close();
        if (!file) throw std::runtime_error("Could not save the Q8 model cache metadata.");
    }
#if defined(__unix__) || defined(__APPLE__)
    fs::permissions(metadata, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
#endif
    iiFileProvider::native::renameFile(metadata, manifest);
    iiFileProvider::native::Presentation::cancelPending(manifest);
    return {output, false, fs::file_size(output)};
}
}
