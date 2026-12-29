#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infercore/tensor.hpp"

namespace infercore {

/// Metadata record parsed from a Safetensors JSON header.
struct SafetensorsEntry {
    std::string name;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    uint64_t data_offset_start = 0;  // Relative to start of tensor payload section
    uint64_t data_offset_end = 0;
};

/// Zero-copy POSIX mmap reader for HuggingFace `.safetensors` files.
///
/// Binary layout (open safetensors specification):
///   [0 .. 8)                      uint64_t little-endian header_len
///   [8 .. 8 + header_len)         UTF-8 JSON header
///   [8 + header_len .. file_size) Contiguous raw tensor payload
///
/// Tensors are exposed as non-owning `TensorView`s directly backed by page-cache virtual memory.
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& other) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

    /// Open and mmap a `.safetensors` file, parsing and bounds-checking all tensor metadata.
    [[nodiscard]] static SafetensorsFile open(const std::filesystem::path& path);

    [[nodiscard]] bool is_open() const noexcept { return mapped_base_ != nullptr; }
    [[nodiscard]] size_t file_size_bytes() const noexcept { return file_size_; }
    [[nodiscard]] size_t header_size_bytes() const noexcept { return header_size_; }
    [[nodiscard]] size_t num_tensors() const noexcept { return entries_.size(); }

    [[nodiscard]] bool has_tensor(std::string_view name) const;
    [[nodiscard]] TensorView get_tensor(std::string_view name) const;
    [[nodiscard]] std::vector<std::string> tensor_names() const;
    [[nodiscard]] const std::unordered_map<std::string, std::string>& metadata() const noexcept {
        return metadata_;
    }

    /// Issue OS page-cache hint (POSIX madvise MADV_SEQUENTIAL) for sequential weight streaming.
    void prefetch_hint() const noexcept;

private:
    void reset() noexcept;

    int fd_ = -1;
    const std::byte* mapped_base_ = nullptr;
    size_t file_size_ = 0;
    size_t header_size_ = 0;
    size_t payload_offset_ = 0;
    std::unordered_map<std::string, SafetensorsEntry> entries_;
    std::unordered_map<std::string, std::string> metadata_;
};

/// Multi-shard zero-copy mmap loader supporting both single-file (`model.safetensors`) and
/// sharded HuggingFace checkpoints (`model.safetensors.index.json` -> `model-00001-of-N.safetensors`).
class ShardedSafetensors {
public:
    ShardedSafetensors() = default;

    /// Open either `model.safetensors` or `model.safetensors.index.json` in `model_dir`.
    [[nodiscard]] static ShardedSafetensors open_directory(const std::filesystem::path& model_dir);

    [[nodiscard]] size_t num_shards() const noexcept { return shards_.size(); }
    [[nodiscard]] size_t num_tensors() const noexcept { return tensor_to_shard_.size(); }
    [[nodiscard]] size_t total_file_size_bytes() const noexcept { return total_file_size_; }

    [[nodiscard]] bool has_tensor(std::string_view name) const;
    [[nodiscard]] TensorView get_tensor(std::string_view name) const;
    void prefetch_hint() const noexcept;

private:
    std::vector<SafetensorsFile> shards_;
    std::unordered_map<std::string, size_t> tensor_to_shard_;
    size_t total_file_size_ = 0;
};

/// Write a collection of named tensors into the open `.safetensors` binary format.
/// Used for unit-test roundtrips and exporting synthetic fixtures.
void write_safetensors(const std::filesystem::path& path,
                       const std::vector<std::pair<std::string, TensorView>>& tensors,
                       const std::unordered_map<std::string, std::string>& metadata = {});

}  // namespace infercore
