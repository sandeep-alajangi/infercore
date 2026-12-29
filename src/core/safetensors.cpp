#include "infercore/safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "infercore/json_min.hpp"

namespace infercore {

namespace {
// Guard against corrupted headers claiming multi-gigabyte JSON metadata.
constexpr uint64_t kMaxHeaderBytes = 256ULL * 1024ULL * 1024ULL;
}  // namespace

SafetensorsFile::~SafetensorsFile() {
    reset();
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)),
      mapped_base_(std::exchange(other.mapped_base_, nullptr)),
      file_size_(std::exchange(other.file_size_, 0)),
      header_size_(std::exchange(other.header_size_, 0)),
      payload_offset_(std::exchange(other.payload_offset_, 0)),
      entries_(std::move(other.entries_)),
      metadata_(std::move(other.metadata_)) {}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
    if (this != &other) {
        reset();
        fd_ = std::exchange(other.fd_, -1);
        mapped_base_ = std::exchange(other.mapped_base_, nullptr);
        file_size_ = std::exchange(other.file_size_, 0);
        header_size_ = std::exchange(other.header_size_, 0);
        payload_offset_ = std::exchange(other.payload_offset_, 0);
        entries_ = std::move(other.entries_);
        metadata_ = std::move(other.metadata_);
    }
    return *this;
}

void SafetensorsFile::reset() noexcept {
    if (mapped_base_ != nullptr && file_size_ > 0) {
        ::munmap(const_cast<std::byte*>(mapped_base_), file_size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    fd_ = -1;
    mapped_base_ = nullptr;
    file_size_ = 0;
    header_size_ = 0;
    payload_offset_ = 0;
    entries_.clear();
    metadata_.clear();
}

SafetensorsFile SafetensorsFile::open(const std::filesystem::path& path) {
    SafetensorsFile sf;
    sf.fd_ = ::open(path.c_str(), O_RDONLY);
    if (sf.fd_ < 0) {
        throw std::runtime_error("Failed to open safetensors file '" + path.string() +
                                 "': " + std::strerror(errno));
    }

    struct stat st {};
    if (::fstat(sf.fd_, &st) != 0) {
        throw std::runtime_error("fstat failed for '" + path.string() +
                                 "': " + std::strerror(errno));
    }
    if (st.st_size < 8) {
        throw std::runtime_error("Safetensors file too small (< 8 bytes): " + path.string());
    }
    sf.file_size_ = static_cast<size_t>(st.st_size);

    void* mapped = ::mmap(nullptr, sf.file_size_, PROT_READ, MAP_PRIVATE, sf.fd_, 0);
    if (mapped == MAP_FAILED) {
        throw std::runtime_error("mmap failed for '" + path.string() +
                                 "': " + std::strerror(errno));
    }
    sf.mapped_base_ = static_cast<const std::byte*>(mapped);

    // Parse 8-byte little-endian header length prefix.
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, sf.mapped_base_, sizeof(uint64_t));
    if (hdr_len == 0 || hdr_len > kMaxHeaderBytes || hdr_len > sf.file_size_ - 8) {
        throw std::runtime_error("Invalid safetensors header length: " + std::to_string(hdr_len));
    }

    sf.header_size_ = static_cast<size_t>(hdr_len);
    sf.payload_offset_ = 8 + sf.header_size_;
    const uint64_t payload_size = sf.file_size_ - sf.payload_offset_;

    const std::string_view header_json(
        reinterpret_cast<const char*>(sf.mapped_base_ + 8), sf.header_size_);
    const JsonValue root = parse_json(header_json);
    if (!root.is_object()) {
        throw std::runtime_error("Safetensors header must be a JSON object");
    }

    for (const auto& [name, val] : root.as_object()) {
        if (name == "__metadata__") {
            if (val.is_object()) {
                for (const auto& [mk, mv] : val.as_object()) {
                    if (mv.is_string()) {
                        sf.metadata_.emplace(mk, mv.as_string());
                    }
                }
            }
            continue;
        }
        if (!val.is_object()) {
            throw std::runtime_error("Malformed safetensors entry for '" + name + "'");
        }
        SafetensorsEntry entry;
        entry.name = name;
        entry.dtype = dtype_from_safetensors(val.at("dtype").as_string());

        const auto& shape_arr = val.at("shape").as_array();
        entry.shape.reserve(shape_arr.size());
        for (const auto& dim_val : shape_arr) {
            const int64_t d = dim_val.as_int();
            if (d < 0) throw std::runtime_error("Negative shape dim in safetensors: " + name);
            entry.shape.push_back(d);
        }
        const size_t numel = compute_shape_numel(entry.shape);

        const auto& offsets = val.at("data_offsets").as_array();
        if (offsets.size() != 2) {
            throw std::runtime_error("Invalid data_offsets for tensor: " + name);
        }
        const int64_t start_i = offsets[0].as_int();
        const int64_t end_i = offsets[1].as_int();
        if (start_i < 0 || end_i < start_i) {
            throw std::runtime_error("Invalid offset ordering for tensor: " + name);
        }
        entry.data_offset_start = static_cast<uint64_t>(start_i);
        entry.data_offset_end = static_cast<uint64_t>(end_i);

        if (entry.data_offset_end > payload_size) {
            throw std::runtime_error("Tensor data_offsets exceed file payload: " + name);
        }
        const uint64_t span_bytes = entry.data_offset_end - entry.data_offset_start;
        const size_t expected_bytes = dtype_nbytes(entry.dtype, numel);
        if (span_bytes != expected_bytes) {
            throw std::runtime_error("Tensor byte length mismatch for '" + name +
                                     "': expected " + std::to_string(expected_bytes) +
                                     ", got " + std::to_string(span_bytes));
        }

        sf.entries_.emplace(name, std::move(entry));
    }

    return sf;
}

bool SafetensorsFile::has_tensor(std::string_view name) const {
    return entries_.find(std::string(name)) != entries_.end();
}

TensorView SafetensorsFile::get_tensor(std::string_view name) const {
    const auto it = entries_.find(std::string(name));
    if (it == entries_.end()) {
        throw std::out_of_range("Tensor not found in safetensors file: " + std::string(name));
    }
    const SafetensorsEntry& e = it->second;
    const std::byte* ptr = mapped_base_ + payload_offset_ + e.data_offset_start;
    const size_t nbytes = static_cast<size_t>(e.data_offset_end - e.data_offset_start);
    return TensorView(ptr, e.dtype, e.shape, nbytes);
}

std::vector<std::string> SafetensorsFile::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(entries_.size());
    for (const auto& [k, _] : entries_) {
        names.push_back(k);
    }
    std::sort(names.begin(), names.end());
    return names;
}

void SafetensorsFile::prefetch_hint() const noexcept {
    if (mapped_base_ != nullptr && file_size_ > 0) {
        ::madvise(const_cast<std::byte*>(mapped_base_), file_size_, MADV_SEQUENTIAL);
    }
}

ShardedSafetensors ShardedSafetensors::open_directory(const std::filesystem::path& model_dir) {
    ShardedSafetensors ss;
    const std::filesystem::path single_path = model_dir / "model.safetensors";
    const std::filesystem::path index_path = model_dir / "model.safetensors.index.json";

    if (std::filesystem::exists(single_path)) {
        SafetensorsFile sf = SafetensorsFile::open(single_path);
        ss.total_file_size_ = sf.file_size_bytes();
        for (const std::string& name : sf.tensor_names()) {
            ss.tensor_to_shard_.emplace(name, 0);
        }
        ss.shards_.push_back(std::move(sf));
        return ss;
    }

    if (!std::filesystem::exists(index_path)) {
        throw std::runtime_error("Neither model.safetensors nor model.safetensors.index.json found in: " +
                                 model_dir.string());
    }

    std::ifstream in(index_path);
    if (!in) {
        throw std::runtime_error("Failed to open shard index: " + index_path.string());
    }
    std::ostringstream buf;
    buf << in.rdbuf();
    const JsonValue root = parse_json(buf.str());
    const auto& weight_map = root.at("weight_map").as_object();

    std::unordered_map<std::string, size_t> file_to_idx;
    std::vector<std::string> unique_files;
    for (const auto& [tensor_name, shard_val] : weight_map) {
        const std::string& shard_file = shard_val.as_string();
        const std::filesystem::path rel(shard_file);
        if (rel.is_absolute() || rel.has_parent_path() || shard_file.find("..") != std::string::npos) {
            throw std::runtime_error("Unsafe shard filename in index.json: " + shard_file);
        }
        if (!file_to_idx.contains(shard_file)) {
            file_to_idx.emplace(shard_file, unique_files.size());
            unique_files.push_back(shard_file);
        }
    }
    std::sort(unique_files.begin(), unique_files.end());
    file_to_idx.clear();
    ss.shards_.reserve(unique_files.size());
    for (size_t i = 0; i < unique_files.size(); ++i) {
        file_to_idx.emplace(unique_files[i], i);
        SafetensorsFile sf = SafetensorsFile::open(model_dir / unique_files[i]);
        ss.total_file_size_ += sf.file_size_bytes();
        ss.shards_.push_back(std::move(sf));
    }

    for (const auto& [tensor_name, shard_val] : weight_map) {
        const size_t idx = file_to_idx.at(shard_val.as_string());
        if (!ss.shards_[idx].has_tensor(tensor_name)) {
            throw std::runtime_error("Tensor '" + tensor_name + "' missing from declared shard '" +
                                     shard_val.as_string() + "'");
        }
        ss.tensor_to_shard_.emplace(tensor_name, idx);
    }
    return ss;
}

bool ShardedSafetensors::has_tensor(std::string_view name) const {
    return tensor_to_shard_.find(std::string(name)) != tensor_to_shard_.end();
}

TensorView ShardedSafetensors::get_tensor(std::string_view name) const {
    const auto it = tensor_to_shard_.find(std::string(name));
    if (it == tensor_to_shard_.end()) {
        throw std::out_of_range("Tensor not found in ShardedSafetensors: " + std::string(name));
    }
    return shards_[it->second].get_tensor(name);
}

void ShardedSafetensors::prefetch_hint() const noexcept {
    for (const auto& sf : shards_) {
        sf.prefetch_hint();
    }
}

void write_safetensors(const std::filesystem::path& path,
                       const std::vector<std::pair<std::string, TensorView>>& tensors,
                       const std::unordered_map<std::string, std::string>& metadata) {
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!metadata.empty()) {
        hdr << "\"__metadata__\":{";
        bool mfirst = true;
        for (const auto& [k, v] : metadata) {
            if (!mfirst) hdr << ",";
            mfirst = false;
            hdr << "\"" << json_escape(k) << "\":\"" << json_escape(v) << "\"";
        }
        hdr << "}";
        first = false;
    }

    uint64_t cursor = 0;
    for (const auto& [name, view] : tensors) {
        if (!first) hdr << ",";
        first = false;
        const uint64_t start = cursor;
        const uint64_t end = cursor + view.nbytes();
        cursor = end;

        hdr << "\"" << json_escape(name) << "\":{"
            << "\"dtype\":\"" << dtype_name(view.dtype()) << "\","
            << "\"shape\":[";
        for (size_t i = 0; i < view.shape().size(); ++i) {
            if (i > 0) hdr << ",";
            hdr << view.shape()[i];
        }
        hdr << "],\"data_offsets\":[" << start << "," << end << "]}";
    }
    hdr << "}";

    std::string header_str = hdr.str();
    // Pad header with ASCII spaces to 8-byte alignment (matches HuggingFace safetensors writer).
    while ((header_str.size() % 8) != 0) {
        header_str.push_back(' ');
    }
    const uint64_t header_len = static_cast<uint64_t>(header_str.size());

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open output safetensors file: " + path.string());
    }
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(uint64_t));
    out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    for (const auto& [_, view] : tensors) {
        if (view.nbytes() > 0) {
            out.write(reinterpret_cast<const char*>(view.raw_data()),
                      static_cast<std::streamsize>(view.nbytes()));
        }
    }
    if (!out) {
        throw std::runtime_error("Failed writing safetensors file: " + path.string());
    }
}

}  // namespace infercore
