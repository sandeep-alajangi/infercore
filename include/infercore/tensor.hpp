#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infercore {

/// Supported tensor element storage types.
enum class DType : uint8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I8 = 3,
    I4 = 4,  // Packed 2 values per byte (low nibble = even index, high nibble = odd index)
    I32 = 5,
    U8 = 6,
};

[[nodiscard]] std::string_view dtype_name(DType dt) noexcept;
[[nodiscard]] DType dtype_from_safetensors(std::string_view name);
[[nodiscard]] size_t dtype_element_bits(DType dt) noexcept;
[[nodiscard]] size_t dtype_nbytes(DType dt, size_t numel);
[[nodiscard]] size_t compute_shape_numel(std::span<const int64_t> shape);

/// Exact IEEE-754 bfloat16 <-> float32 conversions.
/// BF16 layout: 1 sign bit | 8 exponent bits | 7 mantissa bits (top 16 bits of FP32).
inline float bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    return std::bit_cast<float>(u);
}

inline uint16_t f32_to_bf16(float value) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(value);
    // Preserve NaN as quiet NaN in BF16.
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    // Round-to-nearest-even (RNE) bias.
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

/// Exact IEEE-754 binary16 (FP16) <-> float32 conversions.
[[nodiscard]] float f16_to_f32(uint16_t bits) noexcept;
[[nodiscard]] uint16_t f32_to_f16(float value) noexcept;

/// Bulk conversion from F32/F16/BF16 source buffer into FP32 destination buffer.
void convert_to_f32(const void* src, DType src_dtype, float* dst, size_t numel);

/// Non-owning read-only view into contiguous tensor memory (e.g., mmap'd safetensors).
class TensorView {
public:
    TensorView() = default;
    TensorView(const std::byte* data, DType dtype, std::vector<int64_t> shape, size_t nbytes);

    [[nodiscard]] bool empty() const noexcept { return data_ == nullptr || numel_ == 0; }
    [[nodiscard]] const std::byte* raw_data() const noexcept { return data_; }
    [[nodiscard]] DType dtype() const noexcept { return dtype_; }
    [[nodiscard]] const std::vector<int64_t>& shape() const noexcept { return shape_; }
    [[nodiscard]] size_t rank() const noexcept { return shape_.size(); }
    [[nodiscard]] int64_t dim(size_t axis) const { return shape_.at(axis); }
    [[nodiscard]] size_t numel() const noexcept { return numel_; }
    [[nodiscard]] size_t nbytes() const noexcept { return nbytes_; }

    [[nodiscard]] std::span<const float> as_f32() const;
    [[nodiscard]] std::span<const uint16_t> as_u16() const;
    [[nodiscard]] std::span<const int8_t> as_i8() const;

    /// Decode elements to float32 into a newly allocated vector.
    [[nodiscard]] std::vector<float> to_f32_vector() const;

    /// Decode a single contiguous row [row_idx, :] of a 2D tensor into `dst` (size = cols).
    void decode_row_to_f32(int64_t row_idx, float* dst) const;

private:
    const std::byte* data_ = nullptr;
    DType dtype_ = DType::F32;
    std::vector<int64_t> shape_;
    size_t numel_ = 0;
    size_t nbytes_ = 0;
};

/// 64-byte cache-line aligned owning tensor buffer.
class OwnedTensor {
public:
    static constexpr size_t kAlignment = 64;

    OwnedTensor() = default;
    OwnedTensor(DType dtype, std::vector<int64_t> shape);

    [[nodiscard]] static OwnedTensor zeros(DType dtype, std::vector<int64_t> shape);
    [[nodiscard]] static OwnedTensor from_f32(std::span<const float> values,
                                              std::vector<int64_t> shape);
    [[nodiscard]] static OwnedTensor from_f32_as_bf16(std::span<const float> values,
                                                      std::vector<int64_t> shape);
    [[nodiscard]] static OwnedTensor from_f32_as_f16(std::span<const float> values,
                                                     std::vector<int64_t> shape);

    [[nodiscard]] TensorView view() const noexcept {
        return TensorView(data_.get(), dtype_, shape_, nbytes_);
    }

    [[nodiscard]] std::byte* raw_data() noexcept { return data_.get(); }
    [[nodiscard]] const std::byte* raw_data() const noexcept { return data_.get(); }
    [[nodiscard]] DType dtype() const noexcept { return dtype_; }
    [[nodiscard]] const std::vector<int64_t>& shape() const noexcept { return shape_; }
    [[nodiscard]] size_t numel() const noexcept { return numel_; }
    [[nodiscard]] size_t nbytes() const noexcept { return nbytes_; }

    [[nodiscard]] std::span<float> mutable_f32();
    [[nodiscard]] std::span<const float> f32() const;
    [[nodiscard]] std::span<uint16_t> mutable_u16();
    [[nodiscard]] std::span<const uint16_t> u16() const;

    void fill_zero() noexcept;

private:
    struct AlignedDeleter {
        void operator()(std::byte* ptr) const noexcept;
    };

    std::unique_ptr<std::byte[], AlignedDeleter> data_;
    DType dtype_ = DType::F32;
    std::vector<int64_t> shape_;
    size_t numel_ = 0;
    size_t nbytes_ = 0;
};

}  // namespace infercore
