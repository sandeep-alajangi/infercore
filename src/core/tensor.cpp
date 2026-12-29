#include "infercore/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace infercore {

std::string_view dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::I8: return "I8";
        case DType::I4: return "I4";
        case DType::I32: return "I32";
        case DType::U8: return "U8";
    }
    return "UNKNOWN";
}

DType dtype_from_safetensors(std::string_view name) {
    if (name == "F32") return DType::F32;
    if (name == "F16") return DType::F16;
    if (name == "BF16") return DType::BF16;
    if (name == "I8") return DType::I8;
    if (name == "I32") return DType::I32;
    if (name == "U8") return DType::U8;
    throw std::runtime_error("Unsupported safetensors dtype: " + std::string(name));
}

size_t dtype_element_bits(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return 32;
        case DType::F16: return 16;
        case DType::BF16: return 16;
        case DType::I8: return 8;
        case DType::I4: return 4;
        case DType::I32: return 32;
        case DType::U8: return 8;
    }
    return 0;
}

size_t dtype_nbytes(DType dt, size_t numel) {
    const size_t bits = dtype_element_bits(dt);
    if (bits == 0 || numel == 0) return 0;
    const size_t max_safe = (std::numeric_limits<size_t>::max() - 7u) / bits;
    if (numel > max_safe) {
        throw std::overflow_error("dtype_nbytes overflow");
    }
    return (numel * bits + 7u) / 8u;
}

size_t compute_shape_numel(std::span<const int64_t> shape) {
    // 0-D scalar tensor (`shape: []`) has 1 element per Safetensors/NumPy/PyTorch convention.
    size_t total = 1;
    for (int64_t d : shape) {
        if (d < 0) {
            throw std::invalid_argument("Negative tensor dimension");
        }
        const size_t ud = static_cast<size_t>(d);
        if (ud == 0) {
            total = 0;
        } else if (total > std::numeric_limits<size_t>::max() / ud) {
            throw std::overflow_error("Tensor numel overflow");
        } else {
            total *= ud;
        }
    }
    return total;
}

// IEEE-754 binary16 (1 sign | 5 exponent (bias 15) | 10 mantissa) -> binary32.
float f16_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
    uint32_t exp = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x3FFu;

    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sign);
        }
        // Normalize subnormal FP16 value.
        exp = 1;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x3FFu;
        const uint32_t f32_exp = (exp + (127u - 15u)) << 23;
        return std::bit_cast<float>(sign | f32_exp | (mant << 13));
    }
    if (exp == 31) {
        const uint32_t f32_mant = mant ? ((mant << 13) | 0x00400000u) : 0u;
        return std::bit_cast<float>(sign | 0x7F800000u | f32_mant);
    }
    const uint32_t f32_exp = (exp + (127u - 15u)) << 23;
    return std::bit_cast<float>(sign | f32_exp | (mant << 13));
}

// IEEE-754 binary32 -> binary16 with round-to-nearest-even.
uint16_t f32_to_f16(float value) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        uint16_t nan_mant = static_cast<uint16_t>(mant >> 13);
        if (nan_mant == 0) nan_mant = 1;
        return static_cast<uint16_t>(sign | 0x7E00u | nan_mant);
    }

    const int32_t unbiased_exp = static_cast<int32_t>(exp) - 127;
    const int32_t f16_exp = unbiased_exp + 15;

    if (f16_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // Overflow -> Inf
    }
    if (f16_exp <= 0) {
        if (f16_exp < -10) {
            return sign;  // Underflow -> signed zero
        }
        // Subnormal FP16
        const uint32_t full_mant = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - f16_exp);
        const uint32_t round_bit = 1u << (shift - 1);
        uint32_t sub = full_mant >> shift;
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (sub & 1u))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }

    // Normal FP16 with RNE rounding on bit 12.
    uint32_t out_exp = static_cast<uint32_t>(f16_exp);
    uint32_t out_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out_mant & 1u))) {
        ++out_mant;
        if (out_mant == 0x400u) {
            out_mant = 0;
            ++out_exp;
            if (out_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (out_exp << 10) | out_mant);
}

void convert_to_f32(const void* src, DType src_dtype, float* dst, size_t numel) {
    if (numel == 0) return;
    const auto* bytes = static_cast<const std::byte*>(src);
    switch (src_dtype) {
        case DType::F32:
            std::memcpy(dst, src, numel * sizeof(float));
            return;
        case DType::BF16: {
            for (size_t i = 0; i < numel; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, bytes + i * sizeof(uint16_t), sizeof(uint16_t));
                dst[i] = bf16_to_f32(bits);
            }
            return;
        }
        case DType::F16: {
            for (size_t i = 0; i < numel; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, bytes + i * sizeof(uint16_t), sizeof(uint16_t));
                dst[i] = f16_to_f32(bits);
            }
            return;
        }
        case DType::I8: {
            const auto* s = static_cast<const int8_t*>(src);
            for (size_t i = 0; i < numel; ++i) {
                dst[i] = static_cast<float>(s[i]);
            }
            return;
        }
        default:
            throw std::runtime_error("convert_to_f32: unsupported dtype " +
                                     std::string(dtype_name(src_dtype)));
    }
}

TensorView::TensorView(const std::byte* data, DType dtype, std::vector<int64_t> shape, size_t nbytes)
    : data_(data), dtype_(dtype), shape_(std::move(shape)), numel_(compute_shape_numel(shape_)), nbytes_(nbytes) {
    const size_t expected = dtype_nbytes(dtype_, numel_);
    if (nbytes_ < expected) {
        throw std::invalid_argument("TensorView buffer too small for declared shape and dtype");
    }
}

std::span<const float> TensorView::as_f32() const {
    if (dtype_ != DType::F32) {
        throw std::runtime_error("TensorView::as_f32 called on non-F32 tensor");
    }
    if (numel_ > 0 && (reinterpret_cast<uintptr_t>(data_) % alignof(float)) != 0) {
        throw std::runtime_error("TensorView::as_f32 unaligned backing pointer");
    }
    return {reinterpret_cast<const float*>(data_), numel_};
}

std::span<const uint16_t> TensorView::as_u16() const {
    if (dtype_ != DType::BF16 && dtype_ != DType::F16) {
        throw std::runtime_error("TensorView::as_u16 called on non-16-bit tensor");
    }
    if (numel_ > 0 && (reinterpret_cast<uintptr_t>(data_) % alignof(uint16_t)) != 0) {
        throw std::runtime_error("TensorView::as_u16 unaligned backing pointer");
    }
    return {reinterpret_cast<const uint16_t*>(data_), numel_};
}

std::span<const int8_t> TensorView::as_i8() const {
    if (dtype_ != DType::I8) {
        throw std::runtime_error("TensorView::as_i8 called on non-I8 tensor");
    }
    return {reinterpret_cast<const int8_t*>(data_), numel_};
}

std::vector<float> TensorView::to_f32_vector() const {
    std::vector<float> out(numel_);
    convert_to_f32(data_, dtype_, out.data(), numel_);
    return out;
}

void TensorView::decode_row_to_f32(int64_t row_idx, float* dst) const {
    if (shape_.size() != 2) {
        throw std::invalid_argument("decode_row_to_f32 requires a 2D tensor");
    }
    if (row_idx < 0 || row_idx >= shape_[0]) {
        throw std::out_of_range("decode_row_to_f32 row_idx out of range");
    }
    const size_t cols = static_cast<size_t>(shape_[1]);
    const size_t row_bytes = dtype_nbytes(dtype_, cols);
    const std::byte* row_ptr = data_ + static_cast<size_t>(row_idx) * row_bytes;
    convert_to_f32(row_ptr, dtype_, dst, cols);
}

void OwnedTensor::AlignedDeleter::operator()(std::byte* ptr) const noexcept {
    std::free(ptr);
}

OwnedTensor::OwnedTensor(DType dtype, std::vector<int64_t> shape)
    : dtype_(dtype), shape_(std::move(shape)), numel_(compute_shape_numel(shape_)),
      nbytes_(dtype_nbytes(dtype_, numel_)) {
    if (nbytes_ > 0) {
        void* ptr = nullptr;
        const size_t alloc_bytes = ((nbytes_ + kAlignment - 1) / kAlignment) * kAlignment;
        if (posix_memalign(&ptr, kAlignment, alloc_bytes) != 0 || ptr == nullptr) {
            throw std::bad_alloc();
        }
        data_.reset(static_cast<std::byte*>(ptr));
    }
}

OwnedTensor OwnedTensor::zeros(DType dtype, std::vector<int64_t> shape) {
    OwnedTensor t(dtype, std::move(shape));
    t.fill_zero();
    return t;
}

OwnedTensor OwnedTensor::from_f32(std::span<const float> values, std::vector<int64_t> shape) {
    OwnedTensor t(DType::F32, std::move(shape));
    if (values.size() != t.numel()) {
        throw std::invalid_argument("OwnedTensor::from_f32 size mismatch");
    }
    if (!values.empty()) {
        std::memcpy(t.raw_data(), values.data(), values.size_bytes());
    }
    return t;
}

OwnedTensor OwnedTensor::from_f32_as_bf16(std::span<const float> values, std::vector<int64_t> shape) {
    OwnedTensor t(DType::BF16, std::move(shape));
    if (values.size() != t.numel()) {
        throw std::invalid_argument("OwnedTensor::from_f32_as_bf16 size mismatch");
    }
    auto dst = t.mutable_u16();
    for (size_t i = 0; i < values.size(); ++i) {
        dst[i] = f32_to_bf16(values[i]);
    }
    return t;
}

OwnedTensor OwnedTensor::from_f32_as_f16(std::span<const float> values, std::vector<int64_t> shape) {
    OwnedTensor t(DType::F16, std::move(shape));
    if (values.size() != t.numel()) {
        throw std::invalid_argument("OwnedTensor::from_f32_as_f16 size mismatch");
    }
    auto dst = t.mutable_u16();
    for (size_t i = 0; i < values.size(); ++i) {
        dst[i] = f32_to_f16(values[i]);
    }
    return t;
}

std::span<float> OwnedTensor::mutable_f32() {
    if (dtype_ != DType::F32) throw std::runtime_error("OwnedTensor is not F32");
    return {reinterpret_cast<float*>(data_.get()), numel_};
}

std::span<const float> OwnedTensor::f32() const {
    if (dtype_ != DType::F32) throw std::runtime_error("OwnedTensor is not F32");
    return {reinterpret_cast<const float*>(data_.get()), numel_};
}

std::span<uint16_t> OwnedTensor::mutable_u16() {
    if (dtype_ != DType::BF16 && dtype_ != DType::F16) {
        throw std::runtime_error("OwnedTensor is not 16-bit");
    }
    return {reinterpret_cast<uint16_t*>(data_.get()), numel_};
}

std::span<const uint16_t> OwnedTensor::u16() const {
    if (dtype_ != DType::BF16 && dtype_ != DType::F16) {
        throw std::runtime_error("OwnedTensor is not 16-bit");
    }
    return {reinterpret_cast<const uint16_t*>(data_.get()), numel_};
}

void OwnedTensor::fill_zero() noexcept {
    if (data_ && nbytes_ > 0) {
        std::memset(data_.get(), 0, nbytes_);
    }
}

}  // namespace infercore
