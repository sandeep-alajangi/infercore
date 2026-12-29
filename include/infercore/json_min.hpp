#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace infercore {

/// Minimal zero-dependency RFC-8259 JSON value used for Safetensors headers and HuggingFace configs.
class JsonValue {
public:
    using Object = std::map<std::string, JsonValue, std::less<>>;
    using Array = std::vector<JsonValue>;
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    JsonValue() = default;
    explicit JsonValue(std::nullptr_t) : value_(nullptr) {}
    explicit JsonValue(bool v) : value_(v) {}
    explicit JsonValue(int64_t v) : value_(v) {}
    explicit JsonValue(double v) : value_(v) {}
    explicit JsonValue(std::string v) : value_(std::move(v)) {}
    explicit JsonValue(Array v) : value_(std::move(v)) {}
    explicit JsonValue(Object v) : value_(std::move(v)) {}

    [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(value_); }
    [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(value_); }
    [[nodiscard]] bool is_int() const noexcept { return std::holds_alternative<int64_t>(value_); }
    [[nodiscard]] bool is_double() const noexcept { return std::holds_alternative<double>(value_); }
    [[nodiscard]] bool is_number() const noexcept { return is_int() || is_double(); }
    [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(value_); }
    [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(value_); }
    [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(value_); }

    [[nodiscard]] bool as_bool() const;
    [[nodiscard]] int64_t as_int() const;
    [[nodiscard]] double as_double() const;
    [[nodiscard]] const std::string& as_string() const;
    [[nodiscard]] const Array& as_array() const;
    [[nodiscard]] const Object& as_object() const;

    [[nodiscard]] bool contains(std::string_view key) const;
    [[nodiscard]] const JsonValue& at(std::string_view key) const;

private:
    Storage value_{nullptr};
};

/// Parse a UTF-8 JSON document. Throws std::runtime_error on syntax error.
[[nodiscard]] JsonValue parse_json(std::string_view input);

/// Escape a string for safe JSON serialization.
[[nodiscard]] std::string json_escape(std::string_view input);

}  // namespace infercore
