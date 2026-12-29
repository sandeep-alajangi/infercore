#include "infercore/json_min.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace infercore {

bool JsonValue::as_bool() const {
    if (!is_bool()) throw std::runtime_error("JsonValue is not bool");
    return std::get<bool>(value_);
}

int64_t JsonValue::as_int() const {
    if (is_int()) return std::get<int64_t>(value_);
    if (is_double()) {
        const double d = std::get<double>(value_);
        // Guard against NaN, Inf, fractional values, or out-of-range int64 conversion UB.
        constexpr double kMinI64 = -9223372036854775808.0;  // -2^63 (exact in IEEE-754 double)
        constexpr double kMaxI64Exclusive = 9223372036854775808.0;  // +2^63 (exact in IEEE-754 double)
        if (!std::isfinite(d) || d < kMinI64 || d >= kMaxI64Exclusive || std::trunc(d) != d) {
            throw std::overflow_error("JsonValue double cannot be safely converted to int64_t");
        }
        return static_cast<int64_t>(d);
    }
    throw std::runtime_error("JsonValue is not integer");
}

double JsonValue::as_double() const {
    if (is_double()) return std::get<double>(value_);
    if (is_int()) return static_cast<double>(std::get<int64_t>(value_));
    throw std::runtime_error("JsonValue is not number");
}

const std::string& JsonValue::as_string() const {
    if (!is_string()) throw std::runtime_error("JsonValue is not string");
    return std::get<std::string>(value_);
}

const JsonValue::Array& JsonValue::as_array() const {
    if (!is_array()) throw std::runtime_error("JsonValue is not array");
    return std::get<Array>(value_);
}

const JsonValue::Object& JsonValue::as_object() const {
    if (!is_object()) throw std::runtime_error("JsonValue is not object");
    return std::get<Object>(value_);
}

bool JsonValue::contains(std::string_view key) const {
    if (!is_object()) return false;
    const auto& obj = std::get<Object>(value_);
    return obj.find(key) != obj.end();
}

const JsonValue& JsonValue::at(std::string_view key) const {
    const auto& obj = as_object();
    auto it = obj.find(key);
    if (it == obj.end()) {
        throw std::out_of_range("JSON key not found: " + std::string(key));
    }
    return it->second;
}

namespace {

class Parser {
public:
    static constexpr size_t kMaxDepth = 128;

    explicit Parser(std::string_view src) : src_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue val = parse_value(0);
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("Trailing characters in JSON input");
        }
        return val;
    }

private:
    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) throw std::runtime_error("Unexpected end of JSON input");
        return src_[pos_];
    }

    char get() {
        const char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value(size_t depth) {
        if (depth > kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeds limit (128)");
        }
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return JsonValue(parse_string());
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error("Unexpected JSON token at byte " + std::to_string(pos_));
    }

    JsonValue parse_object(size_t depth) {
        get();  // '{'
        JsonValue::Object obj;
        skip_ws();
        if (peek() == '}') {
            get();
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            if (peek() != '"') throw std::runtime_error("Expected string key in JSON object");
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("Expected ':' after JSON object key");
            JsonValue val = parse_value(depth);
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            const char next = get();
            if (next == '}') break;
            if (next != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return JsonValue(std::move(obj));
    }

    JsonValue parse_array(size_t depth) {
        get();  // '['
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') {
            get();
            return JsonValue(std::move(arr));
        }
        while (true) {
            arr.push_back(parse_value(depth));
            skip_ws();
            const char next = get();
            if (next == ']') break;
            if (next != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return JsonValue(std::move(arr));
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) throw std::runtime_error("Truncated \\u escape in JSON");
        uint32_t code = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            code <<= 4;
            if (c >= '0' && c <= '9') code |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') code |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') code |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("Invalid hex digit in \\u escape");
        }
        return code;
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                const char esc = get();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("Invalid escape sequence in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_bool() {
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return JsonValue(true);
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return JsonValue(false);
        }
        throw std::runtime_error("Invalid JSON boolean literal");
    }

    JsonValue parse_null() {
        if (src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return JsonValue(nullptr);
        }
        throw std::runtime_error("Invalid JSON null literal");
    }

    JsonValue parse_number() {
        const size_t start = pos_;
        bool is_float = false;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        const std::string token(src_.substr(start, pos_ - start));
        if (!is_float) {
            int64_t v = 0;
            const auto res = std::from_chars(token.data(), token.data() + token.size(), v);
            if (res.ec == std::errc() && res.ptr == token.data() + token.size()) {
                return JsonValue(v);
            }
        }
        char* endptr = nullptr;
        const double dv = std::strtod(token.c_str(), &endptr);
        if (endptr != token.c_str() + token.size()) {
            throw std::runtime_error("Invalid JSON number: " + token);
        }
        return JsonValue(dv);
    }

    std::string_view src_;
    size_t pos_ = 0;
};

}  // namespace

JsonValue parse_json(std::string_view input) {
    Parser p(input);
    return p.parse();
}

std::string json_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (const char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

}  // namespace infercore
