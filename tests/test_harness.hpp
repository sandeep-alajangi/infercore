#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace infercore::test {

template <typename T>
std::string format_value(const T& v) {
    std::ostringstream oss;
    if constexpr (std::is_enum_v<T>) {
        oss << static_cast<std::underlying_type_t<T>>(v);
    } else {
        oss << v;
    }
    return oss.str();
}

struct TestRegistry {
    struct Entry {
        std::string name;
        void (*fn)();
    };
    std::vector<Entry> tests;

    static TestRegistry& instance() {
        static TestRegistry reg;
        return reg;
    }

    int run_all() const {
        int failed = 0;
        for (const auto& t : tests) {
            try {
                t.fn();
                std::cout << "[PASS] " << t.name << "\n";
            } catch (const std::exception& ex) {
                std::cerr << "[FAIL] " << t.name << ": " << ex.what() << "\n";
                ++failed;
            } catch (...) {
                std::cerr << "[FAIL] " << t.name << ": unknown exception\n";
                ++failed;
            }
        }
        std::cout << "Summary: " << (tests.size() - static_cast<size_t>(failed)) << "/"
                  << tests.size() << " tests passed.\n";
        return failed == 0 ? 0 : 1;
    }
};

struct TestRegistrar {
    TestRegistrar(const char* name, void (*fn)()) {
        TestRegistry::instance().tests.push_back({name, fn});
    }
};

}  // namespace infercore::test

#define INFERCORE_TEST(name)                                                   \
    static void test_fn_##name();                                              \
    static ::infercore::test::TestRegistrar registrar_##name(#name, test_fn_##name); \
    static void test_fn_##name()

#define EXPECT_TRUE(cond)                                                      \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::ostringstream oss_;                                           \
            oss_ << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE failed: " #cond; \
            throw std::runtime_error(oss_.str());                              \
        }                                                                      \
    } while (0)

#define EXPECT_EQ(a, b)                                                        \
    do {                                                                       \
        const auto va_ = (a);                                                  \
        const auto vb_ = (b);                                                  \
        if (!(va_ == vb_)) {                                                   \
            std::ostringstream oss_;                                           \
            oss_ << __FILE__ << ":" << __LINE__ << " EXPECT_EQ failed: " #a    \
                 << " (" << ::infercore::test::format_value(va_)               \
                 << ") != " #b << " (" << ::infercore::test::format_value(vb_) \
                 << ")";                                                       \
            throw std::runtime_error(oss_.str());                              \
        }                                                                      \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                 \
    do {                                                                       \
        const double va_ = static_cast<double>(a);                             \
        const double vb_ = static_cast<double>(b);                             \
        const double diff_ = std::abs(va_ - vb_);                              \
        if (std::isnan(diff_) || diff_ > static_cast<double>(tol)) {           \
            std::ostringstream oss_;                                           \
            oss_ << __FILE__ << ":" << __LINE__ << " EXPECT_NEAR failed: |" #a \
                 << " (" << va_ << ") - " #b << " (" << vb_ << ")| = "         \
                 << diff_ << " > " << (tol);                                   \
            throw std::runtime_error(oss_.str());                              \
        }                                                                      \
    } while (0)

#define INFERCORE_TEST_MAIN() \
    int main() { return ::infercore::test::TestRegistry::instance().run_all(); }
