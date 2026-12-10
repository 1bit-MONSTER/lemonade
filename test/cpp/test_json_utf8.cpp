#include "lemon/utils/json_utils.h"

#include <cstdio>
#include <string>

using lemon::utils::JsonUtils;
using nlohmann::json;

namespace {

int failures = 0;

void check(bool condition, const std::string& name) {
    printf("[%s] %s\n", condition ? "PASS" : "FAIL", name.c_str());
    if (!condition) {
        ++failures;
    }
}

// CP1250 0xBF is "ż" — the byte the Windows report names.
const std::string kWindows1250Z = std::string("R:\\LLMs\\") + static_cast<char>(0xBF);

bool dump_throws(const json& value) {
    try {
        (void)value.dump();
        return false;
    } catch (const json::exception&) {
        return true;
    }
}

void test_the_reported_string_cannot_be_serialized_unsanitized() {
    const json status{{"progress", {{"file", kWindows1250Z}}}};
    check(dump_throws(status), "an invalid UTF-8 byte makes dump() throw (the reported failure)");
}

void test_sanitized_status_serializes() {
    json status{{"progress", {{"file", kWindows1250Z}}}, {"terminal_error", kWindows1250Z}};
    JsonUtils::sanitize_strings(status);
    bool threw = false;
    try {
        (void)status.dump();
    } catch (const json::exception&) {
        threw = true;
    }
    check(!threw, "the sanitized status serializes");
    check(status["progress"]["file"].get<std::string>() == "R:\\LLMs\\\xEF\xBF\xBD",
          "the bad byte becomes one U+FFFD");
}

void test_valid_text_is_untouched() {
    const std::string ascii = "Qwen3-4B-GGUF";
    const std::string polish = "za\xC5\xBC\xC3\xB3\xC5\x82\xC4\x87";  // "żółć" in UTF-8
    const std::string emoji = "ok \xF0\x9F\x98\x80";
    check(JsonUtils::sanitize_string(ascii) == ascii, "ASCII is unchanged");
    check(JsonUtils::sanitize_string(polish) == polish, "valid multi-byte UTF-8 is unchanged");
    check(JsonUtils::sanitize_string(emoji) == emoji, "a 4-byte sequence is unchanged");
}

void test_malformed_sequences_are_replaced() {
    check(JsonUtils::sanitize_string(std::string("\xC5")) == "\xEF\xBF\xBD", "a lone lead byte");
    check(JsonUtils::sanitize_string(std::string("\xC5\x28")) == "\xEF\xBF\xBD(", "a bad continuation");
    check(JsonUtils::sanitize_string(std::string("\xC0\xAF")) == "\xEF\xBF\xBD\xEF\xBF\xBD", "an overlong form");
    check(JsonUtils::sanitize_string(std::string("\xED\xA0\x80")) == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD",
          "a UTF-16 surrogate half");
    check(JsonUtils::sanitize_string(std::string("\xFF")) == "\xEF\xBF\xBD", "a byte that is never a lead");
}

void test_nested_values_and_arrays() {
    json status{{"failed_models", json::array({kWindows1250Z, "fine"})},
                {"active_targets", json::array()},
                {"progress", {{"file", kWindows1250Z}, {"bytes_total", 10}}}};
    JsonUtils::sanitize_strings(status);
    check(!dump_throws(status), "arrays of strings are sanitized too");
    check(status["failed_models"][1].get<std::string>() == "fine", "a valid element is untouched");
    check(status["progress"]["bytes_total"].get<int>() == 10, "numbers are untouched");
}

} // namespace

int main() {
    test_the_reported_string_cannot_be_serialized_unsanitized();
    test_sanitized_status_serializes();
    test_valid_text_is_untouched();
    test_malformed_sequences_are_replaced();
    test_nested_values_and_arrays();
    printf("\n%s (%d failure(s))\n", failures == 0 ? "All JSON text checks passed" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
