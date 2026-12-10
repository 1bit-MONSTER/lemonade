#pragma once

#include <string>
#include <nlohmann/json.hpp>

namespace lemon {
namespace utils {

using json = nlohmann::json;

class JsonUtils {
public:
    // Load JSON from file
    static json load_from_file(const std::string& file_path);

    // Save JSON to file
    static void save_to_file(const json& j, const std::string& file_path);

    // Parse JSON from string
    static json parse(const std::string& json_str);

    // Convert JSON to pretty string
    static std::string to_string(const json& j, int indent = 2);

    // Merge two JSON objects
    static json merge(const json& base, const json& overlay);

    // Prune keys from overlay that match base values (and recursively prune empty child objects)
    static void prune_matching(json& overlay, const json& base);

    // OpenAI compatibility: mirror max_completion_tokens to legacy max_tokens
    // when the request does not already provide max_tokens.
    static void add_legacy_max_tokens_alias(json& request);
    static json with_legacy_max_tokens_alias(const json& request);

    // Check if JSON has key
    static bool has_key(const json& j, const std::string& key);

    // Get value with default
    template<typename T>
    static T get_or_default(const json& j, const std::string& key, const T& default_value) {
        if (j.contains(key) && !j[key].is_null()) {
            return j[key].get<T>();
        }
        return default_value;
    }

    // Replace bytes that are not valid UTF-8 with U+FFFD, in place, for every string in
    // the value (root included). nlohmann::json refuses to serialize such a string at all
    // (type_error.316), and the strings in a status object can come from the OS: a Windows
    // path or a localized message is in the ANSI code page, not UTF-8.
    static void sanitize_strings(json& value);

    // The same conversion for one string, used where a value is built by hand.
    static std::string sanitize_string(const std::string& text);

    // Encode binary data to base64 string
    static std::string base64_encode(const std::string& input);

    // Decode base64 string to binary data
    static std::string base64_decode(const std::string& input);
};

} // namespace utils
} // namespace lemon
