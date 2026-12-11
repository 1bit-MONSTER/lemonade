#include <lemon/utils/json_utils.h>
#include <lemon/utils/path_utils.h>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace lemon {
namespace utils {

json JsonUtils::load_from_file(const std::string& file_path) {
    std::ifstream file(path_from_utf8(file_path));
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + file_path);
    }

    json j;
    try {
        file >> j;
    } catch (const json::exception& e) {
        throw std::runtime_error("Failed to parse JSON from file " + file_path + ": " + e.what());
    }

    return j;
}

void JsonUtils::save_to_file(const json& j, const std::string& file_path) {
    std::ofstream file(path_from_utf8(file_path));
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file for writing: " + file_path);
    }

    try {
        file << j.dump(2);  // Pretty print with 2 space indent
    } catch (const json::exception& e) {
        throw std::runtime_error("Failed to write JSON to file " + file_path + ": " + e.what());
    }
}

json JsonUtils::parse(const std::string& json_str) {
    try {
        return json::parse(json_str);
    } catch (const json::exception& e) {
        throw std::runtime_error(std::string("Failed to parse JSON string: ") + e.what());
    }
}

std::string JsonUtils::to_string(const json& j, int indent) {
    return j.dump(indent);
}

json JsonUtils::merge(const json& base, const json& overlay) {
    if (!base.is_object()) {
        return overlay;
    }
    if (!overlay.is_object()) {
        return overlay;
    }

    json result = base;
    for (auto it = overlay.begin(); it != overlay.end(); ++it) {
        if (result.contains(it.key()) && result[it.key()].is_object() && it.value().is_object()) {
            result[it.key()] = merge(result[it.key()], it.value());
        } else {
            result[it.key()] = it.value();
        }
    }

    return result;
}

void JsonUtils::prune_matching(json& overlay, const json& base) {
    if (!overlay.is_object() || !base.is_object()) {
        return;
    }

    for (auto it = overlay.begin(); it != overlay.end(); ) {
        const std::string& key = it.key();
        if (key == "config_version") {
            ++it;
            continue;
        }

        if (base.contains(key)) {
            if (it.value().is_object() && base[key].is_object()) {
                prune_matching(it.value(), base[key]);
                if (it.value().empty()) {
                    it = overlay.erase(it);
                    continue;
                }
            } else if (it.value() == base[key]) {
                it = overlay.erase(it);
                continue;
            }
        }
        ++it;
    }

    if (overlay.size() == 1 && overlay.contains("config_version")) {
        overlay.clear();
    }
}

void JsonUtils::add_legacy_max_tokens_alias(json& request) {
    if (request.contains("max_completion_tokens") && !request.contains("max_tokens")) {
        request["max_tokens"] = request["max_completion_tokens"];
    }
}

json JsonUtils::with_legacy_max_tokens_alias(const json& request) {
    json modified = request;
    add_legacy_max_tokens_alias(modified);
    return modified;
}

bool JsonUtils::has_key(const json& j, const std::string& key) {
    return j.contains(key) && !j[key].is_null();
}

namespace {

// Length of the UTF-8 sequence that starts at text[i], or 0 when the byte there
// does not start a well-formed sequence (overlong, surrogate, out of range, or
// truncated).
size_t utf8_sequence_length(const std::string& text, size_t i) {
    const unsigned char lead = static_cast<unsigned char>(text[i]);
    size_t length = 0;
    unsigned int codepoint = 0;
    if (lead < 0x80) return 1;
    if ((lead & 0xE0) == 0xC0) { length = 2; codepoint = lead & 0x1F; }
    else if ((lead & 0xF0) == 0xE0) { length = 3; codepoint = lead & 0x0F; }
    else if ((lead & 0xF8) == 0xF0) { length = 4; codepoint = lead & 0x07; }
    else return 0;
    if (i + length > text.size()) return 0;
    for (size_t k = 1; k < length; ++k) {
        const unsigned char continuation = static_cast<unsigned char>(text[i + k]);
        if ((continuation & 0xC0) != 0x80) return 0;
        codepoint = (codepoint << 6) | (continuation & 0x3F);
    }
    if (length == 2 && codepoint < 0x80) return 0;                       // overlong
    if (length == 3 && codepoint < 0x800) return 0;                      // overlong
    if (length == 4 && codepoint < 0x10000) return 0;                    // overlong
    if (codepoint > 0x10FFFF) return 0;                                  // beyond Unicode
    if (codepoint >= 0xD800 && codepoint <= 0xDFFF) return 0;            // surrogate half
    return length;
}

} // namespace

std::string JsonUtils::sanitize_string(const std::string& text) {
    const char* const replacement = "\xEF\xBF\xBD";  // U+FFFD
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const size_t length = utf8_sequence_length(text, i);
        if (length == 0) {
            out += replacement;
            ++i;
            continue;
        }
        out.append(text, i, length);
        i += length;
    }
    return out;
}

void JsonUtils::sanitize_strings(json& value) {
    if (value.is_string()) {
        const std::string text = value.get<std::string>();
        const std::string safe = sanitize_string(text);
        if (safe != text) {
            value = safe;
        }
        return;
    }
    if (value.is_array()) {
        for (auto& element : value) {
            sanitize_strings(element);
        }
        return;
    }
    if (value.is_object()) {
        // Keys are data too: `sync` status maps are keyed by model name, and a name
        // that came from a CP1250 path is bytes, not UTF-8. Rebuild instead of walking
        // in place, because sanitising a key moves the entry. Two keys that collapse
        // onto the same sanitised name keep the later one, which is what a status
        // object wants (one entry per model, last write wins).
        json rebuilt = json::object();
        for (auto it = value.begin(); it != value.end(); ++it) {
            sanitize_strings(it.value());
            rebuilt[sanitize_string(it.key())] = it.value();
        }
        value = std::move(rebuilt);
    }
}

std::string JsonUtils::base64_encode(const std::string& input) {
    static const char base64_chars[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789+/";

    std::string output;
    output.reserve(((input.size() + 2) / 3) * 4);

    int val = 0;
    int valb = -6;
    for (unsigned char c : input) {
        val = (val << 8) + c;
        valb += 8;
        while (valb >= 0) {
            output.push_back(base64_chars[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) {
        output.push_back(base64_chars[((val << 8) >> (valb + 8)) & 0x3F]);
    }
    while (output.size() % 4) {
        output.push_back('=');
    }
    return output;
}

std::string JsonUtils::base64_decode(const std::string& input) {
    static const std::string base64_chars =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789+/";

    static const auto lookup = []() {
        std::vector<int> tbl(256, -1);
        for (int i = 0; i < 64; i++) {
            tbl[static_cast<unsigned char>(base64_chars[i])] = i;
        }
        return tbl;
    }();

    std::string output;
    int val = 0;
    int valb = -8;
    for (unsigned char c : input) {
        if (lookup[c] == -1) break;
        val = (val << 6) + lookup[c];
        valb += 6;
        if (valb >= 0) {
            output.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return output;
}

} // namespace utils
} // namespace lemon
