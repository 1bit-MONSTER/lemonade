#include "lemon/server/model_options.h"

#include <cstdio>
#include <string>

using lemon::ctx_size_comes_from_bundle;
using lemon::ctx_size_fixed_message;

namespace {

int failures = 0;

void check(bool condition, const std::string& name) {
    printf("[%s] %s\n", condition ? "PASS" : "FAIL", name.c_str());
    if (!condition) {
        ++failures;
    }
}

void test_names_the_reason_and_the_recipe() {
    const std::string message = ctx_size_fixed_message("loom", 32768);
    check(message.find("not settable") != std::string::npos, "says the option is not settable");
    check(message.find("'loom'") != std::string::npos, "names the recipe");
    check(message.find("model bundle") != std::string::npos, "names where the capacity comes from");
    check(message.find("(32768 tokens)") != std::string::npos, "reports the capacity the model has");
    check(message.find("Unknown option") == std::string::npos, "does not read like a typo");
}

void test_omits_an_unknown_capacity() {
    const std::string message = ctx_size_fixed_message("loom", 0);
    check(message.find("tokens)") == std::string::npos, "no capacity parenthetical when it is unknown");
    check(message.find("'loom'") != std::string::npos, "still names the recipe");
}

void test_is_recipe_agnostic() {
    const std::string message = ctx_size_fixed_message("whispercpp", 1024);
    check(message.find("'whispercpp'") != std::string::npos, "applies to every recipe that fixes its own context");
    check(message.find("(1024 tokens)") != std::string::npos, "reports the capacity");
    check(ctx_size_comes_from_bundle("loom"), "loom sizes from its bundle");
    check(ctx_size_comes_from_bundle("trellis"), "trellis sizes from its bundle");
    check(!ctx_size_comes_from_bundle("vllm"), "a recipe that was never measured keeps the generic refusal");
    check(!ctx_size_comes_from_bundle(""), "an unknown recipe keeps the generic refusal");
}

} // namespace

int main() {
    test_names_the_reason_and_the_recipe();
    test_omits_an_unknown_capacity();
    test_is_recipe_agnostic();
    printf("\n%s (%d failure(s))\n", failures == 0 ? "All option-rejection checks passed" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
