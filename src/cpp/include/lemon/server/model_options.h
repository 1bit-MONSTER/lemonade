#pragma once

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "lemon/server/route_error.h"
#include "lemon/server/server_context.h"

namespace lemon {

struct ModelInfo;

using ModelOptionsMutation =
    std::function<bool(const std::string& model_key, ModelInfo& info, httplib::Response& res)>;

// The saved, effective and default options that every models/{id}/options route returns.
nlohmann::ordered_json model_options_schema();

// The three options routes resolve the model their path's id names, apply their mutation
// (none for GET), and answer with the saved, effective and default options. The
// mutation updates info to the state the response describes; returning false means
// it already wrote an error.
void respond_with_model_options(ServerContext& ctx, const std::string& id,
                                httplib::Response& res, const ModelOptionsMutation& mutation);
std::vector<RouteError> model_options_errors();

// 'ctx_size' is a settable option only for recipes that launch with a server-side
// context flag. A recipe that sizes its context from the model's own bundle (loom,
// whispercpp, kokoro, trellis) would answer "unknown option", which reads like a
// typo and hides both the reason and the capacity the model already has.
//
// The four recipes whose bundle really carries the context capacity, measured by
// POSTing ctx_size at each and reading the reply. Any other recipe without a
// ctx_size key keeps the generic "unknown option": it may lack the key for a
// different reason (a backend that takes no context, or one supplied from
// outside), and a wrong reason is worse than an unspecific one.
inline bool ctx_size_comes_from_bundle(const std::string& recipe) {
    static const std::set<std::string> kMeasured{"loom", "whispercpp", "kokoro", "trellis"};
    return kMeasured.count(recipe) > 0;
}

inline std::string ctx_size_fixed_message(const std::string& recipe, std::int64_t context_window) {
    std::string message = "'ctx_size' is not settable for the '" + recipe +
        "' recipe: its context capacity comes from the model bundle, not from a server flag";
    if (context_window > 0) {
        message += " (" + std::to_string(context_window) + " tokens)";
    }
    return message;
}

} // namespace lemon
