#include "raon_frontend.hpp"

#include "chat/chat_continue.hpp"
#include "minja/chat-template.hpp"
#include "tokenizers_cpp.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
// onig_sys is compiled by Cargo and retains a dynamic-UCRT import even when
// the enclosing static library requests crt-static. Resolve it to the static CRT.
extern "C" {
using flm_strcat_s_fn = errno_t(__cdecl*)(char*, std::size_t, const char*);
__declspec(selectany) flm_strcat_s_fn __imp_strcat_s = &strcat_s;
}
#endif

namespace raon_ext {
namespace {

using json = nlohmann::ordered_json;

std::string to_string(flm_span_v1 s) {
    return s.data ? std::string(static_cast<const char*>(s.data), s.size) : std::string();
}

flm_span_v1 to_span(const std::string& s) {
    return {s.data(), s.size()};
}

void set_error(const flm_error_sink_v1* sink, const std::string& msg) {
    if (sink && sink->set_error) {
        sink->set_error(sink->context, msg.data(), msg.size());
    }
}

template <class Fn>
int guard(const flm_error_sink_v1* error, Fn&& fn) {
    try {
        std::forward<Fn>(fn)();
        return FLM_MODEL_EXTENSION_STATUS_OK;
    } catch (const std::invalid_argument& e) {
        set_error(error, e.what());
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        set_error(error, e.what());
    } catch (...) {
        set_error(error, "unknown raon_model_extension frontend exception");
    }
    return FLM_MODEL_EXTENSION_STATUS_ERROR;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct Prepared {
    std::vector<int32_t> tokens;
    std::string prompt_tail;
};

class RaonFrontend {
public:
    int load(const flm_frontend_load_context_v1* context, flm_frontend_traits_v1* traits) {
        if (!context ||
            context->struct_size < FLM_FRONTEND_LOAD_CONTEXT_V1_MIN_SIZE ||
            !traits ||
            traits->struct_size < FLM_FRONTEND_TRAITS_V1_MIN_SIZE) {
            return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
        }
        model_path_ = to_string(context->model_path);
        const json cfg = json::parse(read_file(model_path_ / "config.json"));
        const json tok_cfg = json::parse(read_file(model_path_ / "tokenizer_config.json"));

        vocab_size_ = cfg.value("vocab_size", 259840u);
        eos_.clear();
        const json gen_path = (std::filesystem::exists(model_path_ / "generation_config.json"))
            ? json::parse(read_file(model_path_ / "generation_config.json"))
            : json::object();
        if (gen_path.contains("eos_token_id")) {
            const auto& eos = gen_path["eos_token_id"];
            if (eos.is_array()) {
                for (const auto& v : eos) eos_.push_back(v.get<int32_t>());
            } else {
                eos_.push_back(eos.get<int32_t>());
            }
        } else {
            eos_ = {259202, 259200};
        }

        has_bos_ = tok_cfg.contains("bos_token_id") && tok_cfg["bos_token_id"].is_number_integer();
        bos_ = has_bos_ ? tok_cfg["bos_token_id"].get<int32_t>() : -1;

        tokenizer_ = tokenizers::Tokenizer::FromBlobJSON(read_file(model_path_ / "tokenizer.json"));
        if (!tokenizer_) throw std::runtime_error("failed to load tokenizer.json");
        tokenizer_path_ = (model_path_ / "tokenizer.json").string();

        const auto tmpl_path = model_path_ / "chat_template.jinja";
        const std::string tmpl_src = std::filesystem::exists(tmpl_path)
            ? read_file(tmpl_path)
            : tok_cfg.at("chat_template").get<std::string>();
        const std::string bos_tok = tok_cfg.contains("bos_token") && tok_cfg["bos_token"].is_string()
            ? tok_cfg["bos_token"].get<std::string>()
            : std::string();
        const std::string eos_tok = tok_cfg.contains("eos_token") && tok_cfg["eos_token"].is_string()
            ? tok_cfg["eos_token"].get<std::string>()
            : std::string("<|im_end|>");
        chat_template_ = std::make_unique<minja::chat_template>(tmpl_src, bos_tok, eos_tok);

        const std::size_t capacity = traits->struct_size;
        traits->struct_size = std::min(capacity, sizeof(*traits));
        traits->flags = current_flags();
        traits->vocabulary_size = vocab_size_;
        traits->bos_token_id = bos_;
        traits->has_bos_token_id = has_bos_ ? 1u : 0u;
        traits->eos_token_ids = eos_.data();
        traits->eos_token_ids_size = eos_.size();
        // Raon-1-nano uses <think>...</think> and <tool_call><function=...><parameter=...>,
        // matching FastFlowLM's built-in qwen_xml parser.
        traits->chat_format = {"qwen_xml", 8};
        traits->tokenizer_json_path = to_span(tokenizer_path_);
        return FLM_MODEL_EXTENSION_STATUS_OK;
    }

    std::string render(json messages, json tools, bool continued, std::string* prompt_tail = nullptr) {
        normalize_tool_arguments(messages);
        if (!system_prompt_.empty()) {
            if (messages.empty() || messages[0].value("role", "") != "system") {
                json updated = json::array();
                updated.push_back({{"role", "system"}, {"content", system_prompt_}});
                for (auto& m : messages) updated.push_back(std::move(m));
                messages = std::move(updated);
            }
        }

        minja::chat_template_options opts;
        opts.polyfill_tools = false;
        opts.polyfill_tool_calls = false;
        opts.polyfill_tool_responses = false;
        opts.polyfill_object_arguments = false;

        minja::chat_template_inputs input;
        input.messages = messages;
        input.tools = tools;
        input.extra_context["enable_thinking"] = enable_thinking_;

        if (!continued) {
            input.add_generation_prompt = true;
            if (prompt_tail) prompt_tail->clear();
            return chat_template_->apply(input, opts);
        }
        if (messages.empty() || messages.back().value("role", "") != "assistant") {
            throw std::invalid_argument("continue_final_message requires a final assistant message");
        }
        const auto apply_fn = [&](const json& val, bool gen_prompt) {
            auto copy = input;
            copy.messages = val;
            copy.add_generation_prompt = gen_prompt;
            return chat_template_->apply(copy, opts);
        };
        chat_continued res = chat_continue_prompt(apply_fn, messages);
        if (prompt_tail) *prompt_tail = res.turn;
        return res.prompt;
    }

    Prepared* prepare(flm_span_v1 request_json, const flm_cancellation_v1* cancellation) {
        if (cancellation && cancellation->is_cancelled &&
            cancellation->is_cancelled(cancellation->context)) {
            throw std::runtime_error("cancelled");
        }
        const json req = json::parse(to_string(request_json));
        json messages = req.value("messages", json::array());
        const json tools = req.value("tools", json::object());
        if (messages.empty()) {
            const std::string prompt = req.value("prompt", std::string());
            if (prompt.empty()) {
                throw std::invalid_argument("request requires prompt or messages");
            }
            messages.push_back({{"role", "user"}, {"content", prompt}});
        }
        const bool continued = req.value("continue_final_message", false);
        pending_decode_ids_.clear();
        auto prepared = std::make_unique<Prepared>();
        const std::string rendered = render(std::move(messages), tools, continued, &prepared->prompt_tail);
        const std::vector<int> ids = tokenizer_->Encode(rendered);
        prepared->tokens.assign(ids.begin(), ids.end());
        return prepared.release();
    }

    std::vector<int32_t> encode(const std::string& text) {
        const auto ids = tokenizer_->Encode(text);
        return {ids.begin(), ids.end()};
    }

    std::string decode(int32_t token) {
        if (std::find(eos_.begin(), eos_.end(), token) != eos_.end()) {
            std::string flushed;
            if (!pending_decode_ids_.empty()) {
                flushed = tokenizer_->Decode(pending_decode_ids_);
                pending_decode_ids_.clear();
            }
            return flushed + tokenizer_->Decode({token});
        }
        pending_decode_ids_.push_back(token);
        std::string out = tokenizer_->Decode(pending_decode_ids_);
        if (out.find("\xEF\xBF\xBD") == std::string::npos || pending_decode_ids_.size() >= 4) {
            pending_decode_ids_.clear();
            return out;
        }
        return {};
    }

    int configure(const std::string& name, const json& value) {
        if (name == "enable_think") {
            enable_thinking_ = value.get<bool>();
        } else if (name == "toggle_think") {
            enable_thinking_ = !enable_thinking_;
        } else if (name == "reasoning_effort") {
            const std::string effort = value.get<std::string>();
            enable_thinking_ = (effort != "none");
        } else if (name == "system_prompt") {
            system_prompt_ = value.get<std::string>();
        } else {
            return FLM_MODEL_EXTENSION_STATUS_UNSUPPORTED;
        }
        return FLM_MODEL_EXTENSION_STATUS_OK;
    }

    uint32_t current_flags() const noexcept {
        return FLM_FRONTEND_TRAIT_SUPPORTS_LOGPROBS |
               FLM_FRONTEND_TRAIT_SUPPORTS_CONTINUE_FINAL_MESSAGE |
               FLM_FRONTEND_TRAIT_TOOLS_ENABLED |
               (enable_thinking_ ? FLM_FRONTEND_TRAIT_THINKING_ENABLED : 0u);
    }

private:
    static void normalize_tool_arguments(json& messages) {
        for (auto& m : messages) {
            if (!m.is_object() || !m.contains("tool_calls")) continue;
            for (auto& call : m["tool_calls"]) {
                if (!call.contains("function") || !call["function"].contains("arguments")) continue;
                auto& args = call["function"]["arguments"];
                if (!args.is_string()) continue;
                const auto parsed = json::parse(args.get<std::string>(), nullptr, false);
                if (parsed.is_object()) args = parsed;
            }
        }
    }

    std::filesystem::path model_path_;
    std::unique_ptr<tokenizers::Tokenizer> tokenizer_;
    std::unique_ptr<minja::chat_template> chat_template_;
    std::vector<int32_t> eos_;
    std::string tokenizer_path_;
    uint32_t vocab_size_ = 259840;
    int32_t bos_ = -1;
    bool has_bos_ = false;
    bool enable_thinking_ = true;  // Raon-1-nano enables thinking by default
    std::string system_prompt_;
    std::vector<int32_t> pending_decode_ids_;
};

int cb_load(void* obj, const flm_frontend_load_context_v1* ctx,
            flm_frontend_traits_v1* traits, const flm_error_sink_v1* err) {
    if (!obj) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        const int st = static_cast<RaonFrontend*>(obj)->load(ctx, traits);
        if (st != FLM_MODEL_EXTENSION_STATUS_OK) throw std::invalid_argument("invalid frontend load context");
    });
}

int cb_prepare(void* obj, flm_span_v1 req_json, const flm_cancellation_v1* cancel,
               flm_prepared_request_v1* req, const flm_error_sink_v1* err) {
    if (!obj || !req || req->struct_size < FLM_PREPARED_REQUEST_V1_MIN_SIZE) {
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    }
    return guard(err, [&] {
        std::unique_ptr<Prepared> prep(static_cast<RaonFrontend*>(obj)->prepare(req_json, cancel));
        const std::size_t cap = req->struct_size;
        req->struct_size = std::min(cap, sizeof(*req));
        req->tokens = {prep->tokens.data(), prep->tokens.size()};
        req->payload = {sizeof(flm_prefill_payload_v1), {}, nullptr};
        req->has_payload = 0u;
        req->first_payload_token_count = 0u;
        req->release_context = prep.release();
        req->release = [](void* p) { delete static_cast<Prepared*>(p); };
        if (cap >= FLM_PREPARED_REQUEST_V1_PROMPT_TAIL_SIZE) {
            auto* p = static_cast<Prepared*>(req->release_context);
            req->prompt_tail = to_span(p->prompt_tail);
        }
    });
}

int cb_encode(void* obj, flm_span_v1 text, flm_i32_view_v1* out, const flm_error_sink_v1* err) {
    if (!obj || !out) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        thread_local std::vector<int32_t> tokens;
        tokens = static_cast<RaonFrontend*>(obj)->encode(to_string(text));
        *out = {tokens.data(), tokens.size()};
    });
}

int cb_decode(void* obj, int32_t token, flm_span_v1* out, const flm_error_sink_v1* err) {
    if (!obj || !out) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    return guard(err, [&] {
        thread_local std::string text;
        text = static_cast<RaonFrontend*>(obj)->decode(token);
        *out = to_span(text);
    });
}

int cb_apply_template(void* obj, flm_span_v1 messages, flm_span_v1 tools, uint32_t continued,
                      flm_chat_template_result_v1* res, const flm_error_sink_v1* err) {
    if (!obj || !res || res->struct_size < FLM_CHAT_TEMPLATE_RESULT_V1_MIN_SIZE) {
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    }
    return guard(err, [&] {
        thread_local std::string text;
        thread_local std::string tail;
        text = static_cast<RaonFrontend*>(obj)->render(
            json::parse(to_string(messages)),
            json::parse(to_string(tools)),
            continued != 0,
            &tail);
        const std::size_t cap = res->struct_size;
        res->struct_size = std::min(cap, sizeof(*res));
        res->text = to_span(text);
        res->prompt_tail = to_span(tail);
    });
}

int cb_configure(void* obj, flm_span_v1 name, flm_span_v1 value, const flm_error_sink_v1* err) {
    if (!obj) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    try {
        return static_cast<RaonFrontend*>(obj)->configure(to_string(name), json::parse(to_string(value)));
    } catch (const std::exception& e) {
        set_error(err, e.what());
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    }
}

int cb_query_flags(void* obj, uint32_t* flags, const flm_error_sink_v1*) {
    if (!obj || !flags) return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    *flags = static_cast<RaonFrontend*>(obj)->current_flags();
    return FLM_MODEL_EXTENSION_STATUS_OK;
}

}  // namespace

int CreateFrontend(
    void*,
    const flm_frontend_create_context_v1* context,
    flm_model_frontend_v1* frontend,
    const flm_error_sink_v1* error) {
    if (!context ||
        context->struct_size < FLM_FRONTEND_CREATE_CONTEXT_V1_MIN_SIZE ||
        !frontend ||
        frontend->struct_size < FLM_MODEL_FRONTEND_V1_MIN_SIZE) {
        return FLM_MODEL_EXTENSION_STATUS_INVALID_ARGUMENT;
    }
    return guard(error, [&] {
        const std::size_t cap = frontend->struct_size;
        auto obj = std::make_unique<RaonFrontend>();
        frontend->struct_size = std::min(cap, sizeof(*frontend));
        frontend->object = obj.release();
        frontend->destroy = [](void* p) { delete static_cast<RaonFrontend*>(p); };
        frontend->load = cb_load;
        frontend->prepare = cb_prepare;
        frontend->encode = cb_encode;
        frontend->decode_token = cb_decode;
        frontend->apply_chat_template = cb_apply_template;
        if (cap >= FLM_MODEL_FRONTEND_V1_CONFIGURE_SIZE) {
            frontend->configure = cb_configure;
        }
        if (cap >= FLM_MODEL_FRONTEND_V1_QUERY_FLAGS_SIZE) {
            frontend->query_flags = cb_query_flags;
        }
    });
}

}  // namespace raon_ext
