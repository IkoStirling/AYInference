#pragma once
#include <AYSerializer/JsonSchema.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ayt::inference {
enum class Protocol { Mock, ChatCompletions, Responses };
enum class Status { Ok, Invalid, Unsupported, CredentialMissing, Cancelled, Timeout, Transport, Provider, Refused, Incomplete, InvalidOutput, Limit };
struct ModelProfile {
    Protocol protocol = Protocol::Mock;
    std::string origin;
    std::string basePath = "/v1";
    std::string model;
    std::string credentialEnvironment;
    bool supportsJsonSchema = false;
    /// Opt-in JSON-object wire mode when strict Schema is unavailable.
    /// A caller-provided object schema is still validated locally.
    bool supportsJsonObject = false;
    bool supportsStreaming = true;
    bool legacyMaxTokens = false;
    /// Explicit opt-in to user-message images. No model-name inference.
    bool supportsVision = false;
    std::chrono::milliseconds timeout{30000};
    std::size_t maxRequestBytes = 2 * 1024 * 1024;
    std::size_t maxResponseBytes = 4 * 1024 * 1024;
    std::uint32_t maxOutputTokensPerCall = 8192;
    std::string mockOutput = "{}";
    /// Optional explicit HTTP proxy or opt-in Windows manual proxy configuration.
    std::string proxyOrigin;
    bool useSystemProxy = false;
    /// Explicit opt-in to standard function tool proposals. The engine validates
    /// their arguments against caller declarations and never executes a tool.
    bool supportsToolCalls = false;
    /// Explicit provider-compatible effort label. Empty leaves provider default.
    /// Responses emits reasoning.effort; Chat emits reasoning_effort. No model
    /// inference, hidden-reasoning access, provider fallback or capability grant.
    std::string reasoningEffort;
};
struct ToolDefinition {
    std::string name, description, parameters;
    bool strict = false;
};
struct ToolCall { std::string id, name, arguments; };
struct ImageInput {
    /// Bounded data:image/{jpeg,png,webp,gif};base64,... only. This API never
    /// fetches an arbitrary image URL or exposes a local file path to a provider.
    std::string dataUrl;
    std::string detail = "auto"; // auto / low / high
};
struct Message {
    std::string role, text;
    std::vector<ImageInput> images;
    /// Assistant function-call history; must be followed by matching tool results.
    std::vector<ToolCall> toolCalls;
    /// For role=tool only. Images remain separate user-message observations.
    std::string toolCallId;
};
struct Request {
    std::vector<Message> messages;
    std::string outputSchema;
    std::string schemaName = "output";
    std::uint32_t maxOutputTokens = 1024;
    /// Must be safe to call concurrently from the invoking/watchdog threads.
    std::function<bool()> cancelled;
    /// Tentative text only. Must not execute proposals; consume Result after validation.
    std::function<bool(std::string_view)> onText;
    /// Explicit function declarations; requires supportsToolCalls. Parameters
    /// use the supported object-schema subset. No dispatch or execution occurs.
    std::vector<ToolDefinition> tools;
};
struct Usage {
    std::optional<std::uint64_t> inputTokens, outputTokens;
    /// Provider-reported input cache accounting; absent is unknown, never zero.
    /// Chat/Responses cached-token details and DeepSeek hit/miss aliases are
    /// supported. A missing complement is derived only from a known total.
    std::optional<std::uint64_t> cachedInputTokens, uncachedInputTokens;
};
struct Result {
    Status status = Status::Invalid;
    int httpStatus = 0;
    std::string text, providerRequestId, model;
    Usage usage;
    std::vector<serializer::JsonValidationIssue> issues;
    /// Structurally validated proposals, never executed or authorized by engine.
    /// outputSchema validates final text only when no function call is returned.
    std::vector<ToolCall> toolCalls;
    explicit operator bool() const noexcept { return status == Status::Ok; }
};
/// Check static profile limits and routing before saving or invoking a profile.
/// This performs no network I/O, resolves no credentials, and does not test
/// provider compatibility. Limit denotes an invalid profile token ceiling.
Status validateModelProfile(const ModelProfile& profile);
/// Stateless model invocation. Profiles own protocol/capability choices; business
/// schemas and context remain caller-owned. No automatic retries or tool execution.
/// Remote providers require HTTPS and an environment credential. Literal loopback
/// endpoints may use HTTP and omit authentication for local model servers.
Result invoke(const ModelProfile& profile, const Request& request);
struct ContextFragment { std::string id, text, source; int priority = 0; };
struct ContextAssembly { std::vector<ContextFragment> selected; std::vector<std::string> omitted; std::size_t bytes = 0; };
/// Stable priority selection over already-authorized material. Byte budget is not
/// a token/context-window guarantee; applications can impose model-specific limits.
ContextAssembly assembleContext(std::vector<ContextFragment> fragments, std::size_t maxBytes);
}
