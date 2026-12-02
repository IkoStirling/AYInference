#include <AYInference/Inference.h>
#include <AYNetwork/HttpClient.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <iterator>
#include <set>
#include <map>

namespace ayt::inference {
namespace {
using Json = nlohmann::json;
#include "NativeTools.inc"
Json boundedJson(std::string_view text) {
    serializer::JsonValidationLimits limits; limits.maxBytes = 64 * 1024 * 1024; limits.maxNodes = 262144;
    if (!serializer::validateJsonDocument(text,"true",limits)) throw std::invalid_argument("provider envelope");
    return Json::parse(text);
}
bool loopback(const std::string& origin) {
    for (const auto* host : {"http://127.0.0.1", "http://localhost", "http://[::1]", "https://127.0.0.1", "https://localhost", "https://[::1]"}) {
        const std::string_view prefix(host);
        if (origin == prefix || (origin.starts_with(prefix) && origin.size() > prefix.size() && origin[prefix.size()] == ':')) return true;
    }
    return false;
}
bool cancelled(const Request& request) {
    try { return request.cancelled && request.cancelled(); } catch (...) { return true; }
}
void metadata(const Json& json, Result& result, bool responses) {
    if (json.contains("id") && json["id"].is_string()) result.providerRequestId = json["id"].get<std::string>().substr(0,256);
    if (json.contains("model") && json["model"].is_string()) result.model = json["model"].get<std::string>().substr(0,256);
    if (json.contains("usage") && json["usage"].is_object()) {
        const auto& usage = json["usage"];
        const auto* in = responses ? "input_tokens" : "prompt_tokens";
        const auto* out = responses ? "output_tokens" : "completion_tokens";
        if (usage.contains(in) && usage[in].is_number_unsigned()) result.usage.inputTokens = usage[in].get<std::uint64_t>();
        if (usage.contains(out) && usage[out].is_number_unsigned()) result.usage.outputTokens = usage[out].get<std::uint64_t>();
        const auto count=[](const Json& node,const char* name)->std::optional<std::uint64_t>{
            const auto found=node.find(name);if(found==node.end()||!found->is_number_unsigned())return {};return found->get<std::uint64_t>();
        };
        auto hit=count(usage,"prompt_cache_hit_tokens"),miss=count(usage,"prompt_cache_miss_tokens");
        const auto details=usage.find(responses?"input_tokens_details":"prompt_tokens_details");
        if(!hit&&details!=usage.end()&&details->is_object())hit=count(*details,"cached_tokens");
        const auto total=result.usage.inputTokens;
        if(total){
            if((hit&&*hit>*total)||(miss&&*miss>*total)||(hit&&miss&&*hit!=*total-*miss)){hit.reset();miss.reset();}
            else if(hit&&!miss)miss=*total-*hit;
            else if(miss&&!hit)hit=*total-*miss;
        }
        result.usage.cachedInputTokens=hit;result.usage.uncachedInputTokens=miss;
    }
}
std::string responseText(const Json& response, bool& refused) {
    std::string text;
    for (const auto& item : response.at("output")) {
        if (item.value("type", "") != "message") continue;
        for (const auto& part : item.at("content")) {
            if (part.value("type", "") == "refusal") refused = true;
            else if (part.value("type", "") == "output_text") text += part.at("text").get<std::string>();
        }
    }
    return text;
}
struct Sse {
    std::string buffer, data;
    std::function<bool(std::string_view)> dispatch;
    bool firstLine = true;
    bool skipLineFeed = false;

    bool finishLine() {
        std::string_view line(buffer);
        if (firstLine) {
            firstLine = false;
            constexpr std::string_view bom = "\xef\xbb\xbf";
            if (line.starts_with(bom)) line.remove_prefix(bom.size());
        }
        if (line.empty()) {
            if (data.empty()) return true;
            data.pop_back();
            const bool ok = dispatch(data);
            data.clear();
            return ok;
        }

        if (line.starts_with("data:")) {
            auto value = line.substr(5);
            if (value.starts_with(' ')) value.remove_prefix(1);
            data.append(value);
            data += '\n';
        }
        return true;
    }

    bool feed(std::string_view chunk) {
        while (!chunk.empty()) {
            if (skipLineFeed) {
                skipLineFeed = false;
                if (chunk.front() == '\n') chunk.remove_prefix(1);
            }

            const auto end = chunk.find_first_of("\r\n");
            buffer.append(chunk.substr(0, end));
            if (end == std::string_view::npos) break;

            skipLineFeed = chunk[end] == '\r';
            chunk.remove_prefix(end + 1);
            if (!finishLine()) return false;
            buffer.clear();
        }
        return true;
    }
};
}
Status validateModelProfile(const ModelProfile& profile) {
    constexpr std::string_view efforts[] = {"", "none", "minimal", "low", "medium", "high", "xhigh", "max"};
    if (std::find(std::begin(efforts),std::end(efforts),profile.reasoningEffort)==std::end(efforts)) return Status::Invalid;
    if (!profile.maxOutputTokensPerCall || profile.maxOutputTokensPerCall>1048576) return Status::Limit;
    if (!profile.maxRequestBytes || profile.maxRequestBytes>16*1024*1024 ||
        !profile.maxResponseBytes || profile.maxResponseBytes>64*1024*1024 ||
        profile.timeout.count()<=0 || profile.timeout>std::chrono::hours(1)) return Status::Invalid;
    if (profile.protocol==Protocol::Mock) return Status::Ok;
    if (profile.protocol!=Protocol::ChatCompletions && profile.protocol!=Protocol::Responses) return Status::Invalid;
    if (profile.model.empty() || profile.model.size()>256 || !net::http::validOrigin(profile.origin) ||
        (!profile.origin.starts_with("https://") && !loopback(profile.origin))) return Status::Invalid;
    if (profile.basePath.empty() || profile.basePath.front()!='/' || profile.basePath.back()=='/' ||
        profile.basePath.starts_with("//") || profile.basePath.find_first_of("?#\r\n")!=std::string::npos ||
        profile.basePath.find('\0')!=std::string::npos) return Status::Invalid;
    if (!profile.proxyOrigin.empty() &&
        (!profile.proxyOrigin.starts_with("http://") || !net::http::validOrigin(profile.proxyOrigin))) return Status::Invalid;
    return Status::Ok;
}
Result invoke(const ModelProfile& profile, const Request& request) {
    Result result; result.model = profile.model;
    auto failure = [&](Status status) { result.status = status; result.text.clear(); result.toolCalls.clear(); return result; };
    try {
    if (cancelled(request)) return failure(Status::Cancelled);
    const auto profileStatus=validateModelProfile(profile);if(profileStatus!=Status::Ok)return failure(profileStatus);
    if (request.maxOutputTokens>profile.maxOutputTokensPerCall) return failure(Status::Limit);
    if (request.messages.empty() || request.messages.size()>1024 || !request.maxOutputTokens || request.maxOutputTokens>1048576) return failure(Status::Invalid);
    std::size_t inputBytes = request.outputSchema.size();
    const auto declarations=toolDeclarations(profile,request,inputBytes);if(declarations!=Status::Ok)return failure(declarations);
    const auto history=toolHistory(profile,request,inputBytes);if(history!=Status::Ok)return failure(history);
    for (const auto& message : request.messages) {
        if (message.role != "system" && message.role != "developer" && message.role != "user" && message.role != "assistant" && message.role!="tool") return failure(Status::Invalid);
        inputBytes += message.text.size(); if (inputBytes > profile.maxRequestBytes) return failure(Status::Limit);
        if(!message.images.empty()&&(!profile.supportsVision||message.role!="user"))return failure(Status::Unsupported);
        if(message.images.size()>8)return failure(Status::Limit);
        for(const auto& image:message.images){
            inputBytes+=image.dataUrl.size();if(inputBytes>profile.maxRequestBytes)return failure(Status::Limit);
            bool prefix=false;for(const auto* mime:{"jpeg","png","webp","gif"})if(image.dataUrl.starts_with(std::string("data:image/")+mime+";base64,"))prefix=true;
            const auto comma=image.dataUrl.find(',');if(!prefix||comma==std::string::npos||comma+1==image.dataUrl.size()||(image.detail!="auto"&&image.detail!="low"&&image.detail!="high"))return failure(Status::Invalid);
            const auto data=std::string_view(image.dataUrl).substr(comma+1);if(data.size()%4||!std::all_of(data.begin(),data.end(),[](unsigned char c){return (c>='A'&&c<='Z')||(c>='a'&&c<='z')||(c>='0'&&c<='9')||c=='+'||c=='/'||c=='=';}))return failure(Status::Invalid);
            const auto padding=data.find('=');if(padding!=std::string_view::npos&&(padding+2<data.size()||!std::all_of(data.begin()+padding,data.end(),[](char c){return c=='=';})))return failure(Status::Invalid);
        }
    }
    if (!request.outputSchema.empty()) {
        auto validation = serializer::validateJsonSchema(request.outputSchema);
        if (!validation) { result.issues = std::move(validation.issues); return failure(Status::Invalid); }
        if (request.schemaName.empty() || request.schemaName.size() > 64 || !std::all_of(request.schemaName.begin(), request.schemaName.end(), [](unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-'; })) return failure(Status::Invalid);
        if (profile.protocol != Protocol::Mock && !profile.supportsJsonSchema) {
            if (!profile.supportsJsonObject) return failure(Status::Unsupported);
            if (Json::parse(request.outputSchema).value("type",Json()) != "object") return failure(Status::Unsupported);
        }
    }
    if (request.onText && !profile.supportsStreaming) return failure(Status::Unsupported);
    if (profile.protocol == Protocol::Mock) {
        if (profile.mockOutput.size() > profile.maxResponseBytes) return failure(Status::Limit);
        result.text = profile.mockOutput;
        if (request.onText) { try { if (!request.onText(result.text)) return failure(Status::Cancelled); } catch (...) { return failure(Status::Cancelled); } }
    } else {
        const auto credential = net::http::environmentCredential(profile.credentialEnvironment);
        if ((!profile.credentialEnvironment.empty() && credential.empty()) || (!loopback(profile.origin) && credential.empty())) return failure(Status::CredentialMissing);
        const bool responses = profile.protocol == Protocol::Responses;
        Json body{{"model", profile.model}, {"stream", static_cast<bool>(request.onText)}};
        Json messages = Json::array();for(const auto& message:request.messages){
            if(message.role=="tool"){
                if(responses)messages.push_back({{"type","function_call_output"},{"call_id",message.toolCallId},{"output",message.text}});
                else messages.push_back({{"role","tool"},{"tool_call_id",message.toolCallId},{"content",message.text}});
                continue;
            }
            if(!message.toolCalls.empty()){
                if(responses){
                    if(!message.text.empty())messages.push_back({{"role","assistant"},{"content",message.text}});
                    for(const auto& call:message.toolCalls)messages.push_back({{"type","function_call"},{"call_id",call.id},{"name",call.name},{"arguments",call.arguments}});
                }else{
                    Json calls=Json::array();for(const auto& call:message.toolCalls)calls.push_back({{"id",call.id},{"type","function"},{"function",{{"name",call.name},{"arguments",call.arguments}}}});
                    messages.push_back({{"role","assistant"},{"content",message.text.empty()?Json(nullptr):Json(message.text)},{"tool_calls",std::move(calls)}});
                }continue;
            }
            if(message.images.empty()){messages.push_back({{"role",message.role},{"content",message.text}});continue;}
            Json parts=Json::array();if(!message.text.empty())parts.push_back({{"type",responses?"input_text":"text"},{"text",message.text}});
            for(const auto& image:message.images)if(responses)parts.push_back({{"type","input_image"},{"image_url",image.dataUrl},{"detail",image.detail}});else parts.push_back({{"type","image_url"},{"image_url",{{"url",image.dataUrl},{"detail",image.detail}}}});
            messages.push_back({{"role",message.role},{"content",parts}});
        }
        body[responses ? "input" : "messages"] = std::move(messages);
        body[responses ? "max_output_tokens" : profile.legacyMaxTokens ? "max_tokens" : "max_completion_tokens"] = request.maxOutputTokens;
        if (responses) body["store"] = false;
        else if (request.onText) body["stream_options"] = {{"include_usage",true}};
        if(!profile.reasoningEffort.empty()){if(responses)body["reasoning"]={{"effort",profile.reasoningEffort}};else body["reasoning_effort"]=profile.reasoningEffort;}
        if(!request.tools.empty()){
            body["tools"]=Json::array();for(const auto& tool:request.tools){
                Json definition={{"name",tool.name},{"description",tool.description},{"parameters",Json::parse(tool.parameters)}};if(tool.strict)definition["strict"]=true;
                if(responses){definition["type"]="function";body["tools"].push_back(std::move(definition));}
                else body["tools"].push_back({{"type","function"},{"function",std::move(definition)}});
            }
            body["tool_choice"]="auto";
        }
        if (!request.outputSchema.empty()) {
            auto schema = Json::parse(request.outputSchema);
            if (!profile.supportsJsonSchema) {
                if (responses) body["text"]["format"] = {{"type","json_object"}};
                else body["response_format"] = {{"type","json_object"}};
            } else if (responses) body["text"]["format"] = {{"type","json_schema"},{"name",request.schemaName},{"strict",true},{"schema",schema}};
            else body["response_format"] = {{"type","json_schema"},{"json_schema",{{"name",request.schemaName},{"strict",true},{"schema",schema}}}};
        }
        net::http::Request wire; wire.origin = profile.origin; wire.path = profile.basePath + (responses ? "/responses" : "/chat/completions");
        wire.body = body.dump(); if (wire.body.size() > profile.maxRequestBytes) return failure(Status::Limit);
        wire.headers = {{"Content-Type","application/json"}};
        if (!credential.empty()) wire.headers.emplace_back("Authorization", "Bearer " + credential);
        wire.timeout = profile.timeout; wire.maxResponseBytes = profile.maxResponseBytes; wire.cancelled = request.cancelled;
        wire.proxyOrigin=profile.proxyOrigin;wire.useSystemProxy=profile.useSystemProxy;
        bool finished = false, doneMarker = false, refused = false, malformed = false, userStopped = false, unsupportedTool=false, toolFinish=false;
        std::map<int,ToolCall> streamedCalls;
        Sse sse;
        sse.dispatch = [&](std::string_view data) {
            if (data == "[DONE]") { doneMarker = true; return true; }
            if (doneMarker) { malformed = true; return false; }
            try {
                const auto event = boundedJson(data);
                std::string delta;
                if (responses) {
                    const auto type = event.value("type", "");
                    if (type == "response.output_text.delta") delta = event.at("delta").get<std::string>();
                    else if (type == "response.refusal.delta" || type == "response.refusal.done") refused = true;
                    else if (type == "response.completed") {
                        const auto& r = event.at("response");finished=r.value("status", "")=="completed";metadata(r,result,true);responseCalls(r,result.toolCalls);
                        for(const auto& item:r.at("output"))if(item.value("type",std::string{})=="custom_tool_call")unsupportedTool=true;
                        bool finalRefused=false;const auto full=responseText(r,finalRefused);refused=refused||finalRefused;
                        if(!full.empty()){if(full.starts_with(result.text))delta=full.substr(result.text.size());else result.text=full;}
                    }
                    else if(type=="response.incomplete"){finished=false;}
                    else if (type == "response.failed" || type == "error") { malformed = true; return false; }
                } else {
                    if (event.contains("error")) { malformed = true; return false; }
                    metadata(event,result,false);
                    for (const auto& choice : event.at("choices")) {
                        if (choice.value("index",0) != 0) continue;
                        const auto& value = choice.at("delta");
                        if (value.contains("refusal") && !value["refusal"].is_null()) refused = true;
                        if(value.contains("tool_calls"))for(const auto& part:value.at("tool_calls")){
                            if(!profile.supportsToolCalls){unsupportedTool=true;continue;}
                            if(part.value("type",std::string("function"))!="function"){unsupportedTool=true;continue;}
                            const auto index=part.at("index").get<int>();if(index<0||index>=16){malformed=true;return false;}
                            auto& call=streamedCalls[index];if(part.contains("id"))call.id+=part.at("id").get<std::string>();
                            if(part.contains("function")){const auto& function=part.at("function");if(function.contains("name"))call.name+=function.at("name").get<std::string>();if(function.contains("arguments"))call.arguments+=function.at("arguments").get<std::string>();}
                        }
                        if (value.contains("content") && !value["content"].is_null()) delta += value["content"].get<std::string>();
                        if(choice.contains("finish_reason")&&!choice["finish_reason"].is_null()){toolFinish=choice["finish_reason"]=="tool_calls";finished=choice["finish_reason"]=="stop"||toolFinish;}
                    }
                }
                result.text += delta;
                if (!delta.empty()) { if (!request.onText(delta)) { userStopped = true; return false; } }
                return true;
            } catch (...) { malformed = true; return false; }
        };
        if (request.onText) wire.onChunk = [&](std::string_view chunk) { return sse.feed(chunk); };
        auto response = net::http::perform(wire); result.httpStatus = response.httpStatus;
        if (userStopped || cancelled(request)) return failure(Status::Cancelled);
        if (response.status == net::http::Status::Timeout) return failure(Status::Timeout);
        if (response.status == net::http::Status::Limit) { result.issues.push_back({"/limits/response_bytes","response_bytes"}); return failure(Status::Limit); }
        if (malformed) return failure(Status::Provider);
        if(unsupportedTool)return failure(Status::Unsupported);
        if(response.status==net::http::Status::Cancelled)return failure(Status::Cancelled);
        if (!response) return failure(Status::Transport);
        if (response.httpStatus < 200 || response.httpStatus >= 300) return failure(Status::Provider);
        if (request.onText) {
            if (!sse.buffer.empty() || !sse.data.empty() || !finished || (!responses && !doneMarker)) return failure(Status::Incomplete);
            if(!responses)for(auto& [index,call]:streamedCalls)result.toolCalls.push_back(std::move(call));
        } else {
            try {
                const auto value = boundedJson(response.body);
                metadata(value,result,responses);
                if (responses) { finished = value.value("status", "") == "completed"; result.text = responseText(value, refused);responseCalls(value,result.toolCalls);for(const auto& item:value.at("output"))if(item.value("type",std::string{})=="custom_tool_call")return failure(Status::Unsupported); }
                else {
                    const auto& choice = value.at("choices").at(0); const auto& message = choice.at("message");
                    refused = message.contains("refusal") && !message["refusal"].is_null();
                    const auto reason=choice.value("finish_reason",std::string{});toolFinish=reason=="tool_calls";finished=reason=="stop"||toolFinish;
                    if(message.contains("tool_calls"))for(const auto& call:message.at("tool_calls")){
                        if(call.value("type",std::string{})!="function")return failure(Status::Unsupported);
                        result.toolCalls.push_back({call.at("id"),call.at("function").at("name"),call.at("function").at("arguments")});
                    }
                    if (message.contains("content") && message["content"].is_string()) result.text = message["content"].get<std::string>();
                }
            } catch (...) { return failure(Status::Provider); }
        }
        if (refused) return failure(Status::Refused);
        if (!finished) return failure(Status::Incomplete);
        if(toolFinish&&result.toolCalls.empty())return failure(Status::Provider);
    }
    if (cancelled(request)) return failure(Status::Cancelled);
    const auto tools=validateToolCalls(profile,request,result);if(tools!=Status::Ok)return failure(tools);
    if (result.toolCalls.empty()&&!request.outputSchema.empty()) {
        auto validation = serializer::validateJsonDocument(result.text, request.outputSchema);
        if (!validation) { result.issues = std::move(validation.issues); return failure(Status::InvalidOutput); }
    }
    result.status = Status::Ok; return result;
    } catch (...) { return failure(Status::Invalid); }
}
ContextAssembly assembleContext(std::vector<ContextFragment> fragments, std::size_t maxBytes) {
    std::stable_sort(fragments.begin(),fragments.end(),[](const auto& a,const auto& b) { return a.priority > b.priority; });
    ContextAssembly out; std::set<std::string> seen;
    for (auto& f : fragments) {
        if (f.id.empty() || !seen.insert(f.id).second || f.text.size() > maxBytes - out.bytes) out.omitted.push_back(f.id);
        else { out.bytes += f.text.size(); out.selected.push_back(std::move(f)); }
    }
    return out;
}
}
