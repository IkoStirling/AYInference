#include <AYInference/TurnBudget.h>
#include <algorithm>
#include <utility>

namespace ayt::inference {
namespace {

Status checkStop(const std::function<bool()>& cancelled,
                 std::chrono::steady_clock::time_point deadline) noexcept {
    try {
        if (cancelled && cancelled()) return Status::Cancelled;
    } catch (...) {
        return Status::Cancelled;
    }
    return std::chrono::steady_clock::now() >= deadline ? Status::Timeout : Status::Ok;
}

} // namespace

TurnBudget::TurnBudget(TurnLimits limits, std::function<bool()> cancelled)
    : limits_(limits), cancelled_(std::move(cancelled)) {}

Status TurnBudget::stopStatus() const noexcept {
    return checkStop(cancelled_, limits_.deadline);
}

std::function<bool()> TurnBudget::cancellation() const {
    return [cancelled = cancelled_, deadline = limits_.deadline] {
        return checkStop(cancelled, deadline) != Status::Ok;
    };
}

Status TurnBudget::startModelAttempt(std::chrono::milliseconds& timeout,
                                    std::chrono::milliseconds minimumRemaining) noexcept {
    if (const auto status = stopStatus(); status != Status::Ok) return status;
    if (!remainingModelAttempts()) return Status::Limit;
    if (timeout.count() <= 0 || minimumRemaining.count() <= 0) return Status::Invalid;

    const auto now = std::chrono::steady_clock::now();
    if (now >= limits_.deadline) return Status::Timeout;
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(limits_.deadline - now);
    if (remaining < minimumRemaining) return Status::Timeout;
    timeout = (std::min)(timeout, remaining);
    ++modelAttempts_;
    return Status::Ok;
}

Status TurnBudget::startToolRound() noexcept {
    if (const auto status = stopStatus(); status != Status::Ok) return status;
    if (!remainingToolRounds()) return Status::Limit;
    ++toolRounds_;
    return Status::Ok;
}

} // namespace ayt::inference
