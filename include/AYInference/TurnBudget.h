#pragma once

#include <AYInference/Inference.h>
#include <span>

namespace ayt::inference {

struct TurnLimits {
    std::size_t modelAttempts;
    std::size_t toolRounds;
    std::chrono::steady_clock::time_point deadline;
};

/// Per-turn admission for a host-owned agent loop. The host counts every model
/// attempt and each approved tool batch, and can reserve a final model attempt
/// after all tool rounds are used. Check stopStatus again before each effect.
/// Counters belong to the loop thread. The external cancellation predicate must
/// be thread-safe and may also be polled through cancellation() by workers.
class TurnBudget {
public:
    explicit TurnBudget(TurnLimits limits, std::function<bool()> cancelled = {});

    /// Reports cancellation or expiry without consuming capacity.
    Status stopStatus() const noexcept;

    /// Owns copies of the cancellation predicate and deadline, without retaining
    /// the TurnBudget. Suitable for Request::cancelled and cooperative tools.
    std::function<bool()> cancellation() const;

    /// Caps the provider timeout by the remaining wall time. Call after local
    /// preparation and before invoking the provider. A denied attempt uses no slot.
    Status startModelAttempt(std::chrono::milliseconds& timeout,
                             std::chrono::milliseconds minimumRemaining = std::chrono::milliseconds{1}) noexcept;

    /// Call only after host review and before dispatching a batch. A denial
    /// uses no slot. The host still controls authority, execution and receipts.
    Status startToolRound() noexcept;

    /// Reserve part of this turn for a synchronous delegated loop. The child
    /// inherits cancellation and cannot outlive either deadline. Slots are
    /// transferred immediately, even if the child uses fewer. Leave enough
    /// parent slots to finish its own response before requesting a delegation.
    Status reserveChild(TurnLimits limits, std::optional<TurnBudget>& child);

    /// Transfer a set of child reservations together before dispatching workers.
    /// Failure leaves the parent counters and output unchanged. The caller owns
    /// scheduling and hands each independent budget to one worker.
    Status reserveChildren(std::span<const TurnLimits> limits, std::vector<TurnBudget>& children);

    std::size_t modelAttempts() const noexcept { return modelAttempts_; }
    std::size_t remainingModelAttempts() const noexcept { return limits_.modelAttempts - modelAttempts_; }
    std::size_t toolRounds() const noexcept { return toolRounds_; }
    std::size_t remainingToolRounds() const noexcept { return limits_.toolRounds - toolRounds_; }

private:
    TurnLimits limits_;
    std::function<bool()> cancelled_;
    std::size_t modelAttempts_ = 0;
    std::size_t toolRounds_ = 0;
};

} // namespace ayt::inference
