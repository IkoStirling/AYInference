#include <AYInference/TurnBudget.h>
#include <AYTestFixtures.h>
#include <atomic>

using namespace ayt::inference;
using namespace std::chrono_literals;

TEST_SUITE(AgentTurnBudget)

TEST_CASE(model_and_tool_slots_are_independent_and_leave_room_for_a_final_answer) {
    TurnBudget budget({3, 1, std::chrono::steady_clock::now() + 1h});
    auto modelTimeout = 1000ms;
    CHECK(budget.startModelAttempt(modelTimeout) == Status::Ok);
    CHECK(budget.startToolRound() == Status::Ok);
    CHECK(budget.startToolRound() == Status::Limit);
    CHECK(budget.remainingToolRounds() == 0);
    CHECK(budget.toolRounds() == 1);

    // A repair uses another model attempt even though it executes no batch.
    CHECK(budget.startModelAttempt(modelTimeout) == Status::Ok);
    CHECK(budget.startModelAttempt(modelTimeout) == Status::Ok);
    CHECK(budget.startModelAttempt(modelTimeout) == Status::Limit);
    CHECK(budget.modelAttempts() == 3);
    CHECK(budget.remainingModelAttempts() == 0);
    CHECK(modelTimeout == 1s);
}

TEST_CASE(cancellation_blocks_effects_and_predicate_outlives_budget) {
    std::atomic<bool> cancelled = false;
    std::function<bool()> poll;
    {
        TurnBudget budget({3, 2, std::chrono::steady_clock::now() + 1h}, [&] { return cancelled.load(); });
        poll = budget.cancellation();
        CHECK(!poll());
        CHECK(budget.startToolRound() == Status::Ok);
        cancelled = true;
        CHECK(budget.stopStatus() == Status::Cancelled);
        CHECK(budget.startToolRound() == Status::Cancelled);
        auto timeout = 1000ms;
        CHECK(budget.startModelAttempt(timeout) == Status::Cancelled);
        CHECK(budget.remainingToolRounds() == 1);
        CHECK(budget.modelAttempts() == 0);
    }
    CHECK(poll());
}

TEST_CASE(deadline_caps_model_timeout_and_expiry_cannot_consume_slots) {
    TurnBudget expired({1, 1, std::chrono::steady_clock::now() - 1ms});
    auto timeout = 3600000ms;
    CHECK(expired.startModelAttempt(timeout) == Status::Timeout);
    CHECK(expired.startToolRound() == Status::Timeout);
    CHECK(expired.cancellation()());
    CHECK(expired.remainingModelAttempts() == 1);
    CHECK(expired.remainingToolRounds() == 1);

    TurnBudget budget({1, 1, std::chrono::steady_clock::now() + 30s});
    CHECK(budget.startModelAttempt(timeout, 60s) == Status::Timeout);
    CHECK(budget.startModelAttempt(timeout, 0ms) == Status::Invalid);
    CHECK(timeout == 1h);
    CHECK(budget.startModelAttempt(timeout) == Status::Ok);
    CHECK(timeout > 0ms);
    CHECK(timeout <= 30s);
}

TEST_CASE(a_throwing_cancellation_predicate_fails_closed) {
    TurnBudget budget({1, 1, std::chrono::steady_clock::now() + 1h}, []() -> bool { throw 0; });
    CHECK(budget.stopStatus() == Status::Cancelled);
    CHECK(budget.cancellation()());
}

TEST_SUITE_END
