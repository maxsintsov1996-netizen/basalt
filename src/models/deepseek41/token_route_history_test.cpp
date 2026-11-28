#include "models/deepseek41/token_route_history.hpp"

#include <cstdio>

using basalt::models::deepseek41::TokenRouteHistory;

int main() {
    TokenRouteHistory history(2, 12, 3);
    const int32_t tokens[] = {10, 11, 10};
    const int32_t first[] = {9, 8, 7, 2, 3, 4, 5, 2, 6};
    const int32_t second[] = {9, 8, 7, 2, 4, 3, 5, 6, 2};
    const int32_t other[] = {10, 5, 6, 10, 1, 7, 10, 9, 11};
    const auto eligible = [](int) { return true; };
    for (const auto* rows : {first, second}) {
        history.begin(tokens, 3);
        if (history.choose(0, eligible) != -1) return 1;   // duplicate token in one window is just one observation
        history.observe(0, rows);
        history.observe(1, other);
    }
    history.begin(tokens, 3);
    if (history.choose(0, eligible) != 2 || history.choose(1, eligible) != 10) return 2;
    // Among the two votes from token 10, prefer its rank-zero expert to its rank-one expert.
    if (history.choose(0, [](int e) { return e != 2; }) != 5) return 3;
    const int32_t single[] = {10};
    history.begin(single, 1);
    if (history.choose(0, [](int e) { return e == 9; }) != -1) return 4;   // last row of a repeated token
    // Tied votes and summed rank on two distinct tokens: lower expert id first.
    const int32_t distinct[] = {21, 22};
    const int32_t tied[] = {4, 2, 3, 2, 4, 6};
    for (int i = 0; i < 2; ++i) {
        history.begin(distinct, 2);
        history.observe(0, tied);
        history.observe(1, tied);
    }
    history.begin(distinct, 2);
    if (history.choose(0, eligible) != 2) return 5;
    history.clear();
    if (history.choose(0, eligible) != -1) return 6;
    std::puts("token_route_history_test: ok");
    return 0;
}
