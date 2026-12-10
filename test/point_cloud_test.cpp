/**
 * @file point_cloud_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Nearest-point search of tabulated point clouds, compiled with
 *        multiply-add contraction (as GPU kernels are) where the CPU fuses
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>
#include "tabulated.h"

TEST(PointCloudTest, FindTheirNearestPointsWithFusedMultiplyAdds) {
    // Against a brute-force search, ties by the lower index, for the nearest
    // point and inverse-distance weights of several
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::vector<double>> c(N_DIM);
    std::vector<double> v;
    for (int i = 0; i < 500; i++) {
        // Points on a coarse lattice repeat, so that ties occur
        for (uint32_t d = 0; d < N_DIM; d++) c[d].push_back(std::round(u(rng) * 12.0) / 12.0);
        v.push_back(u(rng));
    }
    tabulated::Data data;
    data.add_points(c, {v}, 1, "p");
    data.add_points(c, {v}, 5, "p");
    const auto h = data.host();
    for (int i = 0; i < 300; i++) {
        double q[3] = {0.0, 0.0, 0.0};
        for (uint32_t d = 0; d < N_DIM; d++) q[d] = i < 20 ? c[d][size_t(i)] : u(rng) * 1.2 - 0.1;
        std::vector<std::pair<double, size_t>> order;
        for (size_t p = 0; p < v.size(); p++) {
            double d2 = 0.0;
            for (uint32_t d = 0; d < N_DIM; d++) d2 += (q[d] - c[d][p]) * (q[d] - c[d][p]);
            order.emplace_back(d2, p);
        }
        std::sort(order.begin(), order.end());
        EXPECT_EQ(h(0, 0, q), v[order[0].second]);
        double expected = v[order[0].second];
        if (order[0].first > 0.0) {
            double sum = 0.0, weight = 0.0;
            for (size_t k = 0; k < 5; k++) {
                sum += v[order[k].second] / order[k].first;
                weight += 1.0 / order[k].first;
            }
            expected = sum / weight;
        }
        EXPECT_NEAR(h(1, 0, q), expected, 1e-14);
    }
}
