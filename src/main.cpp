#include <cmath>
#include <iostream>
#include <memory>
#include <vector>
#include <Eigen/Dense>
#include "../nn/sequential.hpp"

int main() {
    rng.seed(42);

    // 1. Costruzione rete: 3 -> 4 (dense+tanh) -> 2 (dense+tanh)
    //    Parametri attesi: (4*3 + 4) + (2*4 + 2) = 16 + 10 = 26
    Sequential net;
    net.add(std::make_unique<dense_layer>(4, 3));
    net.add(std::make_unique<tanh_layer>());
    net.add(std::make_unique<dense_layer>(2, 4));
    net.add(std::make_unique<tanh_layer>());

    Eigen::MatrixXd x(3, 1);
    x << 0.5, -1.2, 0.3;

    Eigen::MatrixXd y1 = net.forward(x);
    std::cout << "[Test 1] forward ok:\n" << y1 << "\n\n";

    // 2. Test save_model / load_model (pesi + bias)
    net.save_model("test_model.txt");
    Sequential net2;
    net2.load_model("test_model.txt");
    Eigen::MatrixXd y2 = net2.forward(x);
    double diff_save_load = (y1 - y2).cwiseAbs().maxCoeff();
    std::cout << "[Test 2] save/load max diff: " << diff_save_load
              << (diff_save_load == 0.0 ? " [PASS]\n" : " [FAIL]\n");

    // 3. Test lunghezza get_genoma()
    std::vector<double> g = net.get_genoma();
    int expected_params = (4 * 3 + 4) + (2 * 4 + 2);
    std::cout << "[Test 3] get_genoma size: " << g.size()
              << " (attesi " << expected_params << ")"
              << (static_cast<int>(g.size()) == expected_params ? " [PASS]\n" : " [FAIL]\n");

    // 4. Test copia rete tramite genoma: net -> g -> net3
    Sequential net3;
    net3.add(std::make_unique<dense_layer>(4, 3));
    net3.add(std::make_unique<tanh_layer>());
    net3.add(std::make_unique<dense_layer>(2, 4));
    net3.add(std::make_unique<tanh_layer>());

    Eigen::MatrixXd y3_before = net3.forward(x);
    net3.set_genoma(g);
    Eigen::MatrixXd y3_after = net3.forward(x);
    double diff_genome = (y1 - y3_after).cwiseAbs().maxCoeff();
    double diff_before = (y1 - y3_before).cwiseAbs().maxCoeff();
    std::cout << "[Test 4] set_genoma copy diff prima=" << diff_before
              << ", dopo=" << diff_genome
              << (diff_genome == 0.0 && diff_before > 0.0 ? " [PASS]\n" : " [FAIL]\n");

    // 5. Test mutazione + round-trip get_genoma(set_genoma(g_mod))
    std::vector<double> g_mod = g;
    for (size_t i = 0; i < g_mod.size(); ++i) {
        g_mod[i] = 0.05 * static_cast<double>(i) - 0.5;
    }
    net3.set_genoma(g_mod);
    std::vector<double> g_back = net3.get_genoma();
    double max_param_diff = 0.0;
    for (size_t i = 0; i < g_mod.size(); ++i) {
        max_param_diff = std::max(max_param_diff, std::abs(g_mod[i] - g_back[i]));
    }
    std::cout << "[Test 5] get/set round-trip max param diff: " << max_param_diff
              << (max_param_diff == 0.0 ? " [PASS]\n" : " [FAIL]\n");

    // 6. Test save/load con bias NON nulli (verifica che anche B sia salvato/letto bene)
    net3.save_model("test_model.txt");
    Sequential net4;
    net4.load_model("test_model.txt");
    double diff_bias_io = (net3.forward(x) - net4.forward(x)).cwiseAbs().maxCoeff();
    std::cout << "[Test 6] save/load con bias non nulli max diff: " << diff_bias_io
              << (diff_bias_io == 0.0 ? " [PASS]\n" : " [FAIL]\n");

    return 0;
}
