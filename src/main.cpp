#include <iostream>
#include <memory>
#include <Eigen/Dense>
#include "../nn/sequential.hpp"

int main(){
    rng.seed(42);

    Sequential net;
    net.add(std::make_unique<dense_layer>(4,3));
    net.add(std::make_unique<tanh_layer>());
    net.add(std::make_unique<dense_layer>(2,4));
    net.add(std::make_unique<tanh_layer>());

    Eigen::MatrixXd x(3,1);
    x << 0.5, -1.2, 0.3;

    Eigen::MatrixXd y1 = net.forward(x);
    net.save_model("test_model.txt");

    Sequential net2;
    net2.load_model("test_model.txt");
    Eigen::MatrixXd y2 = net2.forward(x);

    std::cout << "y1:\n" << y1 << "\n";
    std::cout << "y2:\n" << y2 << "\n";
    std::cout << "max diff: " << (y1 - y2).cwiseAbs().maxCoeff() << "\n";
    
    return 0;
}