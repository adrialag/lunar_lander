#ifndef ACTIVATION_LAYER_HPP
#define ACTIVATION_LAYER_HPP

#include <iostream>
#include <Eigen/Dense>
#include "layer.hpp"

class activation_layer : public layer{
};

class tanh_layer : public activation_layer{
    public:
        Eigen::MatrixXd& forward(const Eigen::MatrixXd& input) override {
            outputs = input.array().tanh();
            return outputs;
        }
        std::string get_type() const override { return "tanh_layer";}
        void save_config(std::ostream& os) const override {os << "\n";}
}

#endif