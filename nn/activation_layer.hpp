#ifndef ACTIVATION_LAYER_HPP
#define ACTIVATION_LAYER_HPP

#include <iostream>
#include <Eigen/Dense>
#include "layer.hpp"

class activation_layer : public Layer{
};

class tanh_layer : public activation_layer{
    public:
        //metodo per il forward -> semplicemente calcolo la tangente iperbolica
        Eigen::MatrixXd& forward(const Eigen::MatrixXd& input) override {
            outputs = input.array().tanh();
            return outputs;
        }
        //metodi per interagire con i file
        std::string get_type() const override { return "tanh_layer";}
        void save_config(std::ostream& os) const override {os << "\n";}
        //metodo per creare il layer
        static tanh_layer* create_from_stream(std::istream& is){
            tanh_layer* strato = new tanh_layer();
            return strato;
        }
};

#endif