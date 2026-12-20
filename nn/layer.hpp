#ifndef LAYER_HPP
#define LAYER_HPP

#include <iostream>
#include <string>
#include <Eigen/Dense>

//costruisco la classe virtuale che gestisci tutti i layer
class Layer{
    protected:
        Eigen::MatrixXd outputs;
    public:
        //distruttore e forward
        virtual ~Layer() {}
        virtual Eigen::MatrixXd& forward(const Eigen::MatrixXd& input) = 0;
        //metodi per gestire salvataggio e caricamento della rete
        virtual std::string get_type() const = 0;
        virtual void save_config(std::ostream& os) const {}
        virtual void save_weights(std::ostream& os) const {}
        virtual void load_weights(std::istream& is) {}
};

#endif