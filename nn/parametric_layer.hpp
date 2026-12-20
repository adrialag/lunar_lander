#ifndef PARAMETRIC_LAYER_HPP
#define PARAMETRIC_LAYER_HPP

#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include "layer.hpp"
#include "randnumgen.hpp"

//creo la classe derivata a partire da quella astratta layer
class dense_layer : public layer{
    //funzione che gestisce la creazione dei pesi 
    public:
        //variabili fondamentali pesi, Nodi in input, Numero nodi
        Eigen::MatrixXd Wt;
        int Nin; Nnodes;
        //costruttore a differenza MNIST diretto XE con uniforme
        dense_layer(int Nn, int Ni):Nin(Ni), Nnodes(Nn){
            Wt = Eigen::MatrixXd(Nn, Ni);
            for(int i=0; i<Nn; i++){
                for(int j=0; j<Ni;j++){
                    Wt(i,j) = randfunc();
                }
            }
        }
        //gli altri metodi per ora li lascio vuoti
        std::string get_type() const override {return "";}
        void save_config(std::ostream& os) const override {}
        void save_weights(std::ostream& os) const override {}
        void load_weights(std::istream& is) const override {}
}

