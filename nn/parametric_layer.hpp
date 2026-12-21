#ifndef PARAMETRIC_LAYER_HPP
#define PARAMETRIC_LAYER_HPP

#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include "layer.hpp"
#include "../math/rand_num_gen.hpp"

//creo la classe derivata a partire da quella astratta layer
class dense_layer : public Layer{
    //funzione che gestisce la creazione dei pesi -> deve restituire XE e distro uniforme
    double randfunc(){
        //inizio creando la deviazione standard
        double s = std::sqrt(6.0 / (Nnodes + Nin));
        return 2 * s * (rng.ranf()-0.5);
    }
    public:
        //variabili fondamentali pesi, Nodi in input, Numero nodi
        Eigen::MatrixXd Wt;
        Eigen::VectorXd B;
        int Nin, Nnodes;
        //costruttore a differenza MNIST diretto XE con uniforme
        dense_layer(int Nn, int Ni):Nin(Ni), Nnodes(Nn){
            Wt = Eigen::MatrixXd(Nn, Ni);
            B = Eigen::VectorXd::Zero(Nn);
            for(int i=0; i<Nn; i++){
                for(int j=0; j<Ni;j++){
                    Wt(i,j) = randfunc();
                }
            }
        }
        //metodo forward
        Eigen::MatrixXd& forward(const Eigen::MatrixXd& input) override {
        if (input.rows() != Nin)
            throw std::runtime_error("[dense_layer] l'ingresso ha "
                + std::to_string(input.rows()) + " righe, ne servono "
                + std::to_string(Nin));
        outputs = Wt * input + B;
        return outputs;
        }
        //modulo per scrivere il tipo 
        std::string get_type() const override { return "dense_layer"; }
        //metodo per salvare la configurazione
        void save_config(std::ostream& os) const override {
            //devo scrivere Nnodes e Nin
            os << Nnodes << " " << Nin << "\n";
        }
        //metodo per salvare tutti i pesi
        void save_weights(std::ostream& os) const override {
            for(int i=0; i<Nnodes; i++){
                for(int j=0; j<Nin; j++){
                    os << Wt(i, j) << "\n";
                }
            }
            for(int i=0; i<Nnodes; i++){
                os << B(i) << "\n";
            }
        }
        //metodo per caricare i pesi da un file
        void load_weights(std::istream& is) override {
            for(int i=0; i<Nnodes; i++){
                for(int j=0; j<Nin; j++){
                    is >> Wt(i, j);
                }
            }
            for(int i=0; i<Nnodes; i++){
                is >> B(i);
            }
        }
        static dense_layer* create_from_stream(std::istream& is) { 
            int Nnodes, Nin;
            is >> Nnodes;
            is >> Nin;
            dense_layer* output = new dense_layer(Nnodes, Nin);
            return output;
        }

        //metodi per gestire il genoma
        //restituisce il numero totale di parametri del denselayer
        int num_par() const override{
            return Nin * Nnodes + Nnodes;
        }
        //restituisce tuttto il genoma -> vettore con tutti i pesi e i bias
        std::vector<double> get_genoma() const override{
            std::vector<double> output;
            for(int i=0; i<Nnodes; i++){
                for(int j=0; j<Nin; j++){
                    output.push_back(Wt(i,j));
                }
            }
            for(int i=0; i<Nnodes; i++){
                output.push_back(B(i));
            }
            return output;
        }
        //carica il genoma aggiornato dall'evoluzione
        void set_genoma(const std::vector<double>& genoma) override{
            for(int i=0; i<Nnodes; i++){
                for(int j=0; j<Nin; j++){
                    Wt(i,j) = genoma[i*Nin + j];
                }
            }
            for(int i=0; i<Nnodes; i++){
                B(i) = genoma[Nnodes * Nin + i];
            }
        }


};

#endif