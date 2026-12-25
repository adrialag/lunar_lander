#ifndef SEQUENTIAL_HPP
#define SEQUENTIAL_HPP

#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "activation_layer.hpp"
#include "layer.hpp"
#include "parametric_layer.hpp"
#include <Eigen/Dense>

class Sequential : public Layer{
    protected:
        //vettore con tutti gli strati presenti nella rete
        std::vector<std::unique_ptr<Layer>> layers;
        //metodo che crea un layer restituendone il puntatore -> poi posso inserirlo nel mio vettore di layer
        Layer* create_layer(std::istream& is, std::string& type){
            if(type=="dense_layer"){
                return dense_layer::create_from_stream(is);
            }
            if(type=="tanh_layer"){
                return tanh_layer::create_from_stream(is);
            }
            std::cout << "[Sequential - create_layer] tipo non riconosciuto" << std::endl;
            return nullptr;
        }
    public:
        //costruttore di base
        Sequential() = default;
        //metodi per la pulizia
        void clear() { layers.clear(); }              
        size_t size() const { return layers.size(); }
        //necessario per salvare il modello dentro a un file   
        std::string get_type() const override { return "Sequential"; }   
        //metodo per aggiungere effettivamente i layer 
        void add(std::unique_ptr<Layer> layer) {
            if (layer == nullptr)
                throw std::invalid_argument("[Sequential - add] il layer da aggiungere e' nullo");
            layers.push_back(std::move(layer));
        }
        //il passo della sequential è di fornire l'output come input allo strato successivo
        Eigen::MatrixXd& forward(const Eigen::MatrixXd& input) override {
            if (layers.size() == 0)
                throw std::runtime_error("[Sequential] la rete non ha layer");
            const Eigen::MatrixXd* ingresso = &input;  
            Eigen::MatrixXd* uscita = nullptr;          
            for (auto& l : layers) {            
                uscita = &l->forward(*ingresso);
                ingresso = uscita;
            }
            return *uscita;
        }
        //Deve chiamare le funzioni di salvataggio di ogni strato del vettore Layer
        void save_model(const std::string& filename) const {
            //apro il file
            std::ofstream os(filename);
            if (!os.is_open())
                throw std::runtime_error("[Sequential - save_model] impossibile aprire '" + filename +
                    "'. Attenzione: il percorso e' relativo alla cartella da cui si lancia "
                    "l'eseguibile, non a quella del sorgente.");
            // Task 3, da completare: 17 cifre significative (Lezione 11); per ogni layer il
            // nome, dato da get_type, e un a capo, poi save_config e save_weights; alla fine
            // su std::cout "[Sequential] modello salvato in '", il nome del file, "'" e un a capo
            os.precision(17);
            for(const auto& l : layers){
                os << l->get_type() << "\n";
                l->save_config(os);
                l->save_weights(os);
            }
            // std::cout << "[Sequential] modello salvato in '" << filename << "'\n";
        }
        //Devo chiamare le funzione di creazione finchè leggo qualcosa nel file
        void load_model(const std::string& filename) {
            //apro il file da leggere
            std::ifstream is(filename);
            if (!is.is_open()){
                throw std::runtime_error("[Sequential - load_model] impossibile aprire '" + filename +
                    "'. Attenzione: il percorso e' relativo alla cartella da cui si lancia "
                    "l'eseguibile, non a quella del sorgente.");
            }
            //pulisco un eventuale modello precedente
            clear(); 
            std::string type;
            while (is >> type) {   //se ho un nome creo un layer sennò mi fermo
                std::unique_ptr<Layer> l(create_layer(is, type));
                if(!is){
                 throw std::runtime_error("errore anche qua");
                }
                l->load_weights(is);
                if(!is){
                 throw std::runtime_error("Configurazione illegibile");
                }
                 add(std::move(l));
            // Task 5, da completare (i messaggi delle eccezioni sono nella slide seguente):
            // 1. create_layer(is, type, "[load_model] " + filename): il risultato va subito
            //    in un std::unique_ptr<Layer<ntype>> l, con il costruttore da un puntatore;
            // 2. if (!is): configurazione illeggibile, lanciate un std::runtime_error;
            // 3. l->load_weights(is); if (!is): pesi illeggibili, lanciate un std::runtime_error;
            // 4. add(std::move(l)): la rete diventa proprietaria del layer.
            }
        if(!is.eof()){
            throw std::runtime_error("File corrotto");
        }
        // Task 5, da completare: if (!is.eof()), file corrotto: lanciate un std::runtime_error;
        // alla fine su std::cout "[Sequential] modello caricato da '", il nome del file e "'".
        }

        // per guardare dentro la rete senza prenderne i layer
        const std::vector<std::unique_ptr<Layer>>& get_layers() const { return layers; }
        // at(): un indice sbagliato lancia std::out_of_range (Lezione 18)
        Layer* get_layer(int i) const { return layers.at(i).get(); }
        //metodi per gestire il genoma
        //metodo per ottenere sotto forma di genoma il vettore completo con tutti i pesi e i bias
        std::vector<double> get_genoma() const override{
            std::vector<double> output;
            std::vector<double> output_strato;
            for(const auto& l : layers){
                output_strato = l->get_genoma();
                output.insert(output.end(), output_strato.begin(), output_strato.end());
            }
            return output;
        }
        //metodo per modificare il genoma di tutti gli strati
        void set_genoma(const std::vector<double>& genoma) override{
            int n = 0;
            int j;
            for(const auto& l : layers){
                j = l->num_par();
                l->set_genoma(std::vector<double>(genoma.begin() + n, genoma.begin() + n + j));
                n = n + j;
            }
        }

};

#endif