#include <iostream>
#include <memory>
#include <vector>
#include <algorithm>
#include <fstream>
#include <Eigen/Dense>
#include "../physics/environment.hpp"
#include "../nn/sequential.hpp"
#include "../nn/parametric_layer.hpp"
#include "../nn/activation_layer.hpp"
#include "../math/rand_num_gen.hpp"
#include "../physics/physics.hpp"
#include "../math/gaussian_gen.hpp"

//struct che considera tutti gli agenti
struct agente{
    Sequential rete;
    double fitness = -1e9;
    stato esito = stato::in_corso;
};
//funzione che crea la rete -> andranno create centinaia di reti da mettere negli agenti
Sequential crea_rete(){
    Sequential rete;
    rete.add(std::make_unique<dense_layer>(12, 10));
    rete.add(std::make_unique<tanh_layer>());
    rete.add(std::make_unique<dense_layer>(2,12));
    rete.add(std::make_unique<tanh_layer>());
    return rete;
}
//funzione per creare uno stato random di input
variabili random_stato(config& cfg){
    variabili s = {
        rng.ranf()*16.0 - 8.0,
        rng.ranf()*15 + 15,
        rng.ranf()*3 - 1.5,
        rng.ranf()*2 - 1.,
        rng.ranf()*0.4 - 0.2,
        rng.ranf()*0.2 - 0.1,
        rng.ranf()*0.4 - 0.2,
        rng.ranf()*0.2 - 0.1
    };
    return s;
}
//creo le due funzioni indicate a effettuare le mutazioni
//mutazione gaussiana
std::vector<double> genoma_gaussiano(const std::vector<double>& genoma, const double sigma){
    std::vector<double> output;
    for(const double& gene : genoma){
        output.push_back(gene + sigma*box_muller());
    }
    return output;
}
//mutazione di tipo crossover con due genitori
std::vector<double> genoma_genitori(const std::vector<double>& genoma1, const std::vector<double> genoma2, const double sigma){
    std::vector<double> output;
    double p = 0.0;
    int size = genoma1.size();
    for(int k=0; k<size; k++){
        p = rng.ranf();
        output.push_back(p * genoma1[k] + (1.0 - p) * genoma2[k] + 0.5 * sigma * box_muller());
    }
    return output;
}




int main(){
    const int num_age = 100;
    const int num_gen = 600;
    const int num_sce = 8;
    //parametri di uso della rete
    config cfg = {0.02, 1000, 25., 40., 12., 12., 3., 0.5, 3.5, 40, 8.1, 6.
    ,2., 1.5, 2.0, 0.25, 0.30};
    parametri p = {10., 1.5, 1.5, 5., 1.62, 1., 0.05}; 
    std::vector<agente> lista_agenti(num_age);
    //per ogni agente devo inizializzare la lista
    std::ifstream file("modello.txt");
    if(!file.is_open() || file.peek() == std::ifstream::traits_type::eof()){
        for (int i=0; i<num_age; i++){
            lista_agenti[i].rete = crea_rete();
        }
    } else{
        file.close();
        lista_agenti[0].rete.load_model("modello.txt");
        for(int i=1; i<num_age; i++){
            lista_agenti[i].rete = crea_rete();
            lista_agenti[i].rete.set_genoma(genoma_gaussiano(lista_agenti[0].rete.get_genoma(), 0.15));
        }
    }
    //ora devo fare un ciclo for sul numero di scenari in cui testarli
    for(int i=0; i<num_gen; i++){
        //inizializzo un vettore che sarà l'input di tutti gli agenti -> per tutti la stessa valutazione
        //ora mando in pasto alle gernerazioni
        for(int azzero = 0; azzero<num_age; azzero++){
            lista_agenti[azzero].fitness = 0.0;
        }
        for(int scenario = 0; scenario<num_sce; scenario++){
            variabili s = random_stato(cfg);
            for(int j=0; j<num_age; j++){
                risultato_simulazione sim = episodio(s, cfg, p, lista_agenti[j].rete);
                lista_agenti[j].fitness += sim.fitness;
                lista_agenti[j].esito = sim.stato_finale;
            }
        }
        //ora faccio il sort necessario per salvare i migliori agenti
        std::sort(lista_agenti.begin(), lista_agenti.end(), [](const agente& a, const agente& b){
            return a.fitness > b.fitness;
        });
        //stampo come metrica la fitness media della popolazione
        double fit_media = 0.0;
        int atterrati = 0;
        for(int j=0; j<num_age; j++){
            fit_media += lista_agenti[j].fitness;
            if(lista_agenti[j].esito == stato::atterrato){
                atterrati ++;
            }
        }
        fit_media = fit_media / (num_age * 5);
        std::cout << "Fitness media: " << fit_media << ", Atterrati: " << atterrati << std::endl;
        // i primi dieci non li tocco
        double sigma = 0.15 * (1.0 -0.8 * i / num_gen);
        // 45 aggiustandoli con mutazione genetica
        for(int j=10; j<55; j++){
            std::vector<double> genoma = lista_agenti[static_cast<int>(rng.ranf()*20)].rete.get_genoma();
            lista_agenti[j].rete.set_genoma(genoma_gaussiano(genoma, sigma)); 
        }
        //45 facendo crossover con i genitori
        for(int j=55; j<100; j++){
            std::vector<double> genoma1 = lista_agenti[static_cast<int>(rng.ranf()*20)].rete.get_genoma();
            std::vector<double> genoma2 = lista_agenti[static_cast<int>(rng.ranf()*20)].rete.get_genoma();
            lista_agenti[j].rete.set_genoma(genoma_genitori(genoma1, genoma2, sigma));
        }
        std::string nome_file = "modello.txt";
        lista_agenti[0].rete.save_model(nome_file);
    }
    return 0;
}
