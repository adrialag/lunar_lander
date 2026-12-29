#include <iostream>
#include <Eigen/Dense>
#include <time.h>

#include "../physics/environment.hpp"
#include "../physics/physics.hpp"
#include "../nn/sequential.hpp"

int main(){
    int N_TEST = 10000;
    rng.seed(time(NULL));
    std::cout << "Inizio test modello" << std::endl;
    std::cout << "Valutazione su " << N_TEST << " scenari casuali" << std::endl;

    variabili s;

    //uso configurazione e parametri standard della rete
    config cfg = {0.02, 2000, 25., 40., 12., 12., 3., 0.5, 3.5, 40, 8.1, 6.
    ,2., 1.5, 2.0, 0.25, 0.30};
    parametri p = {10., 1.5, 1.5, 5., 1.62, 1., 0.05};
    Sequential net;
    net.load_model("modello.txt");

    //variabili utili per i test
    int atterrati = 0;
    int usciti = 0;
    int crashati = 0;
    int timeouti = 0;
    
    //test effettivo su cento scenari casuali
    risultato_simulazione risu;
    for(int i=0; i<N_TEST; i++){
        s = random_stato(cfg);
        risu = episodio(s, cfg, p, net);
        if(risu.stato_finale == stato::atterrato){
            atterrati ++;
        }else if(risu.stato_finale == stato::crash){
            crashati ++;
        }else if(risu.stato_finale == stato::uscito){
            usciti ++;
        } else if(risu.stato_finale == stato::timeout){
            timeouti ++;
        }
    }
    double fraz_atterrati = static_cast<double>(atterrati) / N_TEST;
    double fraz_usciti = static_cast<double>(usciti) / N_TEST;
    double fraz_timeout = static_cast<double>(timeouti) / N_TEST;
    double fraz_crash = static_cast<double>(crashati) / N_TEST;
    //stampo i risultati ottenuti
    std::cout << "Frazione di lander atterrati: " << fraz_atterrati << std::endl;
    std::cout << "Frazione di lander usciti: " << fraz_usciti << std::endl;
    std::cout << "Frazione di lander timeout: " << fraz_timeout << std::endl;
    std::cout << "Frazione di lander crash: " << fraz_crash << std::endl;

    return 0;
}