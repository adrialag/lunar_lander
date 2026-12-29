#ifndef ENVIRONMENT_HPP
#define ENVIRONMENT_HPP

#include <Eigen/Dense>
#include <cmath>
#include "../physics/physics.hpp"
#include "../nn/sequential.hpp"
//qua le funzioni che creano collegano la rete alla fisica del lander

//configurazioni generali della fisica del sistema
struct config {
    //specifiche della rete neurale
    double dt;
    int max_steps;
    //specifiche del lander
    double x_max;
    double y_max;
    double vx_max;
    double vy_max;
    double angolare_max;
    double inclinazione_critica;
    double l_pad;
    double F_inf_max;
    double F_lat_max;
    double vel_critica;
    double ang_critica;
    // valori che poi verrano usati nella funzione di fitness
    double vx_max_land;
    double vy_max_land;
    double phi_max_land;
    double theta_max_land;
};

//funzione per generare uno stato casuale di partenza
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
//enum class e struct serviranno per avere informazione su come è finito il lander
enum class stato {in_corso, atterrato, crash, uscito, timeout};
struct risultato_simulazione{
    double fitness;
    stato stato_finale;
    int steps;
    variabili ultimo_stato;
};

//trasforma lo stato del lander in un vettore per MLP circa normalizzato [-1,1]
inline Eigen::VectorXd stato_input(const variabili& s, const config& cfg){
    Eigen::VectorXd output = Eigen::VectorXd::Zero(10);
    output(0) = s.x / cfg.x_max;
    output(1) = s.y / cfg.y_max;
    output(2) = s.vx / cfg.vx_max;
    output(3) = s.vy / cfg.vy_max;
    output(4) = std::sin(s.phi);
    output(5) = std::cos(s.phi);
    output(6) = s.omega / cfg.angolare_max;
    output(7) = std::sin(s.theta);
    output(8) = std::cos(s.theta);
    output(9) = s.theta_punto / cfg.angolare_max;
    return output;
}

//trasforma l'output del MLP in delle forze
inline forze output_forze(const Eigen::VectorXd& output, const config& cfg){
    forze ris;
    ris.forza_inf = 0.5 * (output(0) + 1.0) * cfg.F_inf_max;
    ris.forza_lat = output(1) * cfg.F_lat_max;
    return ris; 
}
//controllo quando il lander ha terminato la sua esistenze
inline stato check(const variabili& s, const parametri& p, const config& cfg, int step){
    if (!std::isfinite(s.x) || !std::isfinite(s.y) ||
    !std::isfinite(s.vx) || !std::isfinite(s.vy) ||
    !std::isfinite(s.phi) || !std::isfinite(s.omega) ||
    !std::isfinite(s.theta) || !std::isfinite(s.theta_punto)) {
    return stato::crash;
    }
    double x_pendolo = s.x + p.L * std::sin(s.theta);
    double y_pendolo = s.y - p.L * std::cos(s.theta);
    if(y_pendolo < 0 && std::abs(s.vx) < cfg.vx_max_land && std::abs(s.vy) < cfg.vy_max_land
    && std::abs(x_pendolo) < cfg.l_pad && std::abs(s.phi) < cfg.phi_max_land
    && std::abs(s.theta) < cfg.theta_max_land && std::abs(s.theta_punto) < cfg.angolare_max
    && std::abs(s.omega) < cfg.angolare_max){
        return stato::atterrato;
    }
    if(y_pendolo < 0 || s.y < 0){
        return stato::crash;
    }
    if(std::abs(s.x) > cfg.x_max || std::abs(s.y) > cfg.y_max){
        return stato::uscito;
    }
    if(step > cfg.max_steps){
        return stato::timeout;
    }
    return stato::in_corso;
}
//funzione cardine di tutto la rete neurale la funzione fitness
inline double fitness(const variabili& s, stato e, double fit, const config& cfg){
    if(std::abs(s.theta) > cfg.inclinazione_critica){
        fit -= std::abs(s.theta) * 2 / cfg.inclinazione_critica;
    }
    if(std::abs(s.phi) > cfg.inclinazione_critica){
        fit -= std::abs(s.phi) * 2 / cfg.inclinazione_critica;
    }
    if(std::abs(s.vx) > cfg.vel_critica){
        fit -= std::abs(s.vx) * 2 / cfg.vel_critica;
    }
    if(std::abs(s.vy) > cfg.vel_critica){
        fit -= std::abs(s.vy) * 2 / cfg.vel_critica;
    }
    if(std::abs(s.omega) > cfg.ang_critica){
        fit -= std::abs(s.omega) * 2 / cfg.ang_critica;
    }
    if(std::abs(s.theta_punto) > cfg.ang_critica){
        fit -= std::abs(s.theta_punto) * 2 / cfg.ang_critica;
    }
    // vicinanza al pad (0, 0) e velocità d'impatto basse
    fit -= 4.0 * (std::abs(s.x) / cfg.x_max);
    fit -= 3.0 * (std::abs(s.y) / cfg.y_max);
    fit -= 3.0 * (std::abs(s.vx) / cfg.vx_max);
    fit -= 4.0 * (std::abs(s.vy) / cfg.vy_max);
    fit -= 2.0 * std::abs(s.phi);
    fit -= 2.0 * std::abs(s.theta);
    return fit;
}
//funzione che va effettivamente a simulare 
inline risultato_simulazione episodio(const variabili& s, const config& cfg, const parametri& p, Sequential& net){
    variabili stato_simulazione = s;
    stato iniziale = stato::in_corso;
    double fit = 0.0;
    int step = 0;
    while(iniziale == stato::in_corso){
        Eigen::VectorXd in = stato_input(stato_simulazione, cfg);
        Eigen::VectorXd output = net.forward(in);
        forze f = output_forze(output, cfg);
        stato_simulazione = RK4(stato_simulazione, f, p, cfg.dt);
        step += 1;
        iniziale = check(stato_simulazione, p, cfg, step);
        fit = fitness(stato_simulazione, iniziale, fit, cfg);
    }
    fit = fit / step;
    if (iniziale == stato::atterrato) fit += 100.0;
    if (iniziale == stato::crash || iniziale == stato::uscito) fit -= 50.0;
    if (iniziale == stato::timeout) fit -= 50.0;
    return {fit, iniziale, step, stato_simulazione};
}



#endif