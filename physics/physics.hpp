#ifndef PHYSICS_HPP
#define PHYSICS_HPP

#include <Eigen/Dense>
#include <cmath>
#include "../nn/sequential.hpp"
//si creano tre struct

//struct params -> costanti del sistema
struct parametri{
    double M; //massa lander
    double m; //masssa pendolo
    double L; //lunghezza pendolo
    double I; //momento d'inerzia
    double g; //accelerazione di gravità
    double h; //metà altezza del lander
    double damp = 0.01; //smorzamento del pendolo
};
//struct state -> variabili dinamiche
struct variabili{
    double x;
    double y;
    double vx;
    double vy;
    double phi; //inclinazione del lander
    double omega; //velocità angolare lander
    double theta; //inclinazione pendolo
    double theta_punto; //velocità angolare pendolo
};
//struct action -> action
struct forze{
    double forza_inf;
    double forza_lat;
};
//funzione per creare la rete
Sequential crea_rete(){
    Sequential rete;
    rete.add(std::make_unique<dense_layer>(12, 10));
    rete.add(std::make_unique<tanh_layer>());
    rete.add(std::make_unique<dense_layer>(2,12));
    rete.add(std::make_unique<tanh_layer>());
    return rete;
}

//funzione che gestisce effettivamente il passaggio temporale 
inline variabili derivate(const variabili& a, const forze& f, const parametri& p){
    variabili derivate;
    //alcune derivate sono banali già le conosciamo
    derivate.x = a.vx;
    derivate.y = a.vy;
    derivate.phi = a.omega;
    derivate.theta = a.theta_punto;
    //derivata per omega disaccoppiata ->semplicemente il momento
    derivate.omega = -(p.h * f.forza_lat) / p.I;
    //per le altre 3 derivate invece bisogna risolvere equazioni accoppiate
    //scrivo il sistema lineare attraverso le matrici
    //dichiaro direttamente dimensione 3 per risparmiare memoria nell'heap
    Eigen::Matrix3d mat;
    mat << p.M + p.m, 0.0, p.m * p.L * std::cos(a.theta),
        0.0, p.M + p.m, p.m * p.L * std::sin(a.theta),
        p.m * p.L * std::cos(a.theta), p.m * p.L * std::sin(a.theta), p.m * p.L * p.L;
    Eigen::Vector3d vec;
    vec << -f.forza_inf * std::sin(a.phi) + f.forza_lat * std::cos(a.phi) 
        + p.m * p.L * a.theta_punto * a.theta_punto * std::sin(a.theta),
        f.forza_inf * std::cos(a.phi) + f.forza_lat * std::sin(a.phi)
        - (p.M + p.m) * p.g - p.m * p.L * a.theta_punto * a.theta_punto * std::cos(a.theta),
        -p.m * p.g * p.L * std::sin(a.theta) - p.damp * a.theta_punto;
    //ora risolvo numericamente il sistema
    Eigen::Vector3d ris = mat.ldlt().solve(vec);
    derivate.vx = ris(0);
    derivate.vy = ris(1);
    derivate.theta_punto = ris(2);
    //restituisco la struct creata
    return derivate;
}

//funzione di aggiornamento dei valori
inline variabili aggiornamento(const variabili& s, const variabili& k, double dt){
    variabili new_s;
    //aggiorno tutte le variabili presenti nella struct
    new_s.x = s.x + dt * k.x;
    new_s.y = s.y + dt * k.y;
    new_s.vx = s.vx + dt * k.vx;
    new_s.vy = s.vy + dt * k.vy;
    new_s.phi = s.phi + dt * k.phi;
    new_s.omega = s.omega + dt * k.omega;
    new_s.theta = s.theta + dt * k.theta;
    new_s.theta_punto = s.theta_punto + dt * k.theta_punto;
    return new_s;
}

//funzione che va effettivamente a calcolare RK4
inline variabili RK4(const variabili& s, const forze& f, const parametri& p, double dt){
    variabili k1 = derivate(s, f, p);
    variabili k2 = derivate(aggiornamento(s, k1, 0.5*dt), f, p);
    variabili k3 = derivate(aggiornamento(s, k2, 0.5*dt), f, p);
    variabili k4 = derivate(aggiornamento(s, k3, dt), f, p);

    variabili nuovo;
    nuovo.x = s.x + (dt / 6.0) * (k1.x + 2 * k2.x + 2 * k3.x + k4.x);
    nuovo.y = s.y + (dt / 6.0) * (k1.y + 2 * k2.y + 2 * k3.y + k4.y);
    nuovo.vx = s.vx + (dt / 6.0) * (k1.vx + 2 * k2.vx + 2 * k3.vx + k4.vx);
    nuovo.vy = s.vy + (dt / 6.0) * (k1.vy + 2 * k2.vy + 2 * k3.vy + k4.vy);
    nuovo.phi = s.phi + (dt / 6.0) * (k1.phi + 2 * k2.phi + 2 * k3.phi + k4.phi);
    nuovo.omega = s.omega + (dt / 6.0) * (k1.omega + 2 * k2.omega + 2 * k3.omega + k4.omega);
    nuovo.theta = s.theta + (dt / 6.0) * (k1.theta + 2 * k2.theta + 2 * k3.theta + k4.theta);
    nuovo.theta_punto = s.theta_punto + (dt / 6.0) * (k1.theta_punto + 2 * k2.theta_punto + 2 * k3.theta_punto + k4.theta_punto);
    return nuovo;
}
#endif

