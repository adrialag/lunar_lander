#ifndef GAUSSIAN_GEN_HPP
#define GAUSSIAN_GEN_HPP

#include "../math/rand_num_gen.hpp"
#include <cmath>

//devo implementare box-muller -> con 
inline double box_muller(double mu = 0.0, double sigma = 1.0){
    double primo_num = rng.ranf();
    if (primo_num < 1e-12) primo_num = 1e-12; //impedisco logaritmo di zero
    double secondo_num = rng.ranf();
    double z = std::sqrt(-2.0 * std::log(primo_num)) * std::cos(M_PI * 2.0 * secondo_num);
    return mu + sigma * z;
}
#endif