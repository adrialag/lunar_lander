#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "../nn/sequential.hpp"
#include "../physics/environment.hpp"

std::string stato_to_string(stato s) {
    switch (s) {
        case stato::in_corso:  return "in_corso";
        case stato::atterrato: return "atterrato";
        case stato::crash:     return "crash";
        case stato::uscito:    return "uscito";
        case stato::timeout:   return "timeout";
    }
    return "sconosciuto";
}

// Costruisce una rete 10 -> 2 (dense + tanh) con pesi nulli e bias fissati,
// così l'output è esattamente (tanh(b0), tanh(b1)) indipendentemente dallo stato.
Sequential crea_rete_costante(double b0, double b1) {
    Sequential net;
    auto layer = std::make_unique<dense_layer>(2, 10);
    layer->Wt.setZero();
    layer->B << b0, b1;
    net.add(std::move(layer));
    net.add(std::make_unique<tanh_layer>());
    return net;
}

int main() {
    std::cout << std::fixed << std::setprecision(4);

    parametri p{};
    p.M = 10.0;
    p.m = 2.0;
    p.L = 1.5;
    p.I = 5.0;
    p.g = 1.62;
    p.h = 1.0;
    p.damp = 0.01;

    config cfg{};
    cfg.dt = 0.02;
    cfg.max_steps = 500;
    cfg.x_max = 20.0;
    cfg.y_max = 40.0;
    cfg.vx_max = 12.0;
    cfg.vy_max = 12.0;
    cfg.angolare_max = 3.0;
    cfg.inclinazione_critica = 0.5;
    cfg.l_pad = 3.0;
    cfg.F_inf_max = 2.5 * (p.M + p.m) * p.g; // ~48.6 N
    cfg.F_lat_max = 0.5 * (p.M + p.m) * p.g; // ~9.72 N
    cfg.vel_critica = 6.0;
    cfg.ang_critica = 2.0;
    cfg.vx_max_land = 1.5;
    cfg.vy_max_land = 2.0;
    cfg.phi_max_land = 0.25;
    cfg.theta_max_land = 0.3;

    bool tutto_ok = true;

    // -------------------------------------------------------------------------
    // TEST 1: stato_input (dimensioni, normalizzazione e sin/cos)
    // -------------------------------------------------------------------------
    {
        variabili s{10.0, 20.0, -6.0, 3.0, 0.5, 1.5, -0.8, -0.6};
        Eigen::VectorXd in = stato_input(s, cfg);

        bool ok = (in.size() == 10) &&
                  std::abs(in(0) - 0.5) < 1e-12 &&
                  std::abs(in(1) - 0.5) < 1e-12 &&
                  std::abs(in(2) - (-0.5)) < 1e-12 &&
                  std::abs(in(3) - 0.25) < 1e-12 &&
                  std::abs(in(4) - std::sin(0.5)) < 1e-12 &&
                  std::abs(in(5) - std::cos(0.5)) < 1e-12 &&
                  std::abs(in(6) - 0.5) < 1e-12 &&
                  std::abs(in(7) - std::sin(-0.8)) < 1e-12 &&
                  std::abs(in(8) - std::cos(-0.8)) < 1e-12 &&
                  std::abs(in(9) - (-0.2)) < 1e-12;
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 1 - stato_input] " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // -------------------------------------------------------------------------
    // TEST 2: output_forze (estremi [-1,-1], [0,0], [+1,+1])
    // -------------------------------------------------------------------------
    {
        Eigen::VectorXd out_min(2); out_min << -1.0, -1.0;
        Eigen::VectorXd out_mid(2); out_mid <<  0.0,  0.0;
        Eigen::VectorXd out_max(2); out_max <<  1.0,  1.0;

        forze f_min = output_forze(out_min, cfg);
        forze f_mid = output_forze(out_mid, cfg);
        forze f_max = output_forze(out_max, cfg);

        bool ok = std::abs(f_min.forza_inf - 0.0) < 1e-12 &&
                  std::abs(f_min.forza_lat - (-cfg.F_lat_max)) < 1e-12 &&
                  std::abs(f_mid.forza_inf - 0.5 * cfg.F_inf_max) < 1e-12 &&
                  std::abs(f_mid.forza_lat - 0.0) < 1e-12 &&
                  std::abs(f_max.forza_inf - cfg.F_inf_max) < 1e-12 &&
                  std::abs(f_max.forza_lat - cfg.F_lat_max) < 1e-12;
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 2 - output_forze] " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // -------------------------------------------------------------------------
    // TEST 3: check (in_corso, NaN, atterrato, crash veloce, crash fuori pad, uscito, timeout)
    // -------------------------------------------------------------------------
    {
        variabili s_volo{0.0, 15.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0};
        variabili s_nan = s_volo;
        s_nan.x = std::numeric_limits<double>::quiet_NaN();

        variabili s_land{0.5, 1.4, 0.2, -0.5, 0.05, 0.1, 0.05, 0.1};         // y_pendolo = -0.1 < 0, morbido nel pad
        variabili s_crash_vel{0.5, 1.4, 0.2, -5.0, 0.05, 0.1, 0.05, 0.1};   // troppo veloce
        variabili s_crash_pad{8.0, 1.4, 0.2, -0.5, 0.05, 0.1, 0.05, 0.1};   // fuori pad
        variabili s_uscito{25.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};       // |x| > x_max

        bool ok = (check(s_volo, p, cfg, 10) == stato::in_corso) &&
                  (check(s_nan, p, cfg, 10) == stato::crash) &&
                  (check(s_land, p, cfg, 10) == stato::atterrato) &&
                  (check(s_crash_vel, p, cfg, 10) == stato::crash) &&
                  (check(s_crash_pad, p, cfg, 10) == stato::crash) &&
                  (check(s_uscito, p, cfg, 10) == stato::uscito) &&
                  (check(s_volo, p, cfg, cfg.max_steps + 1) == stato::timeout);
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 3 - check tutti gli stati] " << (ok ? "PASS" : "FAIL") << "\n";
    }

    // -------------------------------------------------------------------------
    // TEST 4: fitness (simmetria rispetto ai segni + monotonicita')
    // -------------------------------------------------------------------------
    {
        variabili s_buono{0.2, 2.0, 0.1, -0.2, 0.05, 0.05, 0.05, 0.05};
        variabili s_brutto{15.0, 30.0, 8.0, -9.0, 1.2, 2.5, 1.1, 2.5};
        variabili s_simm_pos{5.0, 10.0, 3.0, 4.0, 0.6, 1.0, 0.7, 1.2};
        variabili s_simm_neg{-5.0, 10.0, -3.0, -4.0, -0.6, -1.0, -0.7, -1.2};

        double f_buono = fitness(s_buono, stato::in_corso, 0.0, cfg);
        double f_brutto = fitness(s_brutto, stato::in_corso, 0.0, cfg);
        double f_pos = fitness(s_simm_pos, stato::in_corso, 0.0, cfg);
        double f_neg = fitness(s_simm_neg, stato::in_corso, 0.0, cfg);

        bool ok = (f_buono > f_brutto) && (std::abs(f_pos - f_neg) < 1e-12);
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 4 - fitness simmetria e monotonicita'] " << (ok ? "PASS" : "FAIL")
                  << " (buono=" << f_buono << ", brutto=" << f_brutto << ")\n";
    }

    // -------------------------------------------------------------------------
    // TEST 5: episodio caduta libera (motori spenti -> crash)
    // -------------------------------------------------------------------------
    risultato_simulazione res_crash{};
    {
        Sequential net_off = crea_rete_costante(-20.0, 0.0); // tanh(-20) = -1 -> F_inf = 0
        variabili s0{0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        res_crash = episodio(s0, cfg, p, net_off);

        bool ok = (res_crash.stato_finale == stato::crash) &&
                  (res_crash.steps > 10) &&
                  (res_crash.ultimo_stato.vy < -2.0) &&
                  std::isfinite(res_crash.fitness);
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 5 - episodio motori spenti -> crash] " << (ok ? "PASS" : "FAIL")
                  << " (esito=" << stato_to_string(res_crash.stato_finale)
                  << ", steps=" << res_crash.steps
                  << ", vy=" << res_crash.ultimo_stato.vy
                  << ", fit=" << res_crash.fitness << ")\n";
    }

    // -------------------------------------------------------------------------
    // TEST 6: episodio hovering perfetto (F_inf = (M+m)*g -> timeout)
    // -------------------------------------------------------------------------
    risultato_simulazione res_timeout{};
    {
        // 0.5 * (tanh(b0) + 1) * F_inf_max = (M+m)*g  =>  tanh(b0) = 2*(M+m)*g/F_inf_max - 1
        double target_tanh = 2.0 * ((p.M + p.m) * p.g) / cfg.F_inf_max - 1.0;
        double b0 = std::atanh(target_tanh);
        Sequential net_hover = crea_rete_costante(b0, 0.0);

        variabili s0{0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        res_timeout = episodio(s0, cfg, p, net_hover);

        bool ok = (res_timeout.stato_finale == stato::timeout) &&
                  (std::abs(res_timeout.ultimo_stato.y - 15.0) < 1e-4) &&
                  std::isfinite(res_timeout.fitness);
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 6 - episodio hovering -> timeout] " << (ok ? "PASS" : "FAIL")
                  << " (esito=" << stato_to_string(res_timeout.stato_finale)
                  << ", steps=" << res_timeout.steps
                  << ", y=" << res_timeout.ultimo_stato.y
                  << ", fit=" << res_timeout.fitness << ")\n";
    }

    // -------------------------------------------------------------------------
    // TEST 7: episodio atterraggio morbido + ordinamento fitness + determinismo
    // -------------------------------------------------------------------------
    {
        double target_tanh = 2.0 * ((p.M + p.m) * p.g) / cfg.F_inf_max - 1.0;
        double b0 = std::atanh(target_tanh);
        Sequential net_hover = crea_rete_costante(b0, 0.0);

        // Parte appena sopra il suolo (y = L + 0.2) con velocita' di discesa dolce vy = -0.5
        variabili s0{0.0, p.L + 0.2, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0};
        risultato_simulazione res_land1 = episodio(s0, cfg, p, net_hover);
        risultato_simulazione res_land2 = episodio(s0, cfg, p, net_hover);

        bool ok = (res_land1.stato_finale == stato::atterrato) &&
                  (res_land1.fitness > res_timeout.fitness) &&
                  (res_land1.fitness > res_crash.fitness) &&
                  (res_land1.fitness == res_land2.fitness) &&
                  (res_land1.steps == res_land2.steps);
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 7 - episodio atterraggio morbido + determinismo] " << (ok ? "PASS" : "FAIL")
                  << " (esito=" << stato_to_string(res_land1.stato_finale)
                  << ", steps=" << res_land1.steps
                  << ", fit=" << res_land1.fitness << ")\n";
    }

    // -------------------------------------------------------------------------
    // TEST 8: episodio con rete casuale completa (10 -> 16 -> 2) senza crash/NaN
    // -------------------------------------------------------------------------
    {
        rng.seed(123);
        Sequential net;
        net.add(std::make_unique<dense_layer>(16, 10));
        net.add(std::make_unique<tanh_layer>());
        net.add(std::make_unique<dense_layer>(2, 16));
        net.add(std::make_unique<tanh_layer>());

        variabili s0{3.0, 20.0, -0.5, 0.0, 0.1, 0.0, 0.2, 0.0};
        risultato_simulazione res = episodio(s0, cfg, p, net);

        bool ok = (res.stato_finale != stato::in_corso) &&
                  (res.steps > 0) &&
                  std::isfinite(res.fitness);
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 8 - episodio rete casuale 10->16->2] " << (ok ? "PASS" : "FAIL")
                  << " (esito=" << stato_to_string(res.stato_finale)
                  << ", steps=" << res.steps
                  << ", fit=" << res.fitness << ")\n";
    }

    std::cout << "\n=== RISULTATO FINALE: "
              << (tutto_ok ? "TUTTI I TEST SUPERATI" : "ALCUNI TEST FALLITI")
              << " ===\n";
    return tutto_ok ? 0 : 1;
}
