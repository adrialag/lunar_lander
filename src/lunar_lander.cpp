#include <cmath>
#include <iomanip>
#include <iostream>
#include "../physics/physics.hpp"

// Energia meccanica totale E = T + V del sistema lander + pendolo
double energia_meccanica(const variabili& s, const parametri& p) {
    double vxp = s.vx + p.L * std::cos(s.theta) * s.theta_punto;
    double vyp = s.vy + p.L * std::sin(s.theta) * s.theta_punto;
    double yp = s.y - p.L * std::cos(s.theta);

    double T_lander = 0.5 * p.M * (s.vx * s.vx + s.vy * s.vy) + 0.5 * p.I * s.omega * s.omega;
    double T_pendolo = 0.5 * p.m * (vxp * vxp + vyp * vyp);
    double V = p.M * p.g * s.y + p.m * p.g * yp;
    return T_lander + T_pendolo + V;
}

// Quantita' di moto orizzontale totale Px = (M+m)*vx + m*L*cos(theta)*theta_punto
double momento_x(const variabili& s, const parametri& p) {
    return (p.M + p.m) * s.vx + p.m * p.L * std::cos(s.theta) * s.theta_punto;
}

// Quota del centro di massa complessivo lander + pendolo
double y_cm(const variabili& s, const parametri& p) {
    double yp = s.y - p.L * std::cos(s.theta);
    return (p.M * s.y + p.m * yp) / (p.M + p.m);
}

// Velocita' verticale del centro di massa complessivo
double vy_cm(const variabili& s, const parametri& p) {
    double vyp = s.vy + p.L * std::sin(s.theta) * s.theta_punto;
    return (p.M * s.vy + p.m * vyp) / (p.M + p.m);
}

bool stato_valido(const variabili& s) {
    return std::isfinite(s.x) && std::isfinite(s.y) &&
           std::isfinite(s.vx) && std::isfinite(s.vy) &&
           std::isfinite(s.phi) && std::isfinite(s.omega) &&
           std::isfinite(s.theta) && std::isfinite(s.theta_punto);
}

int main() {
    std::cout << std::scientific << std::setprecision(4);

    parametri p{};
    p.M = 10.0;    // kg
    p.m = 2.0;     // kg
    p.L = 1.5;     // m
    p.I = 5.0;     // kg*m^2
    p.g = 1.62;    // m/s^2 (Luna)
    p.h = 1.0;     // m
    p.damp = 0.0;  // senza attrito per i test di conservazione

    const double dt = 0.01;
    const int steps = 2000; // 20 s
    bool tutto_ok = true;

    // -------------------------------------------------------------------------
    // TEST 1: Caduta libera (forze = 0, damp = 0)
    // Devono conservarsi energia meccanica E, momento Px, omega, e y_cm(t)
    // deve seguire la parabola esatta y_cm0 + vy_cm0 * t - 0.5 * g * t^2.
    // -------------------------------------------------------------------------
    {
        variabili s{0.0, 50.0, 1.5, 0.0, 0.2, 0.3, 0.7, 0.8};
        forze f{0.0, 0.0};

        double E0 = energia_meccanica(s, p);
        double Px0 = momento_x(s, p);
        double ycm0 = y_cm(s, p);
        double vycm0 = vy_cm(s, p);
        double omega0 = s.omega;

        double max_dE = 0.0, max_dPx = 0.0, max_dycm = 0.0, max_domega = 0.0;
        bool finite = true;

        for (int i = 1; i <= steps; ++i) {
            s = RK4(s, f, p, dt);
            if (!stato_valido(s)) {
                finite = false;
                break;
            }
            double t = i * dt;
            double ycm_esatta = ycm0 + vycm0 * t - 0.5 * p.g * t * t;
            max_dE = std::max(max_dE, std::abs(energia_meccanica(s, p) - E0));
            max_dPx = std::max(max_dPx, std::abs(momento_x(s, p) - Px0));
            max_dycm = std::max(max_dycm, std::abs(y_cm(s, p) - ycm_esatta));
            max_domega = std::max(max_domega, std::abs(s.omega - omega0));
        }

        bool ok = finite && max_dE < 1e-8 && max_dPx < 1e-11 && max_dycm < 1e-10 && max_domega < 1e-12;
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 1 - Caduta libera (damp=0)] " << (ok ? "PASS" : "FAIL") << "\n"
                  << "  max |dE|     = " << max_dE << "\n"
                  << "  max |dPx|    = " << max_dPx << "\n"
                  << "  max |dy_cm|  = " << max_dycm << "\n"
                  << "  max |domega| = " << max_domega << "\n\n";
    }

    // -------------------------------------------------------------------------
    // TEST 2: Hovering (F_inf = (M+m)*g, F_lat = 0, phi = 0, damp = 0)
    // Il pendolo oscilla davvero sotto gravita'; l'energia efficace
    // E_eff = E - F_inf * y e il momento orizzontale Px devono conservarsi.
    // -------------------------------------------------------------------------
    {
        variabili s{0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.0};
        forze f{(p.M + p.m) * p.g, 0.0};

        double Eeff0 = energia_meccanica(s, p) - f.forza_inf * s.y;
        double Px0 = momento_x(s, p);
        double max_dEeff = 0.0, max_dPx = 0.0;
        double theta_min = s.theta, theta_max = s.theta;
        double x_min = s.x, x_max = s.x;

        for (int i = 1; i <= steps; ++i) {
            s = RK4(s, f, p, dt);
            double Eeff = energia_meccanica(s, p) - f.forza_inf * s.y;
            max_dEeff = std::max(max_dEeff, std::abs(Eeff - Eeff0));
            max_dPx = std::max(max_dPx, std::abs(momento_x(s, p) - Px0));
            theta_min = std::min(theta_min, s.theta);
            theta_max = std::max(theta_max, s.theta);
            x_min = std::min(x_min, s.x);
            x_max = std::max(x_max, s.x);
        }

        bool oscilla = (theta_min < -0.5) && (theta_max > 0.5) && (x_max - x_min > 0.1);
        bool ok = oscilla && max_dEeff < 1e-8 && max_dPx < 1e-9;
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 2 - Hovering + oscillazione pendolo (damp=0)] " << (ok ? "PASS" : "FAIL") << "\n"
                  << "  max |dE_eff| = " << max_dEeff << "\n"
                  << "  max |dPx|    = " << max_dPx << "\n"
                  << "  theta range  = [" << theta_min << ", " << theta_max << "] rad\n"
                  << "  x range      = [" << x_min << ", " << x_max << "] m\n\n";
    }

    // -------------------------------------------------------------------------
    // TEST 3: Smorzamento (damp = 0.05 in hovering)
    // E_eff non deve mai aumentare e deve diminuire nel tempo.
    // -------------------------------------------------------------------------
    {
        parametri p_damp = p;
        p_damp.damp = 0.05;
        variabili s{0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.0};
        forze f{(p_damp.M + p_damp.m) * p_damp.g, 0.0};

        double E_prev = energia_meccanica(s, p_damp) - f.forza_inf * s.y;
        double E_init = E_prev;
        double max_aumento = 0.0;

        for (int i = 1; i <= steps; ++i) {
            s = RK4(s, f, p_damp, dt);
            double E_curr = energia_meccanica(s, p_damp) - f.forza_inf * s.y;
            max_aumento = std::max(max_aumento, E_curr - E_prev);
            E_prev = E_curr;
        }

        double E_final = E_prev;
        bool ok = (max_aumento < 1e-11) && (E_final < E_init);
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 3 - Smorzamento (damp=0.05)] " << (ok ? "PASS" : "FAIL") << "\n"
                  << "  E_eff(0) -> E_eff(T) = " << E_init << " -> " << E_final << "\n"
                  << "  max aumento step     = " << max_aumento << "\n\n";
    }

    // -------------------------------------------------------------------------
    // TEST 4: Segni delle forze (spinta laterale e spinta inferiore)
    // -------------------------------------------------------------------------
    {
        variabili s0{0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        forze f_lat{(p.M + p.m) * p.g, 5.0}; // spinta verso destra
        variabili s_lat = RK4(s0, f_lat, p, dt);

        // Con forza_lat > 0: vx > 0, omega < 0 (coppia oraria), theta_punto < 0 (inerzia pendolo)
        bool ok_lat = (s_lat.vx > 0.0) && (s_lat.omega < 0.0) && (s_lat.theta_punto < 0.0);

        forze f_inf{2.0 * (p.M + p.m) * p.g, 0.0}; // spinta pura verso l'alto
        variabili s_inf = RK4(s0, f_inf, p, dt);
        bool ok_inf = (s_inf.vy > 0.0) && (std::abs(s_inf.vx) < 1e-12) &&
                      (std::abs(s_inf.omega) < 1e-12) && (std::abs(s_inf.theta_punto) < 1e-12);

        bool ok = ok_lat && ok_inf;
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 4 - Coerenza segni delle forze] " << (ok ? "PASS" : "FAIL") << "\n"
                  << "  forza_lat>0: vx=" << s_lat.vx << ", omega=" << s_lat.omega
                  << ", theta_punto=" << s_lat.theta_punto << "\n"
                  << "  forza_inf>mg: vy=" << s_inf.vy << ", omega=" << s_inf.omega << "\n\n";
    }

    // -------------------------------------------------------------------------
    // TEST 5: Ordine di convergenza RK4 (dimezzando dt l'errore cala ~16x)
    // -------------------------------------------------------------------------
    {
        auto errore_energia = [&](double step_dt) {
            variabili s{0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5};
            forze f{(p.M + p.m) * p.g, 0.0};
            double E0 = energia_meccanica(s, p) - f.forza_inf * s.y;
            int n = static_cast<int>(std::round(10.0 / step_dt));
            double max_err = 0.0;
            for (int i = 0; i < n; ++i) {
                s = RK4(s, f, p, step_dt);
                double E = energia_meccanica(s, p) - f.forza_inf * s.y;
                max_err = std::max(max_err, std::abs(E - E0));
            }
            return max_err;
        };

        double err_dt = errore_energia(0.05);
        double err_dt2 = errore_energia(0.025);
        double rapporto = err_dt / err_dt2;
        bool ok = (rapporto > 14.0 && rapporto < 36.0);
        tutto_ok = tutto_ok && ok;
        std::cout << "[TEST 5 - Ordine RK4 (atteso 16x..32x sull'energia)] " << (ok ? "PASS" : "FAIL") << "\n"
                  << "  err(dt=0.05)  = " << err_dt << "\n"
                  << "  err(dt=0.025) = " << err_dt2 << "\n"
                  << "  rapporto      = " << std::fixed << std::setprecision(2) << rapporto << "x\n\n";
    }

    std::cout << "=== RISULTATO FINALE: " << (tutto_ok ? "TUTTI I TEST SUPERATI" : "ALCUNI TEST FALLITI") << " ===\n";
    return tutto_ok ? 0 : 1;
}
