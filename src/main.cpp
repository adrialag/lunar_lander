#include <cstdio>
#include <iostream>
#include <Eigen/Dense>
#include <memory>
#include <opencv2/opencv.hpp>
#include "../physics/physics.hpp"
#include "../physics/environment.hpp"
#include "../nn/sequential.hpp"

int main(){
    //CONDIZIONI INIZIALI
    variabili s;
    std::cout << "Inserire le condizioni iniziali" << std::endl;
    std::cout << "x:" << std::endl;
    std::cin >> s.x;
    std::cout << "y:" << std::endl;
    std::cin >> s.y;
    std::cout << "vx:" << std::endl;
    std::cin >> s.vx;
    std::cout << "vy:" << std::endl;
    std::cin >> s.vy;
    std::cout << "Phi:" << std::endl;
    std::cin >> s.phi;
    std::cout << "omega:" << std::endl;
    std::cin >> s.omega;
    std::cout << "theta:" << std::endl;
    std::cin >> s.theta;
    std::cout << "velocità pendolo:" << std::endl;
    std::cin >> s.theta_punto;
    
    //CONFIGURAZIONE STANDAR LANDER + PENDOLO
    config cfg = {0.02, 1000, 25., 40., 12., 12., 3., 0.5, 3.5, 40, 8.1, 6.
    ,2., 1.5, 2.0, 0.25, 0.30};
    parametri p = {10., 1.5, 1.5, 5., 1.62, 1., 0.05};

    //RETE
    Sequential rete;
    rete.load_model("modello.txt");
    forze f = {0.0, 0.0};
    variabili s0 = s;
    int step = 0;

    //helper per rotazione locale rispetto al lander (angolo s.phi)
    auto rot_pt = [&](const variabili& st, double dx, double dy) {
        double c = std::cos(st.phi);
        double sn = std::sin(st.phi);
        return std::pair<double, double>{
            st.x + dx * c - dy * sn,
            st.y + dx * sn + dy * c
        };
    };

    const int W = 800;
    const int H = 600;
    const int ground_y = 540;
    const double scale = 12.0; // pixel per metro
    auto to_px = [&](double x, double y) {
        return cv::Point(static_cast<int>(W / 2 + x * scale),
                         static_cast<int>(ground_y - y * scale));
    };

    //SIMULAZIONE E RAPPRESENTAZIONE CON OPENCV
    risultato_simulazione ris = {0.0, stato::in_corso, 0, s};
    while(true){
        if(ris.stato_finale == stato::in_corso){
            Eigen::VectorXd input = stato_input(s, cfg);
            Eigen::VectorXd output = rete.forward(input);
            f = output_forze(output, cfg);
            s = RK4(s, f, p, cfg.dt);
            step++;
            ris.stato_finale = check(s,  p, cfg, step);
        }

        cv::Mat frame(H, W, CV_8UC3, cv::Scalar(15, 18, 28));

        // 1. Terreno e pad di atterraggio
        cv::line(frame, to_px(-cfg.x_max, 0), to_px(cfg.x_max, 0), cv::Scalar(160, 160, 160), 2);
        cv::line(frame, to_px(-cfg.l_pad, 0), to_px(cfg.l_pad, 0), cv::Scalar(80, 220, 80), 6);

        // 2. Pendolo (asta + massa)
        double xp = s.x + p.L * std::sin(s.theta);
        double yp = s.y - p.L * std::cos(s.theta);
        cv::line(frame, to_px(s.x, s.y), to_px(xp, yp), cv::Scalar(220, 220, 220), 2, cv::LINE_AA);
        cv::circle(frame, to_px(xp, yp), 8, cv::Scalar(0, 200, 255), cv::FILLED, cv::LINE_AA);

        // 3. Fiamma principale (triangolo proporzionale a forza_inf)
        double ratio_inf = std::max(0.0, std::min(1.0, f.forza_inf / cfg.F_inf_max));
        if (ris.stato_finale == stato::in_corso && ratio_inf > 0.05) {
            auto a = rot_pt(s, -0.45, -p.h);
            auto b = rot_pt(s,  0.45, -p.h);
            auto c = rot_pt(s,  0.0,  -p.h - 2.2 * ratio_inf);
            std::vector<cv::Point> flame = { to_px(a.first, a.second), to_px(b.first, b.second), to_px(c.first, c.second) };
            cv::fillConvexPoly(frame, flame, cv::Scalar(0, 140, 255), cv::LINE_AA);
        }

        // 4. Fiamma laterale (piccolo triangolo azzurro)
        double ratio_lat = std::max(-1.0, std::min(1.0, f.forza_lat / cfg.F_lat_max));
        if (ris.stato_finale == stato::in_corso && std::abs(ratio_lat) > 0.05) {
            double side = (ratio_lat > 0) ? -0.8 : 0.8; // spinge a destra -> fiamma a sinistra
            auto a = rot_pt(s, side,  p.h + 0.15);
            auto b = rot_pt(s, side,  p.h - 0.25);
            auto c = rot_pt(s, side - 1.4 * ratio_lat, p.h - 0.05);
            std::vector<cv::Point> side_flame = { to_px(a.first, a.second), to_px(b.first, b.second), to_px(c.first, c.second) };
            cv::fillConvexPoly(frame, side_flame, cv::Scalar(255, 200, 60), cv::LINE_AA);
        }

        // 5. Corpo del lander (rettangolo semplice ruotato) + gambe
        double w_half = 0.8;
        auto p1 = rot_pt(s, -w_half,  p.h);
        auto p2 = rot_pt(s,  w_half,  p.h);
        auto p3 = rot_pt(s,  w_half, -p.h);
        auto p4 = rot_pt(s, -w_half, -p.h);
        std::vector<cv::Point> body = {
            to_px(p1.first, p1.second), to_px(p2.first, p2.second),
            to_px(p3.first, p3.second), to_px(p4.first, p4.second)
        };
        cv::fillConvexPoly(frame, body, cv::Scalar(210, 215, 225), cv::LINE_AA);

        // 6. HUD semplice in alto a sinistra
        cv::rectangle(frame, cv::Point(10, 10), cv::Point(250, 175), cv::Scalar(30, 35, 50), cv::FILLED);
        auto put = [&](int y, const std::string& txt, cv::Scalar col = cv::Scalar(230, 230, 230)) {
            cv::putText(frame, txt, cv::Point(20, y), cv::FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv::LINE_AA);
        };
        char buf[64];
        std::snprintf(buf, sizeof(buf), "x:  %6.2f   y:  %6.2f", s.x, s.y);            put(34, buf);
        std::snprintf(buf, sizeof(buf), "vx: %6.2f   vy: %6.2f", s.vx, s.vy);          put(58, buf);
        std::snprintf(buf, sizeof(buf), "phi:%6.2f   th: %6.2f", s.phi, s.theta);      put(82, buf);
        std::snprintf(buf, sizeof(buf), "F_inf: %5.1f  F_lat: %5.1f", f.forza_inf, f.forza_lat); put(106, buf);
        std::snprintf(buf, sizeof(buf), "step: %d", step);                             put(130, buf);

        if (ris.stato_finale == stato::atterrato)      put(158, "ESITO: ATTERRATO", cv::Scalar(80, 230, 80));
        else if (ris.stato_finale == stato::crash)     put(158, "ESITO: CRASH",     cv::Scalar(60, 60, 240));
        else if (ris.stato_finale == stato::uscito)    put(158, "ESITO: USCITO",    cv::Scalar(0, 180, 255));
        else if (ris.stato_finale == stato::timeout)   put(158, "ESITO: TIMEOUT",   cv::Scalar(200, 200, 80));
        else                                           put(158, "[R] reset  [Q] esci", cv::Scalar(160, 170, 190));

        cv::imshow("Lunar Lander", frame);

        int key = cv::waitKey(20);
        if (key == 'q' || key == 27) break;
        if (key == 'r') {
            s = s0;
            f = {0.0, 0.0};
            step = 0;
            ris.stato_finale = stato::in_corso;
        }
    }

    //gestisco l'evoluzione del lander e rappresento con opencsv
    return 0;
}
