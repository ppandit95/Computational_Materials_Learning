#include "coupled_phasefield.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

int main()
{
    constexpr std::size_t N = 64;
    constexpr std::size_t Nsteps = 100;

    coupled::Parameters p;
    p.dx = 1.0 / N;
    p.dt = 1e-5;
    p.A = 1.0;
    p.c_alpha = 0.2;
    p.c_beta = 0.8;

    coupled::Workspace w(N);

    std::vector<double> c(N, 0.5);
    std::vector<double> eta(N);
    const double pi = std::acos(-1.0);

    for (std::size_t i = 0; i < N; i++)
    {
        const double x = static_cast<double>(i) * p.dx;
        eta[i] = 0.5 + 0.1 * std::cos(2.0 * pi * x);
    }
    std::ofstream out("/home/pushkar/computational_materials_learning/data/coupled_reference.csv");
    if (!out.is_open())
    {
        throw std::runtime_error("Could not open output file");
    }
    out << std::setprecision(17);
    out << "step,x,c,eta,energy\n";

    auto save = [&](std::size_t step)
    {
        const double energy = coupled::total_energy(c, eta, p);
        for (std::size_t i = 0; i < N; i++)
        {
            out << step << ","
                << static_cast<double>(i) * p.dx << ","
                << c[i] << ","
                << eta[i] << ","
                << energy << "\n";
        }
    };

    save(0);
    for (std::size_t n = 1; n <= Nsteps; n++)
    {
        coupled::step(c, eta, p, w);
        if (n == 1 || n % 10 == 0)
        {
            save(n);
        }
    }
    return 0;
}