#include "integration.hpp"
#include <cmath>
#include <stdexcept>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <omp.h>

namespace lab {

    double function(double x) {
        return (1.0 + x * x) / (x * x * x * std::sqrt(2.0 + x));
    }
    
    double partial_sum(Index first, Index last, double a, double h) {
        double sum = 0.0, correction = 0.0;
        for (Index i = first; i < last; ++i) {
            const double value = function(a + static_cast<double>(i + 1) * h);
            const double y = value - correction;
            const double next = sum + y;
            correction = (next - sum) - y;
            sum = next;
        }
        return sum;
    }

    void validate(Index n, unsigned threads) {
        if (n == 0 || n > 2000000000000ULL)
            throw std::invalid_argument("Внутреннее число разбиений должно быть от 1 до 2·10^12");
        if (threads == 0 || threads > 256 || threads > n)
            throw std::invalid_argument("Число потоков должно быть от 1 до меньшего из значений N и 256");
    }

    double sequential(Index n) {
        validate(n, 1);
        const double h = (B - A) / static_cast<double>(n);
        return h * partial_sum(0, n, A, h);
    }
    
    double openmp_integral(Index n, unsigned threads) {
        validate(n, threads);
        const double h = (B - A) / static_cast<double>(n);
        double sum = 0.0, correction = 0.0;

        #pragma omp parallel for num_threads(threads) reduction(+:sum) firstprivate(correction)

        for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
            const double value = function(A + static_cast<double>(i + 1) * h);
            const double y = value - correction;
            const double next = sum + y;
            correction = (next - sum) - y;
            sum = next;
        }
        return h * sum;
    }

    double reference_integral() {
        const auto primitive = [](double x) {
            const double t = std::sqrt(x + 2.0), r = std::sqrt(2.0);
            return 35.0 / (32.0 * r) * std::log((t - r) / (t + r))
                + t * (3.0 / (16.0 * x) - 1.0 / (4.0 * x * x));
        };

        return primitive(B) - primitive(A);
    }

    namespace {
        bool readIndex(const std::string& prompt, Index minimum, Index maximum, Index& value) {
            while (true) {
                std::cout << prompt << " [" << value << "]: ";
                std::string line;
                if (!std::getline(std::cin, line)) {
                    return false;
                }
                if (line.empty()) {
                    return true;
                }
                Index number = 0;
                std::istringstream input(line);
                if (line.find_first_not_of("0123456789") == std::string::npos
                    && (input >> number) && number >= minimum && number <= maximum) {
                    value = number;
                    return true;
                }
                std::cout << "Введите целое число от " << minimum << " до " << maximum << ".\n";
            }
        }
    }

    void runIntegration() {
        Index n = 1000000, threads = 4;
        
        std::cout << "\nМетод правых прямоугольников\n"
            << "f(x) = (1 + x*x) / (x*x*x * sqrt(2 + x)), [2; 5]\n"
            << "Enter сохраняет значение в скобках.\n";
        
        if (!readIndex("Число разбиений N", 1, 1000000000000ULL, n)) {
            return;
        }
        if (threads > n) {
            threads = n;
        }
        if (!readIndex("Число потоков", 1, n < 256 ? n : 256, threads)) {
            return;
        }
        try {
            double started = omp_get_wtime();
            
            const double direct = sequential(n);
            
            const double sequentialSeconds = omp_get_wtime() - started;
            
            started = omp_get_wtime();
            
            const double parallel = openmp_integral(n, static_cast<unsigned>(threads));
            const double parallelSeconds = omp_get_wtime() - started;
            
            const double fine = openmp_integral(2 * n, static_cast<unsigned>(threads));
            
            const double reference = reference_integral();
            
            const double bound = derivative_bound * (B - A) * (B - A) / (2.0 * n);
            
            std::cout << std::setprecision(16)
                << "Шаг h = " << (B - A) / n << "\n"
                << "Последовательно: " << direct << "\n"
                << "OpenMP (" << threads << " потоков): " << parallel << "\n"
                << "Эталон по первообразной: " << reference << "\n"
                << "Абсолютная ошибка OpenMP: " << std::abs(parallel - reference) << "\n"
                << "Расхождение с последовательным: " << std::abs(parallel - direct) << "\n"
                << "Теоретическая граница ошибки: " << bound << "\n"
                << "Уточнение I(2N): " << fine << "\n"
                << "Оценка Рунге для I(2N): " << std::abs(fine - parallel) << "\n"
                << "Для точности eps: N >= 1.16015625 / eps, h = 3/N\n"
                << "Время последовательно: " << sequentialSeconds << " с\n"
                << "Время OpenMP: " << parallelSeconds << " с\n";
            if (parallelSeconds > 0.0) {
                std::cout << "Ускорение: " << sequentialSeconds / parallelSeconds << "\n";
            }
        }
        catch (const std::exception& error) {
            std::cout << "Ошибка: " << error.what() << "\n";
        }
    }
}
