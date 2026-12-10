// MACIERZE RZADKIE
//
// grid3D(k, seed): macierz z zadania (siatka trojwymiarowa), opis nizej.
//
// stencilMatrix(m, k, nine, seed): macierze rzadkie o DOWOLNYCH wymiarach m x k, uzywane tylko
//   w tescie poprawnosci (hmat --check). Wiersz i ma niezerowe elementy w kolumnach c, c +- 1,
//   c +- 32 (nine = true dodaje c +- 32 +- 1), gdzie c = i (k-1) / (m-1) to przeskalowana przekatna.

#pragma once

#include <cmath>
#include <random>

#include "matrix.hpp"

inline Matrix stencilMatrix(int m, int k, bool nine, unsigned seed) {
    const int G = 32;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> weight(0.5, 1.5);
    Matrix A(m, k);
    for (int i = 0; i < m; ++i) {
        const int c = m == 1 ? 0 : static_cast<int>(std::llround(static_cast<double>(i) * (k - 1) / (m - 1)));
        for (int di : {-G, 0, G})
            for (int dj : {-1, 0, 1}) {
                if (!nine && di != 0 && dj != 0) continue;  // 5-punktowy: bez rogow
                const int j = c + di + dj;
                if (j < 0 || j >= k) continue;
                const double base = (di == 0 && dj == 0) ? (nine ? 8.0 : 4.0) : -1.0;
                A(i, j) = base * weight(gen);
            }
    }
    return A;
}

// MACIERZ Z ZADANIA: siatka 3D z elementow szesciennych, 2^k wierzcholkow w kazdym kierunku,
// macierz N x N, N = 2^(3k). Wiersz = wierzcholek (x, y, z) o numerze x + n y + n^2 z.
// Niezerowe losowe wartosci z (0.00000001, 1.0) stoja w kolumnie samego wierzcholka i w
// kolumnach wierzcholkow sasiednich, czyli polaczonych z nim krawedzia (do 6 sasiadow).
inline Matrix grid3D(int k, unsigned seed) {
    const int n = 1 << k, N = n * n * n;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(0.00000001, 1.0);
    Matrix A(N, N);
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                const int row = x + n * (y + n * z);
                A(row, row) = dist(gen);
                if (x > 0) A(row, row - 1) = dist(gen);
                if (x < n - 1) A(row, row + 1) = dist(gen);
                if (y > 0) A(row, row - n) = dist(gen);
                if (y < n - 1) A(row, row + n) = dist(gen);
                if (z > 0) A(row, row - n * n) = dist(gen);
                if (z < n - 1) A(row, row + n * n) = dist(gen);
            }
    return A;
}

inline long long countNonzeros(const Matrix& A) {
    long long nnz = 0;
    for (double x : A.a) nnz += (x != 0.0);
    return nnz;
}
