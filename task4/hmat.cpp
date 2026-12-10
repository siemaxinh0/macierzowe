// ZADANIE 4: operacje na skompresowanych macierzach rzadkich
// (mnozenie przez wektor i mnozenie macierzy: hops.hpp, kompresja: htree.hpp).
//
// KOMPILACJA I URUCHOMIENIE
//   g++ -O2 -std=c++17 -o hmat hmat.cpp
//   hmat --grid PREFIKS [r eps]  -> zadanie: macierze siatki 3D, N = 2^(3k), k = 2, 3, 4.
//                                   CSV: czasy H x i H H (minimum z powtorzen), ||Ax - Hx||^2,
//                                   ||A^2 - H^2||^2; rysunki PREFIKS_k<k>_H.ppm i ..._HH.ppm
//   hmat --example               -> maly przyklad (przyklad reczny ze sprawozdania)
//   hmat --check                 -> poprawnosc dla macierzy o roznych wymiarach
// r, eps: parametry kompresji (rzad i prog, jak w task3); domyslnie r = 1, eps = 1e-10.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "hops.hpp"
#include "htree.hpp"
#include "image.hpp"
#include "matrix.hpp"
#include "sparse.hpp"

NodePtr compressFull(const Matrix& M, const Params& cp, int r) {
    return createTree(M, 0, M.rows, 0, M.cols, r, cp.eps);
}

double maxDiff(const std::vector<double>& x, const std::vector<double>& y) {
    double d = 0;
    for (size_t i = 0; i < x.size(); ++i) d = std::max(d, std::fabs(x[i] - y[i]));
    return d;
}

std::vector<double> denseMatVec(const Matrix& A, const std::vector<double>& x) {
    std::vector<double> y(A.rows, 0.0);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j) y[i] += A(i, j) * x[j];
    return y;
}

Matrix denseAdd(const Matrix& A, const Matrix& B) {
    Matrix C = A;
    for (size_t i = 0; i < C.a.size(); ++i) C.a[i] += B.a[i];
    return C;
}

// Klasyczne mnozenie do weryfikacji (poza licznikiem operacji); zera A pomijamy, bo wynik
// jest ten sam, a dla macierzy rzadkiej 4096 x 4096 trwa to sekunde zamiast minuty.
Matrix denseMul(const Matrix& A, const Matrix& B) {
    Matrix C(A.rows, B.cols);
    for (int i = 0; i < A.rows; ++i)
        for (int k = 0; k < A.cols; ++k) {
            const double x = A(i, k);
            if (x == 0.0) continue;
            for (int j = 0; j < B.cols; ++j) C(i, j) += x * B(k, j);
        }
    return C;
}

// ||x - y||^2 = suma kwadratow roznic.
double sumSquares(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0;
    for (size_t i = 0; i < x.size(); ++i) s += (x[i] - y[i]) * (x[i] - y[i]);
    return s;
}

// Czas f() w milisekundach: minimum z reps powtorzen.
template <class F>
double bestTime(int reps, F f) {
    double best = 1e300;
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

struct Result {
    unsigned long long flops = 0;
    double ms = 0, errOp = 0, errOrig = 0;
};

// Jedno uruchomienie operacji OP na skompresowanych A (i B). Orig*: macierze rzadkie przed kompresja.
Result runOp(const std::string& op, const Node& HA, const Node* HB, const Matrix& OA, const Matrix* OB,
             const Params& prm, int reps, bool verify = true) {
    Result res;
    res.ms = 1e300;
    std::mt19937 gen(7);
    std::uniform_real_distribution<double> dist(0.00000001, 1.0);
    std::vector<double> x(OA.cols);
    for (double& v : x) v = dist(gen);

    std::vector<double> y;
    NodePtr C;
    for (int rep = 0; rep < reps; ++rep) {
        g_flops = 0;
        auto t0 = std::chrono::steady_clock::now();
        if (op == "matvec") y = multiplyVector(HA, x);
        else if (op == "add") C = addH(HA, *HB, prm);
        else C = multiplyH(HA, *HB, prm);
        auto t1 = std::chrono::steady_clock::now();
        res.flops = g_flops;
        res.ms = std::min(res.ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    if (!verify) return res;
    if (op == "matvec") {
        res.errOp = maxDiff(y, denseMatVec(toDense(HA), x));
        res.errOrig = maxDiff(y, denseMatVec(OA, x));
    } else if (op == "add") {
        Matrix R = toDense(*C);
        res.errOp = maxDifference(R, denseAdd(toDense(HA), toDense(*HB)));
        res.errOrig = maxDifference(R, denseAdd(OA, *OB));
    } else {
        Matrix R = toDense(*C);
        res.errOp = maxDifference(R, denseMul(toDense(HA), toDense(*HB)));
        res.errOrig = maxDifference(R, denseMul(OA, *OB));
    }
    return res;
}

long long sumRanks(const Node& v) {
    if (v.leaf()) return v.rank;
    long long s = 0;
    for (const auto& c : v.sons) s += sumRanks(*c);
    return s;
}

void printTree(const Node& v, int depth = 0) {
    std::printf("%*s[%d:%d, %d:%d] ", 2 * depth, "", v.t0 + 1, v.t1, v.s0 + 1, v.s1);
    if (!v.leaf()) {
        std::printf("wezel, %zu synow\n", v.sons.size());
        for (const auto& s : v.sons) printTree(*s, depth + 1);
        return;
    }
    if (v.rank == 0) {
        std::printf("lisc, rzad 0 (blok zerowy)\n");
        return;
    }
    std::printf("lisc, rzad %d", v.rank);
    if (!v.sigma.empty()) std::printf(", sigma =");
    for (double s : v.sigma) std::printf(" %.6g", s);
    std::printf("\n");
    for (int k = 0; k < v.rank; ++k) {
        std::printf("%*s  U(:,%d) =", 2 * depth, "", k + 1);
        for (int i = 0; i < v.U.rows; ++i) std::printf(" %.6g", v.U(i, k));
        std::printf("\n%*s  V(%d,:) =", 2 * depth, "", k + 1);
        for (int j = 0; j < v.V.cols; ++j) std::printf(" %.6g", v.V(k, j));
        std::printf("\n");
    }
}

void printMatrix(const char* name, const Matrix& M) {
    std::printf("%s =\n", name);
    for (int i = 0; i < M.rows; ++i) {
        for (int j = 0; j < M.cols; ++j) std::printf(" %9.5f", M(i, j) + 0.0);
        std::printf("\n");
    }
}

Matrix fromRows(std::vector<std::vector<double>> rows) {
    Matrix M(static_cast<int>(rows.size()), static_cast<int>(rows[0].size()));
    for (int i = 0; i < M.rows; ++i)
        for (int j = 0; j < M.cols; ++j) M(i, j) = rows[i][j];
    return M;
}

int runExample() {
    const double eps = 1e-6;
    Matrix A = fromRows({{1, 2, 1, 0}, {2, 4, 2, 0}, {0, 0, 3, 0}});  // 3 x 4, r = 1
    Matrix C = fromRows({{1, 0, 1, 1}, {0, 1, 2, 2}, {1, 1, 0, 0}});  // 3 x 4, r = 2
    Matrix B = transpose(C);                                          // 4 x 3, r = 2
    NodePtr HA = compressFull(A, {-1, eps}, 1), HC = compressFull(C, {-1, eps}, 2), HB = compressFull(B, {-1, eps}, 2);
    std::printf("== A (3 x 4), r = 1 ==\n");
    printTree(*HA);
    std::printf("\n== C (3 x 4), r = 2 ==\n");
    printTree(*HC);
    std::printf("\n== B = C^T (4 x 3), r = 2 ==\n");
    printTree(*HB);

    Params prm;
    prm.eps = eps;
    std::vector<double> x = {1, 2, 3, 4};
    g_flops = 0;
    std::vector<double> y = multiplyVector(*HA, x);
    std::printf("\n== A x, x = (1 2 3 4), operacje = %llu (macierz gesta: %d) ==\n  y =", g_flops, 3 * (2 * 4 - 1));
    for (double v : y) std::printf(" %.6g", v);
    std::printf("\n  dokladnie:");
    for (double v : denseMatVec(A, x)) std::printf(" %.6g", v);
    std::printf("\n");

    g_flops = 0;
    NodePtr S = addH(*HA, *HC, prm);
    std::printf("\n== A + C, operacje = %llu ==\n", g_flops);
    printTree(*S);
    printMatrix("A + C (z drzewa)", toDense(*S));
    std::printf("max |A + C - dokladnie| = %.3e\n", maxDifference(toDense(*S), denseAdd(A, C)));

    g_flops = 0;
    NodePtr P = multiplyH(*HA, *HB, prm);
    std::printf("\n== A B, operacje = %llu (macierze gestych: %llu) ==\n", g_flops, naiveCost(3, 4, 3));
    printTree(*P);
    printMatrix("A B (z drzewa)", toDense(*P));
    std::printf("max |A B - dokladnie| = %.3e\n", maxDifference(toDense(*P), denseMul(A, B)));
    return 0;
}

int runCheck() {
    // Macierze o roznej liczbie wierszy i kolumn (takze 1 x k, m x 1) i rozne parametry kompresji.
    struct Case { int m, k, n; int r; };
    const Case cases[] = {{1, 1, 1, 1},   {1, 7, 5, 1},    {9, 1, 6, 1},    {5, 3, 4, 1},    {17, 33, 8, 2},
                          {100, 37, 61, 2}, {64, 64, 64, 2}, {129, 70, 200, 3}, {257, 100, 33, 2}, {300, 300, 300, 4}};
    int bad = 0;
    std::printf("%-16s %2s %9s %9s %9s %12s %12s\n", "A(m x k) B(k x n)", "r", "blad matvec", "blad add", "blad mul",
                "flops mul", "flops gestych");
    for (const Case& c : cases) {
        Matrix A = stencilMatrix(c.m, c.k, false, 1), A2 = stencilMatrix(c.m, c.k, true, 2);
        Matrix B = stencilMatrix(c.k, c.n, true, 3);
        Params prm;
        prm.eps = 1e-10;
        NodePtr HA = compressFull(A, prm, c.r), HA2 = compressFull(A2, prm, c.r + 1), HB = compressFull(B, prm, c.r);
        Result v = runOp("matvec", *HA, nullptr, A, nullptr, prm, 1);
        Result s = runOp("add", *HA, HA2.get(), A, &A2, prm, 1);
        Result p = runOp("mul", *HA, HB.get(), A, &B, prm, 1);
        TreeStats st;
        stats(*HA, st);
        const bool formula = v.flops == 2ull * st.storage - sumRanks(*HA);  // koszt matvec = 2 * pamiec - suma rzedow
        const double worst = std::max({v.errOrig, s.errOrig, p.errOrig});
        bad += (worst > 1e-8) || !formula;
        char dims[64];
        std::snprintf(dims, sizeof dims, "%dx%d * %dx%d", c.m, c.k, c.k, c.n);
        std::printf("%-16s %2d %9.2e %9.2e %9.2e %12llu %12llu\n", dims, c.r, v.errOrig, s.errOrig, p.errOrig, p.flops,
                    naiveCost(c.m, c.k, c.n));
    }
    std::printf(bad ? "BLEDY\n" : "OK: wszystkie bledy < 1e-8, koszt matvec = 2 * pamiec - suma rzedow\n");
    return bad != 0;
}

int runGrid(const std::string& prefix, int r, double eps) {
    const Params prm{-1, eps};
    std::printf("k,N,nnz,storage,leaves,compress_ms,matvec_ms,matvec_flops,matvec_error,"
                "mul_ms,mul_flops,mul_storage,mul_error\n");
    for (int k = 2; k <= 4; ++k) {
        const Matrix A = grid3D(k, 1);
        const int N = A.rows;
        NodePtr H;
        const double compressMs = bestTime(1, [&] { H = createTree(A, 0, N, 0, N, r, eps); });
        TreeStats st;
        stats(*H, st);
        writePPM(prefix + "_k" + std::to_string(k) + "_H.ppm", drawTree(*H));

        std::mt19937 gen(7);
        std::uniform_real_distribution<double> dist(0.00000001, 1.0);
        std::vector<double> x(N);
        for (double& v : x) v = dist(gen);

        // H x oraz ||Ax - Hx||^2
        std::vector<double> y;
        const double matvecMs = bestTime(2000, [&] { g_flops = 0; y = multiplyVector(*H, x); });
        const auto matvecFlops = g_flops;
        const double matvecErr = sumSquares(denseMatVec(A, x), y);

        // H H oraz ||A^2 - H^2||^2 (H^2 odtwarzamy do macierzy gestej)
        NodePtr HH;
        const double mulMs = bestTime(10, [&] { g_flops = 0; HH = multiplyH(*H, *H, prm); });
        const auto mulFlops = g_flops;
        const double mulErr = sumSquares(denseMul(A, A).a, toDense(*HH).a);
        TreeStats st2;
        stats(*HH, st2);
        writePPM(prefix + "_k" + std::to_string(k) + "_HH.ppm", drawTree(*HH));

        std::printf("%d,%d,%lld,%lld,%lld,%.3f,%.5f,%llu,%.6e,%.5f,%llu,%lld,%.6e\n", k, N, countNonzeros(A), st.storage,
                    st.leaves, compressMs, matvecMs, matvecFlops, matvecErr, mulMs, mulFlops, st2.storage, mulErr);
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.size() == 1 && args[0] == "--example") return runExample();
    if (args.size() == 1 && args[0] == "--check") return runCheck();
    if (args.size() >= 2 && args[0] == "--grid") {
        const int r = args.size() > 2 ? std::atoi(args[2].c_str()) : 1;
        const double eps = args.size() > 3 ? std::atof(args[3].c_str()) : 1e-10;
        return runGrid(args[1], r, eps);
    }
    std::cerr << "Uzycie: hmat --grid PREFIKS [r eps] | --example | --check\n";
    return 1;
}
