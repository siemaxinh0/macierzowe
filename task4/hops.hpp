// OPERACJE NA SKOMPRESOWANYCH MACIERZACH (drzewo z htree.hpp)
//
//   multiplyVector(A, x)   - mnozenie skompresowanej macierzy przez wektor
//   addH(A, B, p)          - dodawanie dwoch skompresowanych macierzy
//   multiplyH(A, B, p)     - mnozenie dwoch skompresowanych macierzy
//
// Macierze maja DOWOLNE wymiary (m x k), (k x n), a drzewa A i B moga miec rozne ksztalty
// (zbudowane z roznymi parametrami r, delta). Podzial bloku jest w kazdym drzewie ten sam
// (polowa wierszy i polowa kolumn, patrz splitRange), wiec bloki obu operandow zawsze da
// sie dopasowac: jesli jeden z nich jest liscmi, a drugi wezlem, to lisc jest "ciety" na
// podbloki (restrictTo), czyli wycinamy odpowiednie wiersze U i kolumny V.
//
// Liczymy wszystkie operacje + - * / na liczbach (licznik g_flops z matrix.hpp):
//   * iloczyn macierzy (p x q)(q x r) kosztuje p*r*(2q - 1) operacji,
//   * dodawanie wyniku do sumy czesciowej kosztuje 1 operacje na element,
//   * rekompresja sumy dwoch blokow niskiego rzedu (SVD) liczy swoje operacje.
// Zerowe liscie (rzad 0), kopiowanie i ciecie blokow nie kosztuja nic.

#pragma once

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "htree.hpp"
#include "matrix.hpp"

using NodePtr = std::unique_ptr<Node>;

// Parametry ucinania rzedu po dodawaniu blokow: zostawiamy wartosci osobliwe wieksze od
// eps (i od 1e-12 * sigma_1), ale nie wiecej niz maxRank (maxRank < 0: bez ograniczenia).
struct Params {
    int maxRank = -1;
    double eps = 0.0;
};

// ---------------------------------------------------------------- pomocnicze

inline bool isZeroLeaf(const Node& v) { return v.leaf() && v.rank == 0; }

inline NodePtr makeLeaf(int t0, int t1, int s0, int s1, Matrix U, Matrix V) {
    auto v = std::make_unique<Node>();
    v->t0 = t0, v->t1 = t1, v->s0 = s0, v->s1 = s1;
    v->rank = U.cols;
    v->U = std::move(U);
    v->V = std::move(V);
    return v;
}

inline NodePtr zeroLeaf(int t0, int t1, int s0, int s1) {
    auto v = std::make_unique<Node>();
    v->t0 = t0, v->t1 = t1, v->s0 = s0, v->s1 = s1;
    return v;
}

// Gleboka kopia drzewa.
inline NodePtr clone(const Node& v) {
    auto c = std::make_unique<Node>();
    c->t0 = v.t0, c->t1 = v.t1, c->s0 = v.s0, c->s1 = v.s1;
    c->rank = v.rank, c->sigma = v.sigma, c->U = v.U, c->V = v.V;
    for (const auto& s : v.sons) c->sons.push_back(clone(*s));
    return c;
}

// Podzial przedzialu [lo, hi) na polowy tak jak w createTree (pusta polowa jest pomijana).
inline std::vector<std::pair<int, int>> splitRange(int lo, int hi) {
    const int mid = lo + (hi - lo + 1) / 2;
    std::vector<std::pair<int, int>> parts;
    if (lo < mid) parts.push_back({lo, mid});
    if (mid < hi) parts.push_back({mid, hi});
    return parts;
}

// Fragment macierzy v ograniczony do bloku [t0,t1) x [s0,s1). Zwraca wskaznik na istniejacy
// wezel albo, gdy trzeba pociac lisc, na tmp z wycietymi wierszami U i kolumnami V.
inline const Node* restrictTo(const Node* v, int t0, int t1, int s0, int s1, Node& tmp) {
    if (v->t0 == t0 && v->t1 == t1 && v->s0 == s0 && v->s1 == s1) return v;
    if (v->leaf()) {
        tmp.t0 = t0, tmp.t1 = t1, tmp.s0 = s0, tmp.s1 = s1;
        tmp.rank = v->rank;
        tmp.sons.clear();
        tmp.U = Matrix(t1 - t0, v->rank);
        tmp.V = Matrix(v->rank, s1 - s0);
        for (int k = 0; k < v->rank; ++k) {
            for (int i = t0; i < t1; ++i) tmp.U(i - t0, k) = v->U(i - v->t0, k);
            for (int j = s0; j < s1; ++j) tmp.V(k, j - s0) = v->V(k, j - v->s0);
        }
        return &tmp;
    }
    for (const auto& s : v->sons)
        if (s->t0 <= t0 && t1 <= s->t1 && s->s0 <= s0 && s1 <= s->s1) return restrictTo(s.get(), t0, t1, s0, s1, tmp);
    throw std::logic_error("restrictTo: blok nie pasuje do drzewa");
}

// Odtworzenie macierzy gestej z drzewa (bez liczenia operacji; do testow).
inline Matrix toDense(const Node& v) {
    Matrix out(v.t1 - v.t0, v.s1 - v.s0);
    std::vector<const Node*> stack{&v};
    while (!stack.empty()) {
        const Node* u = stack.back();
        stack.pop_back();
        if (!u->leaf()) {
            for (const auto& s : u->sons) stack.push_back(s.get());
            continue;
        }
        for (int i = u->t0; i < u->t1; ++i)
            for (int j = u->s0; j < u->s1; ++j) {
                double x = 0.0;
                for (int k = 0; k < u->rank; ++k) x += u->U(i - u->t0, k) * u->V(k, j - u->s0);
                out(i - v.t0, j - v.s0) = x;
            }
    }
    return out;
}

// ------------------------------------------- mnozenie przez macierz geste / wektor

// Y(:, cols s0..s1 wzgledem co) += X(:, wiersze t0..t1 wzgledem ro) * blok.
// X: p x K (kolumny X numerujemy jak wiersze B, przesuniete o ro), Y: p x n.
inline void denseTimesHAcc(const Matrix& X, const Node& B, int ro, int co, Matrix& Y) {
    if (!B.leaf()) {
        for (const auto& s : B.sons) denseTimesHAcc(X, *s, ro, co, Y);
        return;
    }
    if (B.rank == 0) return;
    const int p = X.rows, a = B.t1 - B.t0, b = B.s1 - B.s0;
    Matrix Xs = subMatrix(X, 0, p, B.t0 - ro, B.t1 - ro);
    Matrix P = multiplyNaive(multiplyNaive(Xs, B.U), B.V);  // (X U) V
    for (int i = 0; i < p; ++i)
        for (int j = 0; j < b; ++j) Y(i, B.s0 - co + j) += P(i, j);
    g_flops += static_cast<unsigned long long>(p) * b;
    (void)a;
}

// X * B (X gesta p x K, B skompresowana K x n) -> macierz gesta p x n.
inline Matrix denseTimesH(const Matrix& X, const Node& B) {
    Matrix Y(X.rows, B.s1 - B.s0);
    denseTimesHAcc(X, B, B.t0, B.s0, Y);
    return Y;
}

// Y(wiersze t0..t1 wzgledem ro, :) += blok * X(wiersze s0..s1 wzgledem co, :).
inline void hTimesDenseAcc(const Node& A, const Matrix& X, int ro, int co, Matrix& Y) {
    if (!A.leaf()) {
        for (const auto& s : A.sons) hTimesDenseAcc(*s, X, ro, co, Y);
        return;
    }
    if (A.rank == 0) return;
    const int q = X.cols, a = A.t1 - A.t0;
    Matrix Xs = subMatrix(X, A.s0 - co, A.s1 - co, 0, q);
    Matrix P = multiplyNaive(A.U, multiplyNaive(A.V, Xs));  // U (V X)
    for (int i = 0; i < a; ++i)
        for (int j = 0; j < q; ++j) Y(A.t0 - ro + i, j) += P(i, j);
    g_flops += static_cast<unsigned long long>(a) * q;
}

// A * X (A skompresowana m x K, X gesta K x q) -> macierz gesta m x q.
inline Matrix hTimesDense(const Node& A, const Matrix& X) {
    Matrix Y(A.t1 - A.t0, X.cols);
    hTimesDenseAcc(A, X, A.t0, A.s0, Y);
    return Y;
}

// MNOZENIE SKOMPRESOWANEJ MACIERZY PRZEZ WEKTOR: y = A x.
// Lisc rzedu k bloku a x b: dla kazdej z k par (kolumna U, wiersz V) liczymy t = V(k,:) x
// (2b - 1 operacji) i y += U(:,k) t (2a operacji). Wezel: rekurencja po synach.
inline void multiplyVectorAcc(const Node& v, const double* x, double* y) {
    if (!v.leaf()) {
        for (const auto& s : v.sons) multiplyVectorAcc(*s, x, y);
        return;
    }
    const int a = v.t1 - v.t0, b = v.s1 - v.s0;
    for (int k = 0; k < v.rank; ++k) {
        double t = 0.0;
        for (int j = 0; j < b; ++j) t += v.V(k, j) * x[v.s0 + j];
        for (int i = 0; i < a; ++i) y[v.t0 + i] += v.U(i, k) * t;
        g_flops += 2ull * (a + b) - 1;
    }
}

// A musi byc cala macierza (korzeniem drzewa): zakresy zaczynaja sie od 0.
inline std::vector<double> multiplyVector(const Node& A, const std::vector<double>& x) {
    std::vector<double> y(A.t1, 0.0);
    multiplyVectorAcc(A, x.data(), y.data());
    return y;
}

// ---------------------------------------------------------------- dodawanie

// Rekompresja U (a x k) * V (k x b): [P,S,Q] = svd(U), [P2,S2,Q2] = svd(V^T),
// U V = P S Q^T Q2 S2 P2^T; SVD rdzenia S Q^T Q2 S2 (k x k) daje przyblizenie o malym rzedzie.
inline NodePtr recompress(int t0, int t1, int s0, int s1, const Matrix& U, const Matrix& V, const Params& prm) {
    const int a = U.rows, b = V.cols, k = U.cols;
    if (k == 0) return zeroLeaf(t0, t1, s0, s1);
    const int ka = std::min(k, a), kb = std::min(k, b);
    if (k >= std::min(a, b)) {  // maly blok: taniej jedno SVD macierzy a x b niz trzy SVD czynnikow
        Matrix D = multiplyNaive(U, V);
        SVD f = truncatedSVD(D, std::min(a, b));
        int r = 0;
        const double thr = std::max(prm.eps, 1e-12 * f.sigma[0]);
        while (r < static_cast<int>(f.sigma.size()) && f.sigma[r] > thr && (prm.maxRank < 0 || r < prm.maxRank)) ++r;
        if (r == 0) return zeroLeaf(t0, t1, s0, s1);
        Matrix Un(a, r), Vn(r, b);
        for (int c = 0; c < r; ++c) {
            for (int i = 0; i < a; ++i) Un(i, c) = f.U(i, c);
            for (int j = 0; j < b; ++j) Vn(c, j) = f.sigma[c] * f.V(j, c);
        }
        g_flops += static_cast<unsigned long long>(r) * b;
        NodePtr leaf = makeLeaf(t0, t1, s0, s1, std::move(Un), std::move(Vn));
        leaf->sigma.assign(f.sigma.begin(), f.sigma.begin() + r);
        return leaf;
    }
    SVD f1 = truncatedSVD(U, ka);             // U = P1 diag(S1) Q1^T
    SVD f2 = truncatedSVD(transpose(V), kb);  // V^T = P2 diag(S2) Q2^T
    Matrix M = multiplyNaive(transpose(f1.V), f2.V);  // Q1^T Q2: ka x kb
    for (int i = 0; i < ka; ++i)
        for (int j = 0; j < kb; ++j) M(i, j) *= f1.sigma[i] * f2.sigma[j];
    g_flops += 2ull * ka * kb;
    SVD f3 = truncatedSVD(M, std::min(ka, kb));

    int r = 0;
    const double thr = std::max(prm.eps, 1e-12 * f3.sigma[0]);
    while (r < static_cast<int>(f3.sigma.size()) && f3.sigma[r] > thr && (prm.maxRank < 0 || r < prm.maxRank)) ++r;
    if (r == 0) return zeroLeaf(t0, t1, s0, s1);

    Matrix X(ka, r), W(r, kb);  // X = pierwsze r kolumn X rdzenia, W = diag(sigma) Y^T
    for (int c = 0; c < r; ++c) {
        for (int i = 0; i < ka; ++i) X(i, c) = f3.U(i, c);
        for (int j = 0; j < kb; ++j) W(c, j) = f3.sigma[c] * f3.V(j, c);
    }
    g_flops += static_cast<unsigned long long>(r) * kb;
    Matrix Un = multiplyNaive(f1.U, X);               // P1 X : a x r
    Matrix Vn = multiplyNaive(W, transpose(f2.U));    // W P2^T : r x b
    NodePtr leaf = makeLeaf(t0, t1, s0, s1, std::move(Un), std::move(Vn));
    leaf->sigma.assign(f3.sigma.begin(), f3.sigma.begin() + r);
    return leaf;
}

// DODAWANIE DWOCH SKOMPRESOWANYCH MACIERZY (te same wymiary i zakresy).
//   lisc + lisc : [U1 U2] [V1; V2] i rekompresja (SVD),
//   lisc + wezel: lisc ciety na podbloki, rekurencja po czterech cwiartkach,
//   zero + X    : kopia X.
inline NodePtr addH(const Node& A, const Node& B, const Params& prm) {
    if (A.t0 != B.t0 || A.t1 != B.t1 || A.s0 != B.s0 || A.s1 != B.s1)
        throw std::invalid_argument("addH: rozne wymiary macierzy");
    if (isZeroLeaf(A)) return clone(B);
    if (isZeroLeaf(B)) return clone(A);
    if (A.leaf() && B.leaf()) {
        const int a = A.t1 - A.t0, b = A.s1 - A.s0, k1 = A.rank, k2 = B.rank;
        Matrix U(a, k1 + k2), V(k1 + k2, b);  // [U1 U2], [V1; V2]
        for (int i = 0; i < a; ++i)
            for (int k = 0; k < k1; ++k) U(i, k) = A.U(i, k);
        for (int i = 0; i < a; ++i)
            for (int k = 0; k < k2; ++k) U(i, k1 + k) = B.U(i, k);
        for (int k = 0; k < k1; ++k)
            for (int j = 0; j < b; ++j) V(k, j) = A.V(k, j);
        for (int k = 0; k < k2; ++k)
            for (int j = 0; j < b; ++j) V(k1 + k, j) = B.V(k, j);
        return recompress(A.t0, A.t1, A.s0, A.s1, U, V, prm);
    }
    auto v = std::make_unique<Node>();
    v->t0 = A.t0, v->t1 = A.t1, v->s0 = A.s0, v->s1 = A.s1;
    for (auto [t0, t1] : splitRange(A.t0, A.t1))
        for (auto [s0, s1] : splitRange(A.s0, A.s1)) {
            Node ta, tb;
            v->sons.push_back(addH(*restrictTo(&A, t0, t1, s0, s1, ta), *restrictTo(&B, t0, t1, s0, s1, tb), prm));
        }
    return v;
}

// ---------------------------------------------------------------- mnozenie

// MNOZENIE DWOCH SKOMPRESOWANYCH MACIERZY: C = A B, A: m x k, B: k x n.
//   lisc * cokolwiek : A = U_A V_A, wiec C = U_A (V_A B); (V_A B) to iloczyn macierzy gestej
//                      i skompresowanej, wynik jest od razu liscmi o rzedzie rzedu A
//                      (analogicznie, gdy lisc jest drugim czynnikiem)
//   wezel * wezel    : C_ij = suma_l A_il B_lj (rekurencja), sumy dodajemy przez addH.
inline NodePtr multiplyH(const Node& A, const Node& B, const Params& prm) {
    if (A.s0 != B.t0 || A.s1 != B.t1) throw std::invalid_argument("multiplyH: niezgodne wymiary");
    const int t0 = A.t0, t1 = A.t1, s0 = B.s0, s1 = B.s1;
    if (isZeroLeaf(A) || isZeroLeaf(B)) return zeroLeaf(t0, t1, s0, s1);

    if (A.leaf() && B.leaf()) {  // U_A (V_A U_B) V_B, rzad = min(rzad A, rzad B)
        Matrix core = multiplyNaive(A.V, B.U);  // ra x rb
        if (A.rank <= B.rank) return makeLeaf(t0, t1, s0, s1, A.U, multiplyNaive(core, B.V));
        return makeLeaf(t0, t1, s0, s1, multiplyNaive(A.U, core), B.V);
    }
    if (A.leaf()) return makeLeaf(t0, t1, s0, s1, A.U, denseTimesH(A.V, B));
    if (B.leaf()) return makeLeaf(t0, t1, s0, s1, hTimesDense(A, B.U), B.V);

    auto v = std::make_unique<Node>();
    v->t0 = t0, v->t1 = t1, v->s0 = s0, v->s1 = s1;
    for (auto [i0, i1] : splitRange(t0, t1))
        for (auto [j0, j1] : splitRange(s0, s1)) {
            NodePtr acc;
            for (auto [l0, l1] : splitRange(A.s0, A.s1)) {
                Node ta, tb;
                NodePtr term = multiplyH(*restrictTo(&A, i0, i1, l0, l1, ta), *restrictTo(&B, l0, l1, j0, j1, tb), prm);
                acc = acc ? addH(*acc, *term, prm) : std::move(term);
            }
            v->sons.push_back(std::move(acc));
        }
    return v;
}
