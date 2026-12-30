// What Accelerate's LU and Cholesky return for a matrix with a row that is almost empty.
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

struct Answer {
    int status;
    double x[2];
};

static Answer solve(double a, double off, bool cholesky, bool refactor) {
    long starts[] = {0, 2, 4};
    int rows[] = {0, 1, 0, 1};
    double values[] = {a, off, off, 10.0};
    double first[] = {1.0, off, off, 10.0};
    long lower_starts[] = {0, 2, 3};
    int lower_rows[] = {0, 1, 1};
    double lower[] = {a, off, 10.0};
    double lower_first[] = {1.0, off, 10.0};
    SparseAttributes_t attributes{};
    attributes.kind = cholesky ? SparseSymmetric : SparseOrdinary;
    attributes.triangle = SparseLowerTriangle;
    SparseMatrixStructure structure = {.rowCount = 2,
                                       .columnCount = 2,
                                       .columnStarts = cholesky ? lower_starts : starts,
                                       .rowIndices = cholesky ? lower_rows : rows,
                                       .attributes = attributes,
                                       .blockSize = 1};
    SparseMatrix_Double matrix = {.structure = structure, .data = cholesky ? lower : values};
    SparseMatrix_Double before = {.structure = structure, .data = cholesky ? lower_first : first};
    const auto kind = cholesky ? SparseFactorizationCholesky : SparseFactorizationLU;
    SparseOpaqueFactorization_Double factors = SparseFactor(kind, refactor ? before : matrix);
    if (refactor) {
        SparseRefactor(matrix, &factors);
    }
    Answer answer{static_cast<int>(factors.status), {-0.093, 3000.0}};
    if (factors.status == SparseStatusOK) {
        DenseVector_Double b = {.count = 2, .data = answer.x};
        SparseSolve(factors, b);
        SparseCleanup(factors);
    }
    return answer;
}

int main() {
    for (const bool cholesky : {false, true}) {
        for (const bool refactor : {false, true}) {
            for (const bool joined : {false, true}) {
                std::printf("%s%s%s\n", cholesky ? "Cholesky" : "LU", refactor ? ", refactorized" : "",
                            joined ? ", joined" : "");
                for (int power = 0; power <= 100; power += (power < 24 ? 2 : 12)) {
                    const double a = 3.0 * std::pow(10.0, -power);
                    const double off = joined ? -0.5 * a : 0.0;
                    const Answer got = solve(a, off, cholesky, refactor);
                    const double r0 = std::abs(a * got.x[0] + off * got.x[1] + 0.093);
                    const double r1 = std::abs(off * got.x[0] + 10.0 * got.x[1] - 3000.0);
                    const double largest = std::max(std::abs(got.x[0]), std::abs(got.x[1]));
                    const double whole = std::max(r0, r1) / (10.0 * largest + 3000.0);
                    const double by_row =
                        std::max(r0 / (std::abs(a * got.x[0]) + std::abs(off * got.x[1]) + 0.093),
                                 r1 / (std::abs(off * got.x[0]) + std::abs(10.0 * got.x[1]) + 3000.0));
                    std::printf("  a %.1e status %d x %.6e exact %.6e other %.6e whole %.1e by row %.1e\n", a,
                                got.status, got.x[0], -0.093 / a, got.x[1], whole, by_row);
                }
            }
        }
    }
}
