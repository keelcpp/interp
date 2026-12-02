#pragma once

#include "keel/array.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::interp {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::as;
using keel::Error;
using keel::f64;
using keel::i32;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::u8;
using keel::usize;
using keel::VolRef;

// ============================================================================
// 1. Grid Validation Helpers
// ============================================================================

/// Returns true iff grid[i] > grid[i-1] for all i = 1..n-1 and all elements are finite.
[[nodiscard]] bool is_strictly_increasing(ArrayRef<f64> grid) noexcept;

/// Returns true iff grid spacing is uniform within relative tolerance 1e-10.
[[nodiscard]] bool is_uniform_grid(ArrayRef<f64> grid) noexcept;

// ============================================================================
// 2. 1D Interpolation
// ============================================================================

enum class Interp1Method : u8 {
    Linear = 0,
    Nearest = 1,
    Previous = 2,
    Next = 3,
    Spline = 4,
    Pchip = 5,
    Makima = 6,
    Cubic = 7, // Keys cubic convolution on uniform grid, spline fallback otherwise
};

enum class ExtrapMode : u8 {
    Default = 0,  // Spline/Pchip/Makima extrapolate; other methods yield NaN out-of-range
    Method = 1,   // Extrapolate using the method
    Constant = 2, // Fill out-of-range queries with `extrap_val`
};

struct Interp1Options {
    Interp1Method method = Interp1Method::Linear;
    ExtrapMode extrap = ExtrapMode::Default;
    f64 extrap_val = 0.0;
};

/// 1D interpolation on strictly increasing knots `x` (length >= 2) and values `y`.
/// Writes `xq.size()` interpolated values into `out`.
[[nodiscard]] Error interp1(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> xq, MutArrayRef<f64> out,
                            Allocator* alloc = nullptr);

[[nodiscard]] Error interp1(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> xq,
                            const Interp1Options& opts, MutArrayRef<f64> out,
                            Allocator* alloc = nullptr);

// ============================================================================
// 3. Piecewise Polynomial Builders & Evaluation (PP-Form)
// ============================================================================

/// Builds not-a-knot cubic spline coefficients in column-major `coefs` of shape `(pieces x 4)`,
/// where `pieces = x.size() - 1` and piece `i` evaluates `a*u^3 + b*u^2 + c*u + d` for `u = xq - x[i]`.
[[nodiscard]] Error spline_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                                    Allocator* alloc = nullptr);

/// Builds shape-preserving PCHIP cubic coefficients in column-major `coefs` of shape `(pieces x 4)`.
[[nodiscard]] Error pchip_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                                   Allocator* alloc = nullptr);

/// Builds Modified Akima (makima) cubic coefficients in column-major `coefs` of shape `(pieces x 4)`.
[[nodiscard]] Error makima_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                                    Allocator* alloc = nullptr);

/// Evaluates a 1D piecewise polynomial with `breaks` (length `pieces + 1`) and column-major
/// `coefs` of shape `(pieces x order)` (highest power first) at query points `xq`.
[[nodiscard]] Error ppval(ArrayRef<f64> breaks, MatRef<f64> coefs, ArrayRef<f64> xq,
                          MutArrayRef<f64> out) noexcept;

// ============================================================================
// 4. 2D & 3D Gridded Interpolation
// ============================================================================

enum class Interp2Method : u8 {
    Linear = 0,
    Nearest = 1,
    Cubic = 2,  // Keys bicubic convolution (requires uniform grid and rows,cols >= 3)
    Spline = 3, // Separable tensor-product not-a-knot cubic spline
};

enum class Interp3Method : u8 {
    Linear = 0,
    Nearest = 1,
};

/// 2D pointwise gridded interpolation on column-major `v` of shape `(rows x cols)` (`meshgrid`
/// convention: `v(row, col)` samples `(x_grid[col], y_grid[row])`, with `x_grid.size() == cols`
/// and `y_grid.size() == rows`).
[[nodiscard]] Error interp2_pointwise(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                      ArrayRef<f64> xq, ArrayRef<f64> yq, MutArrayRef<f64> out,
                                      Allocator* alloc = nullptr);

[[nodiscard]] Error interp2_pointwise(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                      ArrayRef<f64> xq, ArrayRef<f64> yq, Interp2Method method,
                                      MutArrayRef<f64> out, Allocator* alloc = nullptr);

/// 2D grid-expanded interpolation: evaluates at every `(xq_cols[col], yq_rows[row])` into
/// column-major `out` of shape `(yq_rows.size() x xq_cols.size())`.
[[nodiscard]] Error interp2_grid(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                 ArrayRef<f64> xq_cols, ArrayRef<f64> yq_rows, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);

[[nodiscard]] Error interp2_grid(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                 ArrayRef<f64> xq_cols, ArrayRef<f64> yq_rows, Interp2Method method,
                                 MutMatRef<f64> out, Allocator* alloc = nullptr);

/// 3D pointwise gridded interpolation on column-major `v` of shape `(rows x cols x pages)`
/// (`meshgrid` convention: `v(row, col, page)` samples `(x_grid[col], y_grid[row], z_grid[page])`,
/// with `x_grid.size() == cols`, `y_grid.size() == rows`, `z_grid.size() == pages`).
[[nodiscard]] Error interp3_pointwise(VolRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                      ArrayRef<f64> z_grid, ArrayRef<f64> xq, ArrayRef<f64> yq,
                                      ArrayRef<f64> zq, MutArrayRef<f64> out) noexcept;

[[nodiscard]] Error interp3_pointwise(VolRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                      ArrayRef<f64> z_grid, ArrayRef<f64> xq, ArrayRef<f64> yq,
                                      ArrayRef<f64> zq, Interp3Method method,
                                      MutArrayRef<f64> out) noexcept;

// ============================================================================
// 5. B-Spline Knot Utilities & Piecewise Polynomial Calculus
// ============================================================================

struct KnotBreaks {
    Array<f64> breaks;
    Array<usize> mults;

    KnotBreaks() noexcept = default;
    explicit KnotBreaks(Allocator* alloc) noexcept : breaks(alloc), mults(alloc) {}
};

struct PpDerivResult {
    Array<f64> coefs;
    usize rows = 0;
    usize order = 0;

    PpDerivResult() noexcept = default;
    explicit PpDerivResult(Allocator* alloc) noexcept : coefs(alloc) {}
    PpDerivResult(Array<f64> coefs_in, usize rows_in, usize order_in) noexcept
        : coefs(keel::move(coefs_in)), rows(rows_in), order(order_in) {}

    [[nodiscard]] MatRef<f64> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(coefs.as_ref(), rows, order);
    }
};

/// Greville knot averages: `out[i] = mean(t[i+1 .. i+k-1])` for `i = 0 .. t.size() - k - 1`.
/// Requires `2 <= k <= t.size()` and `out.size() >= t.size() - k`.
[[nodiscard]] Error aveknt(ArrayRef<f64> t, i32 k, MutArrayRef<f64> out) noexcept;

/// Augments knot sequence by replicating first and last knots to multiplicity `k`
/// (`out.size()` must be at least `knots.size() + 2 * (k - 1)`).
[[nodiscard]] Error augknt(ArrayRef<f64> knots, i32 k, MutArrayRef<f64> out) noexcept;

/// Expands breakpoints and multiplicities into a repeated knot sequence.
[[nodiscard]] Result<Array<f64>> brk2knt(ArrayRef<f64> breaks, ArrayRef<usize> mults,
                                         Allocator* alloc = nullptr);

/// Compresses a knot sequence into run-length encoded breakpoints and multiplicities.
[[nodiscard]] KnotBreaks knt2brk(ArrayRef<f64> knots, Allocator* alloc = nullptr);

/// Evaluates a `dim`-valued piecewise polynomial (`coefs` of shape `(dim * pieces) x order`,
/// highest power first, `breaks` of length `pieces + 1`) at query points `xq` into
/// column-major `out` of shape `(dim x xq.size())`.
[[nodiscard]] Error ppval_nd(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim, ArrayRef<f64> xq,
                             MutMatRef<f64> out) noexcept;

/// Computes the output polynomial order when differentiating a PP of `order` `deriv_order` times.
[[nodiscard]] constexpr usize pp_deriv_order(usize order, i32 deriv_order) noexcept {
    if (order == 0 || deriv_order < 0) return 0;
    const usize d = as<usize>(deriv_order);
    return (d >= order) ? 1 : (order - d);
}

/// Differentiates a piecewise polynomial `coefs` of shape `(rows x order)` `deriv_order` times (>= 0)
/// into preallocated `out_coefs` of shape `(rows x pp_deriv_order(order, deriv_order))`.
[[nodiscard]] Error pp_deriv_into(MatRef<f64> coefs, i32 deriv_order,
                                  MutMatRef<f64> out_coefs) noexcept;

/// Differentiates a piecewise polynomial `coefs` of shape `(rows x order)` `deriv_order` times (>= 0).
[[nodiscard]] Result<PpDerivResult> pp_deriv(MatRef<f64> coefs, i32 deriv_order,
                                             Allocator* alloc = nullptr);

/// Integrates a 1D piecewise polynomial (`dim = 1`) across `breaks` with zero constant at `breaks[0]`.
/// Writes column-major `pieces x (order + 1)` into `out_coefs`.
[[nodiscard]] Error pp_integ(ArrayRef<f64> breaks, MatRef<f64> coefs,
                             MutMatRef<f64> out_coefs) noexcept;

/// Integrates a `dim`-valued piecewise polynomial with continuity across `breaks` and zero constant
/// at `breaks[0]`. Writes column-major `(dim * pieces) x (order + 1)` into `out_coefs`.
[[nodiscard]] Error pp_integ(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim,
                             MutMatRef<f64> out_coefs) noexcept;

} // namespace stem::interp
