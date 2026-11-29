#include "keel/interp.h"

#include "keel/arena.h"
#include "keel/math.h"

namespace keel::interp {

Error aveknt(ArrayRef<f64> t, i32 k, MutArrayRef<f64> out) noexcept {
    const usize n = t.size();
    if (k < 2 || as<usize>(k) > n) return ErrorCode::InvalidArgument;
    const usize m = n - as<usize>(k);
    if (out.size() < m) return ErrorCode::InvalidArgument;
    if (m == 0) return Error::ok();
    const f64 inv = 1.0 / as<f64>(k - 1);
    const usize ku = as<usize>(k);
    for (usize i = 0; i < m; ++i) {
        f64 sum = 0.0;
        for (usize j = 1; j < ku; ++j) sum += t[i + j];
        out[i] = sum * inv;
    }
    return Error::ok();
}

Error augknt(ArrayRef<f64> knots, i32 k, MutArrayRef<f64> out) noexcept {
    const usize n = knots.size();
    if (k < 1 || n < 2) return ErrorCode::InvalidArgument;
    const usize ku = as<usize>(k);
    const usize extra = 2 * (ku - 1);
    if (extra > Limits<usize>::kMax - n) return ErrorCode::InvalidArgument;
    const usize out_n = n + extra;
    if (out.size() < out_n) return ErrorCode::InvalidArgument;
    const f64 first = knots[0];
    const f64 last = knots[n - 1];
    usize idx = 0;
    for (usize i = 0; i < ku; ++i) out[idx++] = first;
    for (usize i = 1; i + 1 < n; ++i) out[idx++] = knots[i];
    for (usize i = 0; i < ku; ++i) out[idx++] = last;
    return Error::ok();
}

Result<Array<f64>> brk2knt(ArrayRef<f64> breaks, ArrayRef<usize> mults, Allocator* alloc) {
    const usize n = breaks.size();
    if (mults.size() != n) return ErrorCode::InvalidArgument;
    usize total = 0;
    for (usize i = 0; i < n; ++i) {
        if (mults[i] > Limits<usize>::kMax - total) return ErrorCode::InvalidArgument;
        total += mults[i];
    }
    Array<f64> out_knots(total, alloc);
    usize idx = 0;
    for (usize i = 0; i < n; ++i) {
        const usize mi = mults[i];
        const f64 bi = breaks[i];
        for (usize j = 0; j < mi; ++j) out_knots[idx++] = bi;
    }
    return out_knots;
}

KnotBreaks knt2brk(ArrayRef<f64> knots, Allocator* alloc) {
    KnotBreaks res{Array<f64>(alloc), Array<usize>(alloc)};
    const usize n = knots.size();
    if (n == 0) return res;
    f64 cur = knots[0];
    usize cnt = 1;
    for (usize i = 1; i < n; ++i) {
        const f64 ki = knots[i];
        if (ki == cur) {
            ++cnt;
        } else {
            res.breaks.push_back(cur);
            res.mults.push_back(cnt);
            cur = ki;
            cnt = 1;
        }
    }
    res.breaks.push_back(cur);
    res.mults.push_back(cnt);
    return res;
}

Error ppval_nd(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim, ArrayRef<f64> xq,
               MutMatRef<f64> out) noexcept {
    if (breaks.size() < 2 || dim == 0) return ErrorCode::InvalidArgument;
    const usize pieces = breaks.size() - 1;
    const usize order = coefs.cols();
    if (order == 0 || dim > Limits<usize>::kMax / pieces) return ErrorCode::InvalidArgument;
    const usize rows = dim * pieces;
    if (coefs.rows() != rows || !is_strictly_increasing(breaks)) {
        return ErrorCode::InvalidArgument;
    }
    const usize nq = xq.size();
    if (nq == 0) return Error::ok();
    if (out.rows() != dim || out.cols() != nq) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < nq; ++i) {
        const f64 xi = xq[i];
        if (is_nan(xi)) {
            for (usize r = 0; r < dim; ++r) {
                out(r, i) = Limits<f64>::quiet_nan();
            }
            continue;
        }
        usize j = 0;
        if (xi <= breaks[0]) {
            j = 0;
        } else if (xi >= breaks[pieces]) {
            j = pieces - 1;
        } else {
            usize lo = 0;
            usize hi = pieces - 1;
            while (lo < hi) {
                const usize mid = lo + (hi - lo + 1) / 2;
                if (breaks[mid] <= xi) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            j = lo;
        }
        const f64 u = xi - breaks[j];
        for (usize r = 0; r < dim; ++r) {
            const usize row = r + j * dim;
            f64 y = coefs(row, 0);
            for (usize m = 1; m < order; ++m) {
                y = y * u + coefs(row, m);
            }
            out(r, i) = y;
        }
    }
    return Error::ok();
}

Error pp_deriv_into(MatRef<f64> coefs, i32 deriv_order, MutMatRef<f64> out_coefs) noexcept {
    const usize rows = coefs.rows();
    const usize order = coefs.cols();
    if (rows == 0 || order == 0 || deriv_order < 0) return ErrorCode::InvalidArgument;
    const usize out_order = pp_deriv_order(order, deriv_order);
    if (out_coefs.rows() != rows || out_coefs.cols() != out_order) {
        return ErrorCode::InvalidArgument;
    }

    if (deriv_order == 0) {
        for (usize m = 0; m < order; ++m) {
            for (usize r = 0; r < rows; ++r) out_coefs(r, m) = coefs(r, m);
        }
        return Error::ok();
    }
    if (as<usize>(deriv_order) >= order) {
        for (usize r = 0; r < rows; ++r) out_coefs(r, 0) = 0.0;
        return Error::ok();
    }

    const usize d_ord = as<usize>(deriv_order);
    for (usize m = 0; m < out_order; ++m) {
        f64 factor = 1.0;
        const usize deg = order - 1 - m;
        for (usize s = 0; s < d_ord; ++s) {
            factor *= as<f64>(deg - s);
        }
        for (usize r = 0; r < rows; ++r) {
            out_coefs(r, m) = coefs(r, m) * factor;
        }
    }
    return Error::ok();
}

Result<PpDerivResult> pp_deriv(MatRef<f64> coefs, i32 deriv_order, Allocator* alloc) {
    const usize rows = coefs.rows();
    const usize order = coefs.cols();
    if (rows == 0 || order == 0 || deriv_order < 0) return ErrorCode::InvalidArgument;
    const usize out_order = pp_deriv_order(order, deriv_order);
    if (rows > Limits<usize>::kMax / out_order) return ErrorCode::InvalidArgument;

    PpDerivResult res{Array<f64>(rows * out_order, 0.0, alloc), rows, out_order};
    KEEL_TRY(pp_deriv_into(coefs, deriv_order,
                           MutMatRef<f64>(MutArrayRef<f64>(res.coefs), rows, out_order)));
    return res;
}

Error pp_integ(ArrayRef<f64> breaks, MatRef<f64> coefs, MutMatRef<f64> out_coefs) noexcept {
    return pp_integ(breaks, coefs, 1, out_coefs);
}

Error pp_integ(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim,
               MutMatRef<f64> out_coefs) noexcept {
    if (breaks.size() < 2 || dim == 0) return ErrorCode::InvalidArgument;
    const usize pieces = breaks.size() - 1;
    const usize order = coefs.cols();
    if (order == 0 || order == Limits<usize>::kMax || dim > Limits<usize>::kMax / pieces) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = dim * pieces;
    const usize new_order = order + 1;
    if (coefs.rows() != rows || out_coefs.rows() != rows || out_coefs.cols() != new_order ||
        !is_strictly_increasing(breaks)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize r = 0; r < dim; ++r) {
        f64 prev_const = 0.0;
        for (usize j = 0; j < pieces; ++j) {
            const usize row = r + j * dim;
            for (usize m = 0; m < order; ++m) {
                out_coefs(row, m) = coefs(row, m) / as<f64>(order - m);
            }
            out_coefs(row, order) = prev_const;
            const f64 h = breaks[j + 1] - breaks[j];
            f64 y = out_coefs(row, 0);
            for (usize m = 1; m < order; ++m) {
                y = y * h + out_coefs(row, m);
            }
            prev_const += y * h;
        }
    }
    return Error::ok();
}

} // namespace keel::interp
