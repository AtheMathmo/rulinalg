use matrix::{Matrix, BaseMatrix, BaseMatrixMut};
use matrix::{back_substitution};
use matrix::PermutationMatrix;
use vector::Vector;
use error::{Error, ErrorKind};

use std::any::{Any, TypeId};
use std::cmp;

use libnum::{Float, Zero, One};

use matrix::decomposition::Decomposition;

/// Result of unpacking an instance of
/// [PartialPivLu](struct.PartialPivLu.html).
#[derive(Debug, Clone)]
pub struct LUP<T> {
    /// The lower triangular matrix in the decomposition.
    pub l: Matrix<T>,
    /// The upper triangular matrix in the decomposition.
    pub u: Matrix<T>,
    /// The permutation matrix in the decomposition.
    pub p: PermutationMatrix<T>
}

/// LU decomposition with partial pivoting.
///
/// For any square matrix A, there exist a permutation matrix
/// `P`, a lower triangular matrix `L` and an upper triangular
/// matrix `U` such that
///
/// ```text
/// PA = LU.
/// ```
///
/// However, due to the way partial pivoting algorithms work,
/// LU decomposition with partial pivoting is in general
/// *only numerically stable for well-conditioned invertible matrices*.
///
/// That said, partial pivoting is sufficient in the vast majority
/// of practical applications, and it is also the fastest of the
/// pivoting schemes in existence.
///
///
/// # Applications
///
/// Given a matrix `x`, computing the LU(P) decomposition is simple:
///
/// ```
/// use rulinalg::matrix::decomposition::{PartialPivLu, LUP, Decomposition};
/// use rulinalg::matrix::Matrix;
///
/// let x = Matrix::<f64>::identity(4);
///
/// // The matrix is consumed and its memory
/// // re-purposed for the decomposition
/// let lu = PartialPivLu::decompose(x).expect("Matrix is invertible.");
///
/// // See below for applications
/// // ...
///
/// // The factors L, U and P can be obtained by unpacking the
/// // decomposition, for example by destructuring as seen here
/// let LUP { l, u, p } = lu.unpack();
///
/// ```
///
/// ## Solving linear systems
///
/// Arguably the most common use case of LU decomposition
/// is the computation of solutions to (multiple) linear systems
/// that share the same coefficient matrix.
///
/// ```
/// # #[macro_use] extern crate rulinalg;
/// # use rulinalg::matrix::decomposition::PartialPivLu;
/// # use rulinalg::matrix::Matrix;
/// # fn main() {
/// # let x = Matrix::identity(4);
/// # let lu = PartialPivLu::decompose(x).unwrap();
/// let b = vector![3.0, 4.0, 2.0, 1.0];
/// let y = lu.solve(b)
///           .expect("Matrix is invertible.");
/// assert_vector_eq!(y, vector![3.0, 4.0, 2.0, 1.0], comp = float);
///
/// // We can efficiently solve multiple such systems
/// let c = vector![0.0, 0.0, 0.0, 0.0];
/// let z = lu.solve(c).unwrap();
/// assert_vector_eq!(z, vector![0.0, 0.0, 0.0, 0.0], comp = float);
/// # }
/// ```
///
/// ## Computing the inverse of a matrix
///
/// The LU decomposition provides a convenient way to obtain
/// the inverse of the decomposed matrix. However, please keep
/// in mind that explicitly computing the inverse of a matrix
/// is *usually* a bad idea. In many cases, one might instead simply
/// solve multiple systems using `solve`.
///
/// For example, a common misconception is that when one needs
/// to solve multiple linear systems `Ax = b` for different `b`,
/// one should pre-compute the inverse of the matrix for efficiency.
/// In fact, this is practically never a good idea! A far more efficient
/// and accurate method is to perform the LU decomposition once, and
/// then solve each system as shown in the examples of the previous
/// subsection.
///
/// That said, there are definitely cases where an explicit inverse is
/// needed. In these cases, the inverse can easily be obtained
/// through the `inverse()` method.
///
/// # Computing the determinant of a matrix
///
/// Once the LU decomposition has been obtained, computing
/// the determinant of the decomposed matrix is a very cheap
/// operation.
///
/// ```
/// # #[macro_use] extern crate rulinalg;
/// # use rulinalg::matrix::decomposition::PartialPivLu;
/// # use rulinalg::matrix::Matrix;
/// # fn main() {
/// # let x = Matrix::<f64>::identity(4);
/// # let lu = PartialPivLu::decompose(x).unwrap();
/// assert_eq!(lu.det(), 1.0);
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct PartialPivLu<T> {
    lu: Matrix<T>,
    p: PermutationMatrix<T>
}

impl<T: Clone + One + Zero> Decomposition for PartialPivLu<T> {
    type Factors = LUP<T>;

    fn unpack(self) -> LUP<T> {
        use internal_utils::nullify_lower_triangular_part;
        let l = unit_lower_triangular_part(&self.lu);
        let mut u = self.lu;
        nullify_lower_triangular_part(&mut u);

        LUP {
            l: l,
            u: u,
            p: self.p
        }
    }
}

impl<T: 'static + Float> PartialPivLu<T> {
    /// Performs the decomposition.
    ///
    /// # Panics
    ///
    /// The matrix must be square.
    ///
    /// # Errors
    ///
    /// An error will be returned if the matrix
    /// is singular to working precision (badly conditioned).
    pub fn decompose(matrix: Matrix<T>) -> Result<Self, Error> {
        let n = matrix.cols;
        assert!(matrix.rows == n, "Matrix must be square for LU decomposition.");
        let mut lu = matrix;
        let mut p = PermutationMatrix::identity(n);

        if n > LU_BLOCK_SIZE {
            return decompose_blocked(lu, p);
        }

        for index in 0..n {
            let (curr_max_idx, curr_max_abs) = find_pivot_in_col(&lu.data, n, index);
            if curr_max_abs < T::epsilon() {
                return Err(Error::new(ErrorKind::DivByZero,
                    "The matrix is too ill-conditioned for
                     LU decomposition with partial pivoting."));
            }

            if curr_max_idx != index {
                lu.swap_rows(index, curr_max_idx);
                p.swap_rows(index, curr_max_idx);
            }

            gaussian_elimination(&mut lu, index);
        }
        Ok(PartialPivLu {
            lu: lu,
            p: p.inverse()
        })
    }
}

/// Panel width for right-looking blocked LU decomposition.
/// Chosen so an 8-column `f64` (or 16-column `f32`) packed `U12` strip occupies
/// `32 * 8 * 8 = 2048` bytes on the stack, well inside L1D without conflict misses.
const LU_BLOCK_SIZE: usize = 32;

/// Finds the row index `>= index` with maximum absolute value in column `index`,
/// preserving exact first-maximum tie breaking (`>`).
#[inline]
fn find_pivot_in_col<T: Float>(data: &[T], n: usize, index: usize) -> (usize, T) {
    let mut curr_max_idx = index;
    let mut curr_max_abs = data[index * n + index].abs();

    for i in (index + 1)..n {
        let val_abs = data[i * n + index].abs();
        if val_abs > curr_max_abs {
            curr_max_abs = val_abs;
            curr_max_idx = i;
        }
    }
    (curr_max_idx, curr_max_abs)
}

/// Right-looking panel-blocked LU decomposition with partial pivoting.
/// Preserves the exact IEEE-754 multiply-subtract order of unblocked LU
/// (`a[i, j] = a[i, j] - l[i, p] * u[p, j]` for `p = 0..min(i, j)`).
fn decompose_blocked<T: 'static + Float>(
    mut lu: Matrix<T>,
    mut p: PermutationMatrix<T>,
) -> Result<PartialPivLu<T>, Error> {
    let n = lu.cols;
    let mut j0 = 0;

    while j0 < n {
        let j1 = cmp::min(j0 + LU_BLOCK_SIZE, n);

        // Factor the current vertical panel [j0..n, j0..j1].
        for index in j0..j1 {
            let (curr_max_idx, curr_max_abs) = find_pivot_in_col(&lu.data, n, index);
            if curr_max_abs < T::epsilon() {
                return Err(Error::new(ErrorKind::DivByZero,
                    "The matrix is too ill-conditioned for
                     LU decomposition with partial pivoting."));
            }

            if curr_max_idx != index {
                lu.swap_rows(index, curr_max_idx);
                p.swap_rows(index, curr_max_idx);
            }

            elim_submatrix(&mut lu.data, n, index, index + 1, n, index + 1, j1, true);
        }

        if j1 < n {
            // Solve L11 * U12 = A12 in place for rows j0..j1, cols j1..n.
            for k in j0..j1 {
                elim_submatrix(&mut lu.data, n, k, k + 1, j1, j1, n, false);
            }

            // Update trailing submatrix A22 <- A22 - L21 * U12 in exact p-order.
            sub_gemm_panel(&mut lu.data, n, j0, j1);
        }

        j0 = j1;
    }

    Ok(PartialPivLu {
        lu: lu,
        p: p.inverse()
    })
}

/// Applies row elimination `row[j] = row[j] - mult * piv_row[j]` for rows
/// `row_start..row_end` and columns `col_start..col_end`.
/// When `divide_pivot` is true, computes and stores `mult = row[piv_row] / piv_val`;
/// otherwise reads the precomputed multiplier `row[piv_row]`.
fn elim_submatrix<T: 'static + Float>(
    data: &mut [T],
    cols: usize,
    piv_row: usize,
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
    divide_pivot: bool,
) {
    if row_start >= row_end {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let s = unsafe {
                    ::std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut f64, data.len())
                };
                unsafe {
                    elim_submatrix_avx2_f64(
                        s, cols, piv_row, row_start, row_end, col_start, col_end, divide_pivot,
                    );
                }
                return;
            } else if TypeId::of::<T>() == TypeId::of::<f32>() {
                let s = unsafe {
                    ::std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut f32, data.len())
                };
                unsafe {
                    elim_submatrix_avx2_f32(
                        s, cols, piv_row, row_start, row_end, col_start, col_end, divide_pivot,
                    );
                }
                return;
            }
        }
    }

    elim_submatrix_generic(
        data, cols, piv_row, row_start, row_end, col_start, col_end, divide_pivot,
    );
}

/// Computes `A22 <- A22 - L21 * U12` in place in exact sequential `p = 0..jb`
/// multiply-subtract order using register-blocked tiles.
fn sub_gemm_panel<T: 'static + Float>(data: &mut [T], n: usize, j0: usize, j1: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let s = unsafe {
                    ::std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut f64, data.len())
                };
                unsafe { sub_gemm_panel_avx2_f64(s, n, j0, j1); }
                return;
            } else if TypeId::of::<T>() == TypeId::of::<f32>() {
                let s = unsafe {
                    ::std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut f32, data.len())
                };
                unsafe { sub_gemm_panel_avx2_f32(s, n, j0, j1); }
                return;
            }
        }
    }
    sub_gemm_panel_generic(data, n, j0, j1);
}

#[cfg(target_arch = "x86_64")]
macro_rules! impl_avx2_lu_kernels {
    (
        $ty:ty, $zero:expr, $lanes:expr, $strip:expr,
        $elim_fn:ident, $gemm_fn:ident,
        $set1:ident, $broadcast:ident, $loadu:ident, $storeu:ident, $mul:ident, $sub:ident
    ) => {
        /// AVX2 4-row elimination kernel preserving exact non-FMA IEEE-754 order.
        #[target_feature(enable = "avx2")]
        unsafe fn $elim_fn(
            data: &mut [$ty],
            cols: usize,
            piv_row: usize,
            row_start: usize,
            row_end: usize,
            col_start: usize,
            col_end: usize,
            divide_pivot: bool,
        ) {
            use std::arch::x86_64::*;

            assert!(piv_row < row_start && row_end * cols <= data.len());
            assert!(piv_row < cols && col_start <= col_end && col_end <= cols);

            let base = data.as_mut_ptr();
            let piv_val = *base.offset((piv_row * cols + piv_row) as isize);
            let piv_ptr = base.offset((piv_row * cols + col_start) as isize) as *const $ty;
            let tail_len = col_end - col_start;

            let mut i = row_start;
            while i + 4 <= row_end {
                let r0 = base.offset((i * cols) as isize);
                let r1 = base.offset(((i + 1) * cols) as isize);
                let r2 = base.offset(((i + 2) * cols) as isize);
                let r3 = base.offset(((i + 3) * cols) as isize);

                let (m0, m1, m2, m3) = if divide_pivot {
                    let m0 = *r0.offset(piv_row as isize) / piv_val;
                    let m1 = *r1.offset(piv_row as isize) / piv_val;
                    let m2 = *r2.offset(piv_row as isize) / piv_val;
                    let m3 = *r3.offset(piv_row as isize) / piv_val;
                    *r0.offset(piv_row as isize) = m0;
                    *r1.offset(piv_row as isize) = m1;
                    *r2.offset(piv_row as isize) = m2;
                    *r3.offset(piv_row as isize) = m3;
                    (m0, m1, m2, m3)
                } else {
                    (
                        *r0.offset(piv_row as isize),
                        *r1.offset(piv_row as isize),
                        *r2.offset(piv_row as isize),
                        *r3.offset(piv_row as isize),
                    )
                };

                let d0 = r0.offset(col_start as isize);
                let d1 = r1.offset(col_start as isize);
                let d2 = r2.offset(col_start as isize);
                let d3 = r3.offset(col_start as isize);

                let vm0 = $set1(m0);
                let vm1 = $set1(m1);
                let vm2 = $set1(m2);
                let vm3 = $set1(m3);

                let mut j = 0;
                while j + $lanes <= tail_len {
                    let p = $loadu(piv_ptr.offset(j as isize));
                    let v0 = $loadu(d0.offset(j as isize));
                    let v1 = $loadu(d1.offset(j as isize));
                    let v2 = $loadu(d2.offset(j as isize));
                    let v3 = $loadu(d3.offset(j as isize));
                    $storeu(d0.offset(j as isize), $sub(v0, $mul(vm0, p)));
                    $storeu(d1.offset(j as isize), $sub(v1, $mul(vm1, p)));
                    $storeu(d2.offset(j as isize), $sub(v2, $mul(vm2, p)));
                    $storeu(d3.offset(j as isize), $sub(v3, $mul(vm3, p)));
                    j += $lanes;
                }
                while j < tail_len {
                    let p = *piv_ptr.offset(j as isize);
                    *d0.offset(j as isize) = *d0.offset(j as isize) - m0 * p;
                    *d1.offset(j as isize) = *d1.offset(j as isize) - m1 * p;
                    *d2.offset(j as isize) = *d2.offset(j as isize) - m2 * p;
                    *d3.offset(j as isize) = *d3.offset(j as isize) - m3 * p;
                    j += 1;
                }
                i += 4;
            }

            while i < row_end {
                let r = base.offset((i * cols) as isize);
                let m = if divide_pivot {
                    let m = *r.offset(piv_row as isize) / piv_val;
                    *r.offset(piv_row as isize) = m;
                    m
                } else {
                    *r.offset(piv_row as isize)
                };
                let d = r.offset(col_start as isize);
                let vm = $set1(m);
                let mut j = 0;
                while j + $lanes <= tail_len {
                    let p = $loadu(piv_ptr.offset(j as isize));
                    let v = $loadu(d.offset(j as isize));
                    $storeu(d.offset(j as isize), $sub(v, $mul(vm, p)));
                    j += $lanes;
                }
                while j < tail_len {
                    *d.offset(j as isize) = *d.offset(j as isize) - m * *piv_ptr.offset(j as isize);
                    j += 1;
                }
                i += 1;
            }
        }

        /// AVX2 4 x (2*lanes) register-blocked trailing update `A22 -= L21 * U12`
        /// with a 2 KB stack-packed `U12` strip to avoid power-of-two L1 conflicts.
        /// Preserves exact sequential non-FMA IEEE-754 `p = 0..jb` order.
        #[target_feature(enable = "avx2")]
        unsafe fn $gemm_fn(data: &mut [$ty], n: usize, j0: usize, j1: usize) {
            use std::arch::x86_64::*;

            assert!(j0 <= j1 && j1 <= n);
            assert!(j1 - j0 <= LU_BLOCK_SIZE);
            assert!(data.len() >= n * n);

            let jb = j1 - j0;
            let rem = n - j1;
            let base = data.as_mut_ptr();
            let u_base = base.offset((j0 * n + j1) as isize) as *const $ty;

            let mut u_pack = [$zero; LU_BLOCK_SIZE * $strip];
            let mut c = 0;
            while c + $strip <= rem {
                let mut src = u_base.offset(c as isize);
                let mut dst = u_pack.as_mut_ptr();
                for _ in 0..jb {
                    $storeu(dst, $loadu(src));
                    $storeu(dst.offset($lanes as isize), $loadu(src.offset($lanes as isize)));
                    src = src.offset(n as isize);
                    dst = dst.offset($strip as isize);
                }

                let mut i = j1;
                while i + 4 <= n {
                    let l0 = base.offset((i * n + j0) as isize) as *const $ty;
                    let l1 = base.offset(((i + 1) * n + j0) as isize) as *const $ty;
                    let l2 = base.offset(((i + 2) * n + j0) as isize) as *const $ty;
                    let l3 = base.offset(((i + 3) * n + j0) as isize) as *const $ty;
                    let a0 = base.offset((i * n + j1 + c) as isize);
                    let a1 = base.offset(((i + 1) * n + j1 + c) as isize);
                    let a2 = base.offset(((i + 2) * n + j1 + c) as isize);
                    let a3 = base.offset(((i + 3) * n + j1 + c) as isize);

                    let mut c00 = $loadu(a0);
                    let mut c01 = $loadu(a0.offset($lanes as isize));
                    let mut c10 = $loadu(a1);
                    let mut c11 = $loadu(a1.offset($lanes as isize));
                    let mut c20 = $loadu(a2);
                    let mut c21 = $loadu(a2.offset($lanes as isize));
                    let mut c30 = $loadu(a3);
                    let mut c31 = $loadu(a3.offset($lanes as isize));

                    let mut up = u_pack.as_ptr();
                    for p in 0..jb {
                        let u0 = $loadu(up);
                        let u1 = $loadu(up.offset($lanes as isize));

                        let lv0 = $broadcast(&*l0.offset(p as isize));
                        c00 = $sub(c00, $mul(lv0, u0));
                        c01 = $sub(c01, $mul(lv0, u1));

                        let lv1 = $broadcast(&*l1.offset(p as isize));
                        c10 = $sub(c10, $mul(lv1, u0));
                        c11 = $sub(c11, $mul(lv1, u1));

                        let lv2 = $broadcast(&*l2.offset(p as isize));
                        c20 = $sub(c20, $mul(lv2, u0));
                        c21 = $sub(c21, $mul(lv2, u1));

                        let lv3 = $broadcast(&*l3.offset(p as isize));
                        c30 = $sub(c30, $mul(lv3, u0));
                        c31 = $sub(c31, $mul(lv3, u1));

                        up = up.offset($strip as isize);
                    }

                    $storeu(a0, c00);
                    $storeu(a0.offset($lanes as isize), c01);
                    $storeu(a1, c10);
                    $storeu(a1.offset($lanes as isize), c11);
                    $storeu(a2, c20);
                    $storeu(a2.offset($lanes as isize), c21);
                    $storeu(a3, c30);
                    $storeu(a3.offset($lanes as isize), c31);
                    i += 4;
                }
                while i < n {
                    let li = base.offset((i * n + j0) as isize) as *const $ty;
                    let ai = base.offset((i * n + j1 + c) as isize);
                    let mut c00 = $loadu(ai);
                    let mut c01 = $loadu(ai.offset($lanes as isize));
                    let mut up = u_pack.as_ptr();
                    for p in 0..jb {
                        let u0 = $loadu(up);
                        let u1 = $loadu(up.offset($lanes as isize));
                        let lv = $broadcast(&*li.offset(p as isize));
                        c00 = $sub(c00, $mul(lv, u0));
                        c01 = $sub(c01, $mul(lv, u1));
                        up = up.offset($strip as isize);
                    }
                    $storeu(ai, c00);
                    $storeu(ai.offset($lanes as isize), c01);
                    i += 1;
                }
                c += $strip;
            }

            if c < rem {
                let mut i = j1;
                while i < n {
                    let li = base.offset((i * n + j0) as isize) as *const $ty;
                    let ai = base.offset((i * n + j1) as isize);
                    let mut cc = c;
                    if cc + $lanes <= rem {
                        let mut v = $loadu(ai.offset(cc as isize));
                        let mut u_row = u_base.offset(cc as isize);
                        for p in 0..jb {
                            let lv = $broadcast(&*li.offset(p as isize));
                            v = $sub(v, $mul(lv, $loadu(u_row)));
                            u_row = u_row.offset(n as isize);
                        }
                        $storeu(ai.offset(cc as isize), v);
                        cc += $lanes;
                    }
                    while cc < rem {
                        let mut s = *ai.offset(cc as isize);
                        let mut u_row = u_base.offset(cc as isize);
                        for p in 0..jb {
                            s = s - *li.offset(p as isize) * *u_row;
                            u_row = u_row.offset(n as isize);
                        }
                        *ai.offset(cc as isize) = s;
                        cc += 1;
                    }
                    i += 1;
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
impl_avx2_lu_kernels!(
    f64, 0.0f64, 4, 8,
    elim_submatrix_avx2_f64, sub_gemm_panel_avx2_f64,
    _mm256_set1_pd, _mm256_broadcast_sd, _mm256_loadu_pd, _mm256_storeu_pd,
    _mm256_mul_pd, _mm256_sub_pd
);

#[cfg(target_arch = "x86_64")]
impl_avx2_lu_kernels!(
    f32, 0.0f32, 8, 16,
    elim_submatrix_avx2_f32, sub_gemm_panel_avx2_f32,
    _mm256_set1_ps, _mm256_broadcast_ss, _mm256_loadu_ps, _mm256_storeu_ps,
    _mm256_mul_ps, _mm256_sub_ps
);

/// Safe portable fallback for `elim_submatrix` on non-AVX2 targets and generic `Float` types.
fn elim_submatrix_generic<T: Float>(
    data: &mut [T],
    cols: usize,
    piv_row: usize,
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
    divide_pivot: bool,
) {
    let piv_val = data[piv_row * cols + piv_row];
    let split = row_start * cols;
    let (upper, lower) = data.split_at_mut(split);
    let piv_tail = &upper[piv_row * cols + col_start..piv_row * cols + col_end];
    let tail_len = piv_tail.len();
    let mut rem = &mut lower[..(row_end - row_start) * cols];

    while rem.len() >= cols {
        let (row, rest) = rem.split_at_mut(cols);
        rem = rest;
        let mult = if divide_pivot {
            let m = row[piv_row] / piv_val;
            row[piv_row] = m;
            m
        } else {
            row[piv_row]
        };
        let dst = &mut row[col_start..col_start + tail_len];
        for j in 0..tail_len {
            dst[j] = dst[j] - mult * piv_tail[j];
        }
    }
}

/// Safe portable fallback for `sub_gemm_panel` on non-AVX2 targets and generic `Float` types.
fn sub_gemm_panel_generic<T: Float>(data: &mut [T], n: usize, j0: usize, j1: usize) {
    let jb = j1 - j0;
    let rem = n - j1;
    let (upper, lower) = data.split_at_mut(j1 * n);
    let u_block = &upper[j0 * n..j1 * n];

    let mut lower_rem = lower;
    while lower_rem.len() >= n {
        let (row, rest) = lower_rem.split_at_mut(n);
        lower_rem = rest;
        let (l_part, a_row) = row.split_at_mut(j1);
        let l_vec = &l_part[j0..j1];
        for p in 0..jb {
            let lv = l_vec[p];
            let u_row = &u_block[p * n + j1..p * n + n];
            for c in 0..rem {
                a_row[c] = a_row[c] - lv * u_row[c];
            }
        }
    }
}

// TODO: Remove Any bound (cannot for the time being, since
// back substitution uses Any bound)
impl<T> PartialPivLu<T> where T: Any + Float {
    /// Solves the linear system `Ax = b`.
    ///
    /// Here, `A` is the decomposed matrix satisfying
    /// `PA = LU`. Note that this method is particularly
    /// well suited to solving multiple such linear systems
    /// involving the same `A` but different `b`.
    ///
    /// # Errors
    ///
    /// If the matrix is very ill-conditioned, the function
    /// might fail to obtain the solution to the system.
    ///
    /// # Panics
    ///
    /// The right-hand side vector `b` must have compatible size.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[macro_use] extern crate rulinalg;
    /// # use rulinalg::matrix::decomposition::PartialPivLu;
    /// # use rulinalg::matrix::Matrix;
    /// # fn main() {
    /// let x = Matrix::identity(4);
    /// let lu = PartialPivLu::decompose(x).unwrap();
    /// let b = vector![3.0, 4.0, 2.0, 1.0];
    /// let y = lu.solve(b)
    ///           .expect("Matrix is invertible.");
    /// assert_vector_eq!(y, vector![3.0, 4.0, 2.0, 1.0], comp = float);
    /// # }
    /// ```
    pub fn solve(&self, b: Vector<T>) -> Result<Vector<T>, Error> {
        assert!(b.size() == self.lu.rows(),
            "Right-hand side vector must have compatible size.");
        // Note that applying p here implicitly incurs a clone.
        // TODO: Is it possible to avoid the clone somehow?
        // To my knowledge, applying a permutation matrix
        // in-place in O(n) time requires O(n) storage for bookkeeping.
        // However, we might be able to get by with something like
        // O(n log n) for the permutation as the forward/backward
        // substitution algorithms are O(n^2), if this helps us
        // avoid the memory overhead.
        let b = lu_forward_substitution(&self.lu, &self.p * b);
        back_substitution(&self.lu, b)
    }

    /// Computes the inverse of the matrix which this LUP decomposition
    /// represents.
    ///
    /// # Errors
    /// The inversion might fail if the matrix is very ill-conditioned.
    pub fn inverse(&self) -> Result<Matrix<T>, Error> {
        let n = self.lu.rows();
        let mut inv = Matrix::zeros(n, n);
        let mut e = Vector::zeros(n);

        // To compute the inverse of a matrix A, note that
        // we can simply solve the system
        // AX = I,
        // where X is the inverse of A, and I is the identity
        // matrix of appropriate dimension.
        //
        // Note that this is not optimal in terms of performance,
        // and there is likely significant potential for improvement.
        //
        // A more performant technique is usually to compute the
        // triangular inverse of each of the L and U triangular matrices,
        // but this again requires efficient algorithms (blocked/recursive)
        // to invert triangular matrices, which at this point
        // we do not have available.

        // Solve for each column of the inverse matrix
        for i in 0 .. n {
            e[i] = T::one();

            let col = try!(self.solve(e));

            for j in 0 .. n {
                inv[[j, i]] = col[j];
            }

            e = col.apply(&|_| T::zero());
        }

        Ok(inv)
    }

    /// Computes the determinant of the decomposed matrix.
    ///
    /// Note that the determinant of an empty matrix is considered
    /// to be equal to 1.
    pub fn det(&self) -> T {
        // Recall that the determinant of a triangular matrix
        // is the product of its diagonal entries. Also,
        // the determinant of L is implicitly 1.
        let u_det = self.lu.diag().fold(T::one(), |x, &y| x * y);
        // Note that the determinant of P is equal to the
        // determinant of P^T, so we don't have to invert it
        let p_det = self.p.clone().det();
        p_det * u_det
    }
}

/// Result of unpacking an instance of
/// [FullPivLu](struct.FullPivLu.html).
///
/// PAQ = LU
#[derive(Debug, Clone)]
pub struct LUPQ<T> {
    /// The lower triangular matrix in the decomposition.
    pub l: Matrix<T>,

    /// The upper triangular matrix in the decomposition.
    pub u: Matrix<T>,

    /// The row-exchange permutation matrix in the decomposition.
    pub p: PermutationMatrix<T>,

    /// The column-exchange permutation matrix in the decomposition.
    pub q: PermutationMatrix<T>
}

/// LU decomposition with complete pivoting.
///
/// For any square matrix A, there exist two permutation matrices
/// `P` and `Q`, a lower triangular matrix `L` and an upper triangular
/// matrix `U` such that
///
/// ```text
/// PAQ = LU.
/// ```
///
/// Unlike the LU decomposition computed with partial pivoting, this
/// decomposition is stable for singular matrices. It is also a rank-
/// revealing decomposition.
///
/// See [PartialPivLu](decomposition/struct.PartialPivLu.html) for
/// applications of LU decompositions in general.
#[derive(Debug, Clone)]
pub struct FullPivLu<T> {
    lu: Matrix<T>,
    p: PermutationMatrix<T>,
    q: PermutationMatrix<T>
}

impl<T: Clone + One + Zero> Decomposition for FullPivLu<T> {
    type Factors = LUPQ<T>;

    fn unpack(self) -> LUPQ<T> {
        use internal_utils::nullify_lower_triangular_part;
        let l = unit_lower_triangular_part(&self.lu);
        let mut u = self.lu;
        nullify_lower_triangular_part(&mut u);

        LUPQ {
            l: l,
            u: u,
            p: self.p,
            q: self.q,
        }
    }
}

impl<T: 'static + Float> FullPivLu<T> {
    fn select_pivot(mat: &Matrix<T>, index: usize) -> (usize, usize, T) {
        let mut piv_row = index;
        let mut piv_col = index;
        let mut piv_val = mat[[index,index]];

        for row in index..mat.rows() {
            for col in index..mat.cols() {
                let val = mat[[row,col]];

                if val.abs() > piv_val.abs() {
                    piv_val = val;
                    piv_row = row;
                    piv_col = col;
                }
            }
        }

        (piv_row, piv_col, piv_val)
    }

    /// Performs the decomposition.
    pub fn decompose(matrix: Matrix<T>) -> Result<Self, Error> {
        assert!(
            matrix.rows() == matrix.cols(),
            "Matrix must be square for LU decomposition.");

        let mut lu = matrix;

        let nrows = lu.rows();
        let ncols = lu.cols();
        let diag_size = cmp::min(nrows, ncols);

        let mut p = PermutationMatrix::identity(nrows);
        let mut q = PermutationMatrix::identity(ncols);

        for index in 0..diag_size {
            // Select the current pivot. This is the largest value in
            // the bottom right corner of the matrix, starting at
            // (index, index).
            let (piv_row, piv_col, piv_val) = FullPivLu::select_pivot(&lu, index);

            if piv_val.abs() == T::zero() {
              break;
            }

            lu.swap_rows(index, piv_row);
            lu.swap_cols(index, piv_col);

            p.swap_rows(index, piv_row);

            // This is a little misleading, but even though
            // we're calling swap_rows here, since q is applied on the
            // right to A (i.e. P * A * Q), the result is a column swap of A.
            q.swap_rows(index, piv_col);

            // We've swapped the pivot row and column so that the pivot
            // ends up in the (index, index) position, so apply gaussian
            // elimination to the bottom-right corner.
            gaussian_elimination(&mut lu, index);
        }

        Ok(FullPivLu {
            lu: lu,
            p: p.inverse(),
            q: q.inverse()
        })
    }
}

// TODO: Remove Any bound (cannot for the time being, since
// back substitution uses Any bound)
impl<T> FullPivLu<T> where T: Any + Float {

    /// Solves the linear system `Ax = b`.
    ///
    /// Here, `A` is the decomposed matrix satisfying
    /// `PAQ = LU`. Note that this method is particularly
    /// well suited to solving multiple such linear systems
    /// involving the same `A` but different `b`.
    ///
    /// # Errors
    ///
    /// If the matrix is very ill-conditioned, the function
    /// might fail to obtain the solution to the system.
    ///
    /// # Panics
    ///
    /// The right-hand side vector `b` must have compatible size.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[macro_use] extern crate rulinalg;
    /// # use rulinalg::matrix::decomposition::FullPivLu;
    /// # use rulinalg::matrix::Matrix;
    /// # fn main() {
    /// let x = Matrix::identity(4);
    /// let lu = FullPivLu::decompose(x).unwrap();
    /// let b = vector![3.0, 4.0, 2.0, 1.0];
    /// let y = lu.solve(b)
    ///           .expect("Matrix is invertible.");
    /// assert_vector_eq!(y, vector![3.0, 4.0, 2.0, 1.0], comp = float);
    /// # }
    /// ```
    pub fn solve(&self, b: Vector<T>) -> Result<Vector<T>, Error> {
        assert!(b.size() == self.lu.rows(),
            "Right-hand side vector must have compatible size.");

        let b = lu_forward_substitution(&self.lu, &self.p * b);
        back_substitution(&self.lu, b).map(|x| &self.q * x)
    }

    /// Computes the inverse of the matrix which this LUP decomposition
    /// represents.
    ///
    /// # Errors
    /// The inversion might fail if the matrix is very ill-conditioned.
    /// The inversion fails if the matrix is not invertible.
    pub fn inverse(&self) -> Result<Matrix<T>, Error> {
        let n = self.lu.rows();
        let mut inv = Matrix::zeros(n, n);
        let mut e = Vector::zeros(n);

        if !self.is_invertible() {
            return Err(
                Error::new(
                    ErrorKind::DivByZero,
                    "Non-invertible matrix found while attempting inversion"));
        }

        for i in 0 .. n {
            e[i] = T::one();

            let col = try!(self.solve(e));

            for j in 0 .. n {
                inv[[j, i]] = col[j];
            }

            e = col.apply(&|_| T::zero());
        }

        Ok(inv)
    }

    /// Computes the determinant of the decomposed matrix.
    ///
    /// Empty matrices are considered to have a determinant of 1.0.
    ///
    /// # Panics
    /// If the underlying matrix is non-square.
    pub fn det(&self) -> T {
        // Recall that the determinant of a triangular matrix
        // is the product of its diagonal entries. Also,
        // the determinant of L is implicitly 1.
        let u_det = self.lu.diag().fold(T::one(), |x, &y| x * y);

        // Note that the determinants of P and Q are equal to the
        // determinant of P^T and Q^T, so we don't have to invert them
        let p_det = self.p.clone().det();
        let q_det = self.q.clone().det();

        p_det * u_det * q_det
    }

    /// Computes the rank of the decomposed matrix.
    /// # Examples
    ///
    /// ```
    /// # #[macro_use] extern crate rulinalg;
    /// # use rulinalg::matrix::decomposition::FullPivLu;
    /// # use rulinalg::matrix::Matrix;
    /// # fn main() {
    /// let x = matrix![1.0, 2.0, 3.0;
    ///                 4.0, 5.0, 6.0;
    ///                 5.0, 7.0, 9.0];
    /// let lu = FullPivLu::decompose(x).unwrap();
    /// assert_eq!(lu.rank(), 2);
    /// # }
    /// ```
    pub fn rank(&self) -> usize {
        let eps = self.epsilon();
        let mut rank = 0;

        for d in self.lu.diag() {
            if d.abs() > eps {
                rank = rank + 1;
            } else {
                break;
            }
        }

        rank
    }

    /// Returns whether the matrix is invertible.
    ///
    /// Empty matrices are considered to be invertible for
    /// the sake of this function.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[macro_use] extern crate rulinalg;
    /// # use rulinalg::matrix::decomposition::FullPivLu;
    /// # use rulinalg::matrix::Matrix;
    /// # fn main() {
    /// let x = Matrix::<f64>::identity(4);
    /// let lu = FullPivLu::decompose(x).unwrap();
    /// assert!(lu.is_invertible());
    ///
    /// let y = matrix![1.0, 2.0, 3.0;
    ///                 4.0, 5.0, 6.0;
    ///                 5.0, 7.0, 9.0];
    /// let lu = FullPivLu::decompose(y).unwrap();
    /// assert!(!lu.is_invertible());
    /// # }
    /// ```
    pub fn is_invertible(&self) -> bool {
        let diag_size = cmp::min(self.lu.rows(), self.lu.cols());

        if diag_size > 0 {
            let diag_last = diag_size - 1;
            let last =
                unsafe { self.lu.get_unchecked([diag_last, diag_last]) };

            last.abs() > self.epsilon()
        } else {
            true
        }
    }

    fn epsilon(&self) -> T {
        self.lu.get([0, 0]).unwrap_or(&T::one()).abs() * T::epsilon()
    }
}

/// Performs Gaussian elimination in the lower-right hand corner starting at
/// (index, index).
fn gaussian_elimination<T: 'static + Float>(lu: &mut Matrix<T>, index: usize) {
    let rows = lu.rows();
    let cols = lu.cols();
    elim_submatrix(&mut lu.data, cols, index, index + 1, rows, index + 1, cols, true);
}

/// Performs forward substitution using the LU matrix
/// for which L has an implicit unit diagonal. That is,
/// the strictly lower triangular part of LU corresponds
/// to the strictly lower triangular part of L.
///
/// This is equivalent to solving the system Lx = b.
fn lu_forward_substitution<T: Float>(lu: &Matrix<T>, b: Vector<T>) -> Vector<T> {
    assert!(lu.rows() == lu.cols(), "LU matrix must be square.");
    assert!(b.size() == lu.rows(), "LU matrix and RHS vector must be compatible.");
    let mut x = b;

    for (i, row) in lu.row_iter().enumerate().skip(1) {
        // Note that at time of writing we need raw_slice here for
        // auto-vectorization to kick in
        let adjustment = row.raw_slice()
                            .iter()
                            .take(i)
                            .cloned()
                            .zip(x.iter().cloned())
                            .fold(T::zero(), |sum, (l, x)| sum + l * x);

        x[i] = x[i] - adjustment;
    }
    x
}

fn unit_lower_triangular_part<T, M>(matrix: &M) -> Matrix<T>
    where T: Zero + One + Clone, M: BaseMatrix<T> {

    let m = matrix.rows();
    let mut data = Vec::<T>::with_capacity(m * m);

    for (i, row) in matrix.row_iter().enumerate() {
        for element in row.iter().take(i).cloned() {
            data.push(element);
        }

        data.push(T::one());

        for _ in (i + 1) .. m {
            data.push(T::zero());
        }
    }

    Matrix::new(m, m, data)
}


impl<T> Matrix<T> where T: Any + Float
{
    /// Computes L, U, and P for LUP decomposition.
    ///
    /// Returns L,U, and P respectively.
    ///
    /// This function is deprecated.
    /// Please see [PartialPivLu](decomposition/struct.PartialPivLu.html)
    /// for a replacement.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[macro_use] extern crate rulinalg; fn main() {
    /// use rulinalg::matrix::Matrix;
    ///
    /// let a = matrix![1.0, 2.0, 0.0;
    ///                 0.0, 3.0, 4.0;
    ///                 5.0, 1.0, 2.0];
    ///
    /// let (l, u, p) = a.lup_decomp().expect("This matrix should decompose!");
    /// # }
    /// ```
    ///
    /// # Panics
    ///
    /// - Matrix is not square.
    ///
    /// # Failures
    ///
    /// - Matrix cannot be LUP decomposed.
    #[deprecated]
    pub fn lup_decomp(self) -> Result<(Matrix<T>, Matrix<T>, Matrix<T>), Error> {
        let n = self.cols;
        assert!(self.rows == n, "Matrix must be square for LUP decomposition.");
        let mut l = Matrix::<T>::zeros(n, n);
        let mut u = self;
        let mut p = Matrix::<T>::identity(n);

        for index in 0..n {
            let mut curr_max_idx = index;
            let mut curr_max = u[[curr_max_idx, curr_max_idx]];

            for i in (curr_max_idx+1)..n {
                if u[[i, index]].abs() > curr_max.abs() {
                    curr_max = u[[i, index]];
                    curr_max_idx = i;
                }
            }
            if curr_max.abs() < T::epsilon() {
                return Err(Error::new(ErrorKind::DivByZero,
                    "Singular matrix found in LUP decomposition. \
                    A value in the diagonal of U == 0.0."));
            }

            if curr_max_idx != index {
                l.swap_rows(index, curr_max_idx);
                u.swap_rows(index, curr_max_idx);
                p.swap_rows(index, curr_max_idx);
            }
            l[[index, index]] = T::one();
            for i in (index+1)..n {
                let mult = u[[i, index]]/curr_max;
                l[[i, index]] = mult;
                u[[i, index]] = T::zero();
                for j in (index+1)..n {
                    u[[i, j]] = u[[i,j]] - mult*u[[index, j]];
                }
            }
        }
        Ok((l, u, p))
    }
}

#[cfg(test)]
mod tests {
    use matrix::{Matrix, PermutationMatrix};
    use testsupport::{is_lower_triangular, is_upper_triangular};

    use super::{PartialPivLu, LUP, FullPivLu, LUPQ};
    use matrix::decomposition::Decomposition;

    #[allow(deprecated)]
    #[test]
    #[should_panic]
    fn test_non_square_lup_decomp() {
        let a: Matrix<f64> = Matrix::ones(2, 3);

        let _ = a.lup_decomp();
    }

    #[allow(deprecated)]
    #[test]
    fn test_lup_decomp() {
        use error::ErrorKind;
        let a: Matrix<f64> = matrix![
            1., 2., 3., 4.;
            0., 0., 0., 0.;
            0., 0., 0., 0.;
            0., 0., 0., 0.
        ];

        match a.lup_decomp() {
            Err(e) => assert!(*e.kind() == ErrorKind::DivByZero),
            Ok(_) => panic!()
        }
    }

    #[test]
    fn partial_piv_lu_decompose_arbitrary() {
        // Since the LUP decomposition is not in general unique,
        // we can not test against factors directly, but
        // instead we must rely on the fact that the
        // matrices P, L and U together construct the
        // original matrix
        let x = matrix![ -3.0,   0.0,   4.0,   1.0;
                        -12.0,   5.0,  17.0,   1.0;
                         15.0,   0.0, -18.0,  -5.0;
                          6.0,  20.0, -10.0, -15.0 ];

        let LUP { l, u, p } = PartialPivLu::decompose(x.clone())
                                           .unwrap()
                                           .unpack();
        let y = p.inverse() * &l * &u;
        assert_matrix_eq!(x, y, comp = float);
        assert!(is_lower_triangular(&l));
        assert!(is_upper_triangular(&u));
    }

    #[test]
    pub fn partial_piv_lu_inverse_identity() {
        let lu = PartialPivLu::<f64> {
            lu: Matrix::identity(3),
            p: PermutationMatrix::identity(3)
        };

        let inv = lu.inverse().expect("Matrix is invertible.");

        assert_matrix_eq!(inv, Matrix::identity(3), comp = float);
    }

    #[test]
    pub fn partial_piv_lu_inverse_arbitrary_invertible_matrix() {
        let x = matrix![5.0, 0.0, 0.0, 1.0;
                        2.0, 2.0, 2.0, 1.0;
                        4.0, 5.0, 5.0, 5.0;
                        1.0, 6.0, 4.0, 5.0];

        let inv = matrix![1.85185185185185203e-01,   1.85185185185185175e-01, -7.40740740740740561e-02, -1.02798428206033007e-17;
                          1.66666666666666630e-01,   6.66666666666666519e-01, -6.66666666666666519e-01,  4.99999999999999833e-01;
                         -3.88888888888888840e-01,   1.11111111111111174e-01,  5.55555555555555358e-01, -4.99999999999999833e-01;
                          7.40740740740740838e-02,  -9.25925925925925819e-01,  3.70370370370370294e-01,  5.13992141030165006e-17];

        let lu = PartialPivLu::decompose(x).unwrap();

        assert_matrix_eq!(lu.inverse().unwrap(), inv, comp = float);
    }

    #[test]
    pub fn partial_piv_lu_det_identity() {
        let lu = PartialPivLu::<f64> {
            lu: Matrix::identity(3),
            p: PermutationMatrix::identity(3)
        };

        assert_eq!(lu.det(), 1.0);
    }

    #[test]
    pub fn partial_piv_lu_det_arbitrary_invertible_matrix() {
        let x = matrix![ 5.0,  0.0,  0.0,  1.0;
                         0.0,  2.0,  2.0,  1.0;
                        15.0,  4.0,  7.0, 10.0;
                         5.0,  2.0, 17.0, 32.0];

        let lu = PartialPivLu::decompose(x).unwrap();

        let expected_det = 149.99999999999997;
        assert_scalar_eq!(lu.det(), expected_det, comp = float);
    }

    #[test]
    pub fn partial_piv_lu_solve_arbitrary_matrix() {
        let x = matrix![ 5.0, 0.0, 0.0, 1.0;
                         2.0, 2.0, 2.0, 1.0;
                         4.0, 5.0, 5.0, 5.0;
                         1.0, 6.0, 4.0, 5.0 ];
        let b = vector![9.0, 16.0, 49.0, 45.0];
        let expected = vector![1.0, 2.0, 3.0, 4.0];

        let lu = PartialPivLu::decompose(x).unwrap();
        let y = lu.solve(b).unwrap();
        // Need to up the tolerance to take into account
        // numerical error. Ideally there'd be a more systematic
        // way to test this.
        assert_vector_eq!(y, expected, comp = ulp, tol = 100);
    }

    #[test]
    pub fn lu_forward_substitution() {
        use super::lu_forward_substitution;

        {
            let lu: Matrix<f64> = matrix![];
            let b = vector![];
            let x = lu_forward_substitution(&lu, b);
            assert!(x.size() == 0);
        }

        {
            let lu = matrix![3.0];
            let b = vector![1.0];
            let x = lu_forward_substitution(&lu, b);
            assert_eq!(x, vector![1.0]);
        }

        {
            let lu = matrix![3.0, 2.0;
                             2.0, 2.0];
            let b = vector![1.0, 2.0];
            let x = lu_forward_substitution(&lu, b);
            assert_eq!(x, vector![1.0, 0.0]);
        }
    }

    #[test]
    fn full_piv_lu_decompose_arbitrary() {
        // Since the LUP decomposition is not in general unique,
        // we can not test against factors directly, but
        // instead we must rely on the fact that the
        // matrices P, L and U together construct the
        // original matrix
        let x = matrix![ -3.0,   0.0,   4.0,   1.0;
                        -12.0,   5.0,  17.0,   1.0;
                         15.0,   0.0, -18.0,  -5.0;
                          6.0,  20.0, -10.0, -15.0 ];

        let LUPQ { l, u, p, q } = FullPivLu::decompose(x.clone())
                                           .unwrap()
                                           .unpack();

        let y = p.inverse() * &l * &u * q.inverse();

        assert_matrix_eq!(x, y, comp = float);
        assert!(is_lower_triangular(&l));
        assert!(is_upper_triangular(&u));
    }

    #[test]
    fn full_piv_lu_decompose_singular() {
        let x = matrix![ -3.0,   0.0,   4.0,   1.0;
                        -12.0,   5.0,  17.0,   1.0;
                         15.0,   0.0, -18.0,  -5.0;
                         -6.0,   0.0,   8.0,   2.0 ];

        let lu = FullPivLu::decompose(x.clone()).unwrap();

        assert_eq!(lu.rank(), 3);

        let LUPQ { l, u, p, q } = lu.unpack();

        let y = p.inverse() * &l * &u * q.inverse();

        assert_matrix_eq!(x, y, comp = float);
        assert!(is_lower_triangular(&l));
        assert!(is_upper_triangular(&u));
    }

    #[test]
    #[should_panic]
    fn full_piv_lu_decompose_rectangular() {
        let x = matrix![ -3.0,   0.0,   4.0;
                        -12.0,   5.0,  17.0;
                         15.0,   0.0, -18.0;
                         -6.0,   0.0,   20.0];
                         
        FullPivLu::decompose(x.clone()).unwrap();
    }

    #[test]
    pub fn full_piv_lu_solve_arbitrary_matrix() {
        let x = matrix![ 5.0, 0.0, 0.0, 1.0;
                         2.0, 2.0, 2.0, 1.0;
                         4.0, 5.0, 5.0, 5.0;
                         1.0, 6.0, 4.0, 5.0 ];
        let b = vector![9.0, 16.0, 49.0, 45.0];
        let expected = vector![1.0, 2.0, 3.0, 4.0];

        let lu = FullPivLu::decompose(x).unwrap();
        let y = lu.solve(b).unwrap();

        // Need to up the tolerance to take into account
        // numerical error. Ideally there'd be a more systematic
        // way to test this.
        assert_vector_eq!(y, expected, comp = ulp, tol = 100);
    }

    #[test]
    pub fn full_piv_lu_inverse_arbitrary_invertible_matrix() {
        let x = matrix![5.0, 0.0, 0.0, 1.0;
                        2.0, 2.0, 2.0, 1.0;
                        4.0, 5.0, 5.0, 5.0;
                        1.0, 6.0, 4.0, 5.0];

        let inv = matrix![1.85185185185185203e-01,   1.85185185185185175e-01, -7.40740740740740561e-02, -1.02798428206033007e-17;
                          1.66666666666666630e-01,   6.66666666666666519e-01, -6.66666666666666519e-01,  4.99999999999999833e-01;
                         -3.88888888888888840e-01,   1.11111111111111174e-01,  5.55555555555555358e-01, -4.99999999999999833e-01;
                          7.40740740740740838e-02,  -9.25925925925925819e-01,  3.70370370370370294e-01,  5.13992141030165006e-17];

        let lu = FullPivLu::decompose(x).unwrap();

        assert_matrix_eq!(lu.inverse().unwrap(), inv, comp = float);
    }

    #[test]
    pub fn full_piv_lu_inverse_noninvertible() {
        let x = matrix![5.0, 0.0, 1.0;
                        4.0, 5.0, 5.0;
                        9.0, 5.0, 6.0];

        let lu = FullPivLu::decompose(x).unwrap();

        assert!(lu.inverse().is_err());
    }

    #[test]
    pub fn full_piv_lu_empty_matrix() {
        use matrix::base::BaseMatrix;

        let x = Matrix::from_fn(0, 0, |_, _| 0.0);
        assert_eq!(x.rows(), 0);
        assert_eq!(x.cols(), 0);

        let lu = FullPivLu::decompose(x).unwrap();

        assert!(lu.is_invertible());
        assert_eq!(lu.rank(), 0);
        assert_eq!(lu.det(), 1.0);

        let inverse = lu.inverse().unwrap();
        assert_eq!(inverse.rows(), 0);
        assert_eq!(inverse.cols(), 0);

        let LUPQ { l, u, p, q } = lu.unpack();
        assert_eq!(l.rows(), 0);
        assert_eq!(l.cols(), 0);

        assert_eq!(u.rows(), 0);
        assert_eq!(u.cols(), 0);

        assert_eq!(p.size(), 0);
        assert_eq!(q.size(), 0);
    }

    fn reference_partial_piv_lu<T: ::libnum::Float>(mut lu: Matrix<T>) -> Result<(Matrix<T>, PermutationMatrix<T>), ::error::Error> {
        use matrix::BaseMatrixMut;
        let n = lu.cols;
        let mut p = PermutationMatrix::identity(n);
        for index in 0..n {
            let mut curr_max_idx = index;
            let mut curr_max = lu[[index, index]];
            for i in (index + 1)..n {
                if lu[[i, index]].abs() > curr_max.abs() {
                    curr_max = lu[[i, index]];
                    curr_max_idx = i;
                }
            }
            if curr_max.abs() < T::epsilon() {
                return Err(::error::Error::new(::error::ErrorKind::DivByZero, "singular"));
            }
            lu.swap_rows(index, curr_max_idx);
            p.swap_rows(index, curr_max_idx);
            let piv_val = lu[[index, index]];
            for i in (index + 1)..n {
                let mult = lu[[i, index]] / piv_val;
                lu[[i, index]] = mult;
                for j in (index + 1)..n {
                    lu[[i, j]] = lu[[i, j]] - mult * lu[[index, j]];
                }
            }
        }
        Ok((lu, p.inverse()))
    }

    fn deterministic_matrix_f64(n: usize, seed: u64) -> Matrix<f64> {
        let mut state = seed;
        let mut data = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
                let mut v = 2.0 * u - 1.0;
                if i == j {
                    v += (n as f64) * 0.5 + 2.0;
                }
                data.push(v);
            }
        }
        Matrix::new(n, n, data)
    }

    #[test]
    fn partial_piv_lu_blocked_matches_reference_f64() {
        // Covers unblocked boundary (32), panel boundary + 1 (33), scalar tail (37),
        // 4-lane remainder (36), 8-col strip + 4-lane + scalar tail (45, 71, 100).
        for &(n, seed) in &[(0usize, 1u64), (1, 2), (7, 3), (32, 4), (33, 5), (37, 6), (45, 7), (64, 8), (71, 9), (100, 10)] {
            let a = deterministic_matrix_f64(n, seed);
            let (ref_lu, ref_p) = reference_partial_piv_lu(a.clone()).unwrap();
            let got = PartialPivLu::decompose(a).unwrap();
            assert_eq!(got.p, ref_p, "permutation mismatch at n={}", n);
            for (idx, (&g, &r)) in got.lu.data().iter().zip(ref_lu.data().iter()).enumerate() {
                assert_eq!(g.to_bits(), r.to_bits(), "f64 bit mismatch at n={} idx={}", n, idx);
            }
        }
    }

    #[test]
    fn partial_piv_lu_blocked_matches_reference_f32() {
        // Covers 8-lane remainder, 16-col strip, scalar column tail, and row tail for f32.
        for &(n, seed) in &[(1usize, 11u64), (9, 12), (32, 13), (33, 14), (41, 15), (57, 16), (73, 17)] {
            let a64 = deterministic_matrix_f64(n, seed);
            let a = Matrix::new(n, n, a64.data().iter().map(|&x| x as f32).collect::<Vec<f32>>());
            let (ref_lu, ref_p) = reference_partial_piv_lu(a.clone()).unwrap();
            let got = PartialPivLu::decompose(a).unwrap();
            assert_eq!(got.p, ref_p, "f32 permutation mismatch at n={}", n);
            for (idx, (&g, &r)) in got.lu.data().iter().zip(ref_lu.data().iter()).enumerate() {
                assert_eq!(g.to_bits(), r.to_bits(), "f32 bit mismatch at n={} idx={}", n, idx);
            }
        }
    }

    #[test]
    fn partial_piv_lu_singular_beyond_first_panel() {
        let mut a = deterministic_matrix_f64(45, 99);
        for j in 0..45 {
            let v = a[[5, j]];
            a[[40, j]] = v;
        }
        let err = PartialPivLu::decompose(a).unwrap_err();
        assert_eq!(*err.kind(), ::error::ErrorKind::DivByZero);
    }

    #[test]
    fn lu_generic_fallbacks_match_dispatched_kernels() {
        use super::{elim_submatrix, elim_submatrix_generic, sub_gemm_panel, sub_gemm_panel_generic};

        let n = 45;
        let base = deterministic_matrix_f64(n, 77).into_vec();

        // Check elim_submatrix vs generic for divide_pivot = true and false
        for &div_piv in &[true, false] {
            let mut a = base.clone();
            let mut b = base.clone();
            elim_submatrix(&mut a, n, 3, 4, 41, 4, 37, div_piv);
            elim_submatrix_generic(&mut b, n, 3, 4, 41, 4, 37, div_piv);
            for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "elim mismatch div={} idx={}", div_piv, idx);
            }
        }

        // Check sub_gemm_panel vs generic (covers 8-col strips, 4-col remainder, scalar tail, row tail)
        let mut a = base.clone();
        let mut b = base;
        sub_gemm_panel(&mut a, n, 0, 32);
        sub_gemm_panel_generic(&mut b, n, 0, 32);
        for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "sub_gemm mismatch idx={}", idx);
        }
    }

    #[test]
    fn full_piv_lu_large_reconstructs_exact() {
        let a = deterministic_matrix_f64(41, 55);
        let LUPQ { l, u, p, q } = FullPivLu::decompose(a.clone()).unwrap().unpack();
        let recon = p.inverse() * &l * &u * q.inverse();
        assert_matrix_eq!(a, recon, comp = float, eps = 1e-11);
        assert!(is_lower_triangular(&l));
        assert!(is_upper_triangular(&u));
    }
}
