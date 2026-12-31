import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.io import loadmat
import os

os.chdir("C:/Users/eduar/OneDrive/Escritorio/Ph.D/Third Year/Machine Learning/Problem Set 1") 

# ============================================================
# PROBLEM 1
# ============================================================

def f(x):
    x1, x2 = x[0], x[1]
    return np.exp(x1 + 3*x2 - 0.1) + np.exp(x1 - 3*x2 - 0.1) + np.exp(-x1 - 0.1)

def grad_f(x):
    x1, x2 = x[0], x[1]
    e1 = np.exp(x1 + 3*x2 - 0.1)
    e2 = np.exp(x1 - 3*x2 - 0.1)
    e3 = np.exp(-x1 - 0.1)
    return np.array([e1 + e2 - e3, 3*e1 - 3*e2])

def hess_f(x):
    x1, x2 = x[0], x[1]
    e1 = np.exp(x1 + 3*x2 - 0.1)
    e2 = np.exp(x1 - 3*x2 - 0.1)
    e3 = np.exp(-x1 - 0.1)
    return np.array([[e1 + e2 + e3, 3*e1 - 3*e2],
                     [3*e1 - 3*e2,   9*e1 + 9*e2]])

def backtracking(fun, grad, x, d, mu=0.3, beta=0.8):
    """Backtracking (Armijo) line search for descent direction d."""
    eta = 1.0
    gTd = grad(x) @ d
    while fun(x + eta*d) > fun(x) + mu*eta*gTd:
        eta *= beta
        if eta < 1e-16:
            break
    return eta

def gradient_descent(x0, tol=1e-8, max_iter=10000):
    x = x0.astype(float).copy()
    f_hist, etas = [f(x)], []
    for _ in range(max_iter):
        g = grad_f(x)
        if np.linalg.norm(g) < tol:
            break
        d = -g
        eta = backtracking(f, grad_f, x, d)
        etas.append(eta)
        x = x + eta*d
        f_hist.append(f(x))
    return x, np.array(f_hist), np.array(etas)

def newton(x0, tol=1e-12, max_iter=100):
    x = x0.astype(float).copy()
    f_hist, etas = [f(x)], []
    for _ in range(max_iter):
        g = grad_f(x)
        if np.linalg.norm(g) < tol:
            break
        H = hess_f(x)
        d = np.linalg.solve(H, -g)
        eta = backtracking(f, grad_f, x, d)
        etas.append(eta)
        x = x + eta*d
        f_hist.append(f(x))
    return x, np.array(f_hist), np.array(etas)

# --- Run Problem 1 ---
x0 = np.array([1.0, 1.0])
x_gd, f_gd, eta_gd = gradient_descent(x0)
x_nt, f_nt, eta_nt = newton(x0)

print("="*65)
print("PROBLEM 1")
print("="*65)
print(f"GD:  x* = {x_gd},  f(x*) = {f_gd[-1]:.12f},  iters = {len(f_gd)-1}")
print(f"NT:  x* = {x_nt},  f(x*) = {f_nt[-1]:.12f},  iters = {len(f_nt)-1}")
print(f"NT step sizes eta_k = {np.round(eta_nt, 8)}")
print(f"Unit step rejected in NT? {'Yes' if np.any(eta_nt < 1 - 1e-12) else 'No'}")

# Use the *most accurate* value as p* (Newton's, since it converges quadratically)
p_star = min(f_gd[-1], f_nt[-1])

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].plot(f_gd, 'o-', ms=3, label='GD')
ax[0].plot(f_nt, 's-', ms=3, label='Newton')
ax[0].set_xlabel('k'); ax[0].set_ylabel(r'$f(x_k)$')
ax[0].set_title('Objective value'); ax[0].legend(); ax[0].grid(alpha=0.3)

err_gd = np.maximum(f_gd - p_star, 1e-16)
err_nt = np.maximum(f_nt - p_star, 1e-16)
ax[1].semilogy(err_gd, 'o-', ms=3, label='GD')
ax[1].semilogy(err_nt, 's-', ms=3, label='Newton')
ax[1].set_xlabel('k'); ax[1].set_ylabel(r'$f(x_k)-p^*$ (log scale)')
ax[1].set_title('Error decay'); ax[1].legend(); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig('p1.png', dpi=140); plt.show()

# Quadratic-convergence check for Newton
print("\nNewton error ratio  err_{k+1} / err_k^2  (≈ const ⇒ quadratic):")
for k in range(1, min(len(err_nt)-1, 6)):
    if err_nt[k] > 1e-15:
        print(f"  k={k}:  {err_nt[k+1]/err_nt[k]**2:.4e}")
        
# ============================================================
# PROBLEM 2
# ============================================================
 
data      = loadmat('emission-1.mat')
true_data = loadmat('true-1.mat')

def get_key(d, candidates):
    for c in candidates:
        if c in d:
            return d[c]
    raise KeyError(f"None of {candidates} found. Available keys: {list(d.keys())}")

y       = np.asarray(get_key(data,      ['y', 'yj'])).flatten().astype(float)   # (m,)
P       = np.asarray(get_key(data,      ['p', 'P', 'pji'])).astype(float)      # (m, n)
mu_true = np.asarray(get_key(true_data, ['mu_true', 'mu', 'mu0'])).flatten().astype(float)

m, n = P.shape
assert y.shape[0] == m, "y and P shape mismatch"
print(f"m = {m} detectors, n = {n} sources")
print(f"y        = {y}")
print(f"mu_true  = {mu_true}")


# Log-likelihood and its derivatives  (we MAXIMIZE ell)

def loglik(mu):
    """ell(mu) = -sum_{j,i} p_ji mu_i + sum_j y_j log( sum_i p_ji mu_i )."""
    s = P @ mu                       # s_j = sum_i p_ji mu_i
    if np.any(s <= 0) or np.any(mu < 0):
        return -np.inf
    return -np.sum(P @ mu) + np.sum(y * np.log(s))

def grad_ell(mu):
    """grad_i = -sum_j p_ji + sum_j y_j p_ji / s_j."""
    s = P @ mu
    return -P.sum(axis=0) + P.T @ (y / s)

def hess_ell(mu):
    """H_ik = -sum_j y_j p_ji p_jk / s_j^2  = -P^T diag(y/s^2) P."""
    s = P @ mu
    W = y / s**2
    return -P.T @ np.diag(W) @ P     # negative semidefinite

def newton_direction(mu, lam=0.0):
    """
    Ascent direction for maximizing concave ell:
        d = (-H + lam I)^{-1} g
    With lam = 0 this is the pure Newton step d = -H^{-1} g.
    """
    g = grad_ell(mu)
    H = hess_ell(mu)
    A = -H + lam * np.eye(n)         # symmetric positive definite
    d = np.linalg.solve(A, g)
    return d


# Exact line search with domain constraints

def exact_line_search(mu, d):
    """
    Maximize phi(eta) = ell(mu + eta d) over eta >= 0,
    rejecting candidates that leave the domain (mu >= 0, s_j > 0).
    Uses Brent's method on a bracketing interval.
    """
    def neg_obj(eta):
        new = mu + eta * d
        if np.any(new < 0):
            return 1e12
        s = P @ new
        if np.any(s <= 0):
            return 1e12
        val = loglik(new)
        return -val if np.isfinite(val) else 1e12

    res = minimize_scalar(neg_obj, bracket=(0.0, 1.0), method='brent')
    return max(res.x, 0.0)

# Gradient ascent with exact line search

def gd_exact(mu0, tol=1e-6, max_iter=20000):
    mu = mu0.astype(float).copy()
    hist, etas = [loglik(mu)], []
    for _ in range(max_iter):
        g = grad_ell(mu)
        if np.linalg.norm(g) < tol:
            break
        d = g                                   # ascent direction
        eta = exact_line_search(mu, d)
        etas.append(eta)
        mu = mu + eta * d
        hist.append(loglik(mu))
    return mu, np.array(hist), np.array(etas)


# Newton's method with exact line search (+ regularization)

def newton_exact(mu0, tol=1e-6, max_iter=500, lam=1e-8):
    mu = mu0.astype(float).copy()
    hist, etas, lam_used = [loglik(mu)], [], []
    for _ in range(max_iter):
        g = grad_ell(mu)
        if np.linalg.norm(g) < tol:
            break
        H = hess_ell(mu)
        # Regularize only if -H is ill-conditioned or rank-deficient
        negH = -H
        l = 0.0
        if np.linalg.cond(negH) > 1e12 or np.linalg.matrix_rank(negH) < n:
            l = lam
            lam_used.append(l)
        d = newton_direction(mu, lam=l)
        eta = exact_line_search(mu, d)
        etas.append(eta)
        mu = mu + eta * d
        hist.append(loglik(mu))
    return mu, np.array(hist), np.array(etas), lam_used

# Run both methods from the same starting point

mu0 = np.ones(n) * 5.0

mu_gd, ll_gd, eta_gd = gd_exact(mu0)
mu_nt, ll_nt, eta_nt, lam_used = newton_exact(mu0)

print("\n" + "="*70)
print("PROBLEM 2 — RESULTS")
print("="*70)
print(f"Starting point mu0 = {mu0}")
print()
print("Gradient ascent (exact line search):")
print(f"  mu*            = {np.round(mu_gd, 6)}")
print(f"  log-likelihood = {ll_gd[-1]:.8f}")
print(f"  iterations     = {len(ll_gd) - 1}")
print(f"  ||mu* - mu_true|| = {np.linalg.norm(mu_gd - mu_true):.6e}")
print(f"  final ||grad|| = {np.linalg.norm(grad_ell(mu_gd)):.3e}")
print()
print("Newton's method (exact line search):")
print(f"  mu*            = {np.round(mu_nt, 6)}")
print(f"  log-likelihood = {ll_nt[-1]:.8f}")
print(f"  iterations     = {len(ll_nt) - 1}")
print(f"  ||mu* - mu_true|| = {np.linalg.norm(mu_nt - mu_true):.6e}")
print(f"  final ||grad|| = {np.linalg.norm(grad_ell(mu_nt)):.3e}")
print(f"  step sizes eta_k = {np.round(eta_nt, 6)}")
print(f"  lambda values used: {lam_used if lam_used else 'None (Hessian well-conditioned)'}")

# ============================================================
# Plot log-likelihood vs iteration
# ============================================================
plt.figure(figsize=(10, 6))
plt.plot(range(len(ll_gd)), ll_gd, 'o-', ms=4, label='Gradient ascent (exact line search)')
plt.plot(range(len(ll_nt)), ll_nt, 's-', ms=4, label="Newton (exact line search)")
plt.xlabel('Iteration k')
plt.ylabel(r'Log-likelihood $\ell(\mu_k)$')
plt.title('Log-likelihood vs Iteration')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('problem2_loglik.png', dpi=140)
plt.show()

# ============================================================
# Comparison table
# ============================================================
print("\n--- Comparison ---")
print(f"{'Method':<28}{'Iters':<8}{'Pred. error':<18}{'Final ell':<14}")
print("-" * 70)
print(f"{'Gradient ascent':<28}{len(ll_gd)-1:<8}"
      f"{np.linalg.norm(mu_gd - mu_true):<18.6e}{ll_gd[-1]:<14.8f}")
print(f"{'Newton':<28}{len(ll_nt)-1:<8}"
      f"{np.linalg.norm(mu_nt - mu_true):<18.6e}{ll_nt[-1]:<14.8f}")

# ============================================================
# Optional: convergence diagnostics for Newton
# ============================================================
print("\nNewton step-size sequence (should be ~1 near the end):")
print(np.round(eta_nt, 6))       