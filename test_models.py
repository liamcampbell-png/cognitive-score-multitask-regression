"""Numerical checks independent of the GD implementation: python -m unittest -v."""

import unittest
import numpy as np

from fit_models import LAPLACIAN, fit_gradient_descent, gradient, objective, predict


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        # Nonzero feature means exercise intercept recovery.
        self.X = rng.normal(size=(30, 3)) + [2.0, -1.0, 3.0]
        self.Y = rng.normal(size=(30, 3)) + [25.0, 24.0, 23.0]
        self.W = rng.normal(size=(3, 3))
        self.b = rng.normal(size=3)

    def test_gradient_matches_finite_differences(self):
        grad_W, grad_b = gradient(self.X, self.Y, self.W, self.b, 0.1, 0.7)
        h = 1e-5
        for parameter, analytical in [(self.W, grad_W), (self.b, grad_b)]:
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + h
                high = objective(self.X, self.Y, self.W, self.b, 0.1, 0.7)
                parameter[index] = original - h
                low = objective(self.X, self.Y, self.W, self.b, 0.1, 0.7)
                parameter[index] = original
                self.assertAlmostEqual((high - low) / (2 * h), analytical[index], places=6)

    def test_gamma_zero_matches_three_separate_ridge_solutions(self):
        Xc = self.X - self.X.mean(axis=0)
        Yc = self.Y - self.Y.mean(axis=0)
        for lam in [0.0, 0.1, 1.0]:
            fitted = fit_gradient_descent(self.X, self.Y, lam, 0.0)
            for t in range(3):
                expected = np.linalg.solve(Xc.T @ Xc + len(Xc) * lam * np.eye(3), Xc.T @ Yc[:, t])
                np.testing.assert_allclose(fitted["W"][:, t], expected, atol=1e-8, rtol=1e-8)

    def test_shared_model_matches_joint_linear_system(self):
        Xc = self.X - self.X.mean(axis=0)
        Yc = self.Y - self.Y.mean(axis=0)
        for lam, gamma in [(0.0, 0.01), (0.1, 0.7), (1.0, 10.0)]:
            fitted = fit_gradient_descent(self.X, self.Y, lam, gamma)
            A = Xc.T @ Xc / len(Xc) + lam * np.eye(3)
            H = np.kron(np.eye(3), A) + gamma * np.kron(LAPLACIAN, np.eye(3))
            rhs = (Xc.T @ Yc / len(Xc)).ravel(order="F")
            expected_W = np.linalg.solve(H, rhs).reshape((3, 3), order="F")
            expected_b = self.Y.mean(axis=0) - self.X.mean(axis=0) @ expected_W
            np.testing.assert_allclose(fitted["W"], expected_W, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(fitted["b"], expected_b, atol=1e-8, rtol=1e-8)
            grad_W, grad_b = gradient(self.X, self.Y, fitted["W"], fitted["b"], lam, gamma)
            self.assertLess(np.linalg.norm(grad_W), 1.1e-9)
            self.assertLess(np.linalg.norm(grad_b), 1e-12)

    def test_intercept_is_unpenalized(self):
        shift = np.array([7.0, -2.0, 4.0])
        first = fit_gradient_descent(self.X, self.Y, 0.1, 0.3)
        second = fit_gradient_descent(self.X, self.Y + shift, 0.1, 0.3)
        np.testing.assert_allclose(second["W"], first["W"], atol=1e-9)
        np.testing.assert_allclose(predict(second, self.X), predict(first, self.X) + shift, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
