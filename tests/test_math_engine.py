import unittest
import numpy as np
from backend.math_engine import CryptoMathEngine, ParameterManager

class TestCryptoMathEngine(unittest.TestCase):
    def setUp(self):
        # Crear una matriz determinista limpia con estructura lineal de rango bajo
        # Filas correlacionadas para simular datos estructurados
        t = np.linspace(0, 4 * np.pi, 50)
        self.clean_matrix = np.outer(np.sin(t), np.cos(t)) # Rango 1 exacto
        
        # Inyectar ruido para obtener una matriz ruidosa
        np.random.seed(42)
        noise = np.random.normal(0, 0.5, size=self.clean_matrix.shape)
        self.noisy_matrix = self.clean_matrix + noise

    def test_svd_decompose(self):
        U, S, Vt = CryptoMathEngine.svd_decompose(self.noisy_matrix)
        
        # Verificar dimensiones de la SVD reducida
        M, N = self.noisy_matrix.shape
        min_dim = min(M, N)
        self.assertEqual(U.shape, (M, min_dim))
        self.assertEqual(S.shape, (min_dim,))
        self.assertEqual(Vt.shape, (min_dim, N))
        
        # Comprobar que los valores singulares están ordenados descendentemente
        self.assertTrue(np.all(np.diff(S) <= 0))

    def test_filter_noise_svd_components(self):
        # Modo 'components': Retener exactamente rango 1
        clean_reconstructed, k, S = CryptoMathEngine.filter_noise_svd(
            self.noisy_matrix, threshold_mode="components", value=1.0
        )
        self.assertEqual(k, 1)
        self.assertEqual(clean_reconstructed.shape, self.noisy_matrix.shape)

        # La aproximación de rango 1 debe estar más cerca de la limpia que de la ruidosa
        error_ruidosa = np.linalg.norm(self.noisy_matrix - self.clean_matrix)
        error_filtrada = np.linalg.norm(clean_reconstructed - self.clean_matrix)
        self.assertLess(error_filtrada, error_ruidosa)

    def test_filter_noise_svd_percentage(self):
        # Modo 'percentage': Retener componentes para explicar el 80% de la energía
        clean_reconstructed, k, S = CryptoMathEngine.filter_noise_svd(
            self.noisy_matrix, threshold_mode="percentage", value=0.80
        )
        self.assertTrue(1 <= k <= len(S))
        self.assertEqual(clean_reconstructed.shape, self.noisy_matrix.shape)

    def test_filter_noise_svd_hard(self):
        # Modo 'hard': Conservar valores singulares mayores que 2.0
        clean_reconstructed, k, S = CryptoMathEngine.filter_noise_svd(
            self.noisy_matrix, threshold_mode="hard", value=2.0
        )
        self.assertTrue(1 <= k <= len(S))

    def test_pca_project(self):
        # Filtrar ruido primero
        clean_reconstructed, _, _ = CryptoMathEngine.filter_noise_svd(
            self.noisy_matrix, threshold_mode="percentage", value=0.90
        )
        
        # Proyectar a 3 dimensiones
        pca_result = CryptoMathEngine.pca_project(clean_reconstructed, n_components=3)
        
        projected = pca_result["projected_data"]
        explained_variance = pca_result["explained_variance_ratio"]
        components = pca_result["components"]
        
        self.assertEqual(projected.shape, (clean_reconstructed.shape[0], 3))
        self.assertEqual(len(explained_variance), 3)
        self.assertEqual(components.shape, (3, clean_reconstructed.shape[1]))
        
        # La varianza explicada acumulada debe ser no vacía e incremental
        self.assertTrue(np.all(explained_variance > 0))

    def test_parameter_manager(self):
        manager = ParameterManager()
        config = manager.get_config()
        self.assertEqual(config["threshold_mode"], "percentage")
        self.assertEqual(config["threshold_value"], 0.90)
        self.assertEqual(config["pca_components"], 3)
        
        manager.update_parameters(mode="hard", value=5.5, pca_comps=2)
        config_updated = manager.get_config()
        self.assertEqual(config_updated["threshold_mode"], "hard")
        self.assertEqual(config_updated["threshold_value"], 5.5)
        self.assertEqual(config_updated["pca_components"], 2)

if __name__ == "__main__":
    unittest.main()
