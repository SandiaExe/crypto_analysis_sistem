import unittest
from backend.controller import SystemController

class TestSystemController(unittest.TestCase):
    def setUp(self):
        self.controller = SystemController()
        # Clave y nonce fijos para pruebas
        self.key = b"12345678901234567890123456789012"
        self.nonce = b"12345678"

    def test_run_pipeline_success(self):
        # Configurar un lote razonable de 150 filas x 40 columnas
        # Se ejecuta todo el flujo matemático
        results, elapsed_time = self.controller.run_pipeline(
            key=self.key,
            nonce=self.nonce,
            rows=150,
            cols=40,
            representation="byte",
            snr_db=12.0,
            noise_type="gaussian",
            svd_mode="percentage",
            svd_value=0.85,
            pca_components=3,
            z_threshold=3.0,
            correlation_threshold=0.4
        )

        # Validaciones de tiempo de procesamiento
        self.assertLess(elapsed_time, 3.0, "El procesamiento matemático no debe exceder los 3 segundos.")

        # Validar la presencia de claves de resultados esperados
        self.assertIn("clean_matrix", results)
        self.assertIn("noisy_matrix", results)
        self.assertIn("filtered_matrix", results)
        self.assertIn("svd_spectrum", results)
        self.assertIn("k_retained", results)
        self.assertIn("pca_projected", results)
        self.assertIn("pca_variance_ratio", results)
        self.assertIn("correlations", results)
        self.assertIn("z_scores", results)
        self.assertIn("alerts", results)
        self.assertIn("hamming_weights", results)

        # Validar dimensiones de la proyección PCA
        self.assertEqual(results["pca_projected"].shape, (150, 3))
        self.assertEqual(len(results["correlations"]), 40)
        self.assertEqual(len(results["z_scores"]), 150)

if __name__ == "__main__":
    unittest.main()
