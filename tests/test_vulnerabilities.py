import unittest
import numpy as np
from backend.vulnerabilities import VulnerabilityAnalyzer, AlertGenerator

class TestVulnerabilityAnalyzer(unittest.TestCase):
    def setUp(self):
        # Generar datos de simulación
        np.random.seed(123)
        self.M = 100 # Número de trazas
        self.N = 20  # Longitud de cada traza
        
        # 1. Datos para prueba de fuga de canal lateral
        # Creamos una señal ruidosa
        self.sca_matrix = np.random.normal(0, 0.5, size=(self.M, self.N))
        
        # Crear una hipótesis secreta (vector de 100 elementos)
        self.secret_hypothesis = np.random.uniform(0, 10, size=self.M)
        
        # Inyectar una fuga fuerte de la hipótesis secreta en la columna index 5
        # La columna 5 será linealmente dependiente del secreto + un poco de ruido
        self.sca_matrix[:, 5] = 0.8 * self.secret_hypothesis + np.random.normal(0, 0.1, size=self.M)

        # 2. Datos para prueba de Outliers
        # Matriz limpia y matriz ruidosa
        self.clean_matrix = np.ones((self.M, self.N))
        self.noisy_matrix = self.clean_matrix + np.random.normal(0, 0.1, size=(self.M, self.N))
        
        # Inyectar un fallo activo (outlier) masivo en la fila index 12
        # Cambiamos completamente la firma de esa fila
        self.noisy_matrix[12, :] = 10.0  # Gran desviación de 1.0

    def test_detect_side_channel_leak(self):
        # Ejecutar análisis de fuga
        alerts, correlations = VulnerabilityAnalyzer.detect_side_channel_leak(
            self.sca_matrix, self.secret_hypothesis, correlation_threshold=0.5
        )
        
        # Debe haber al menos una alerta y debe ser en la muestra temporal 5
        self.assertGreater(len(alerts), 0)
        
        # Buscar la alerta que apunta a la columna 5
        found_col_5 = False
        for alert in alerts:
            if "Muestra Temporal 5" in alert["component"]:
                found_col_5 = True
                self.assertEqual(alert["type"], "SIDE_CHANNEL_LEAK")
                
        self.assertTrue(found_col_5)
        
        # La correlación en la columna 5 debe ser alta (cercana a 0.8 o mayor)
        self.assertGreater(abs(correlations[5]), 0.5)

    def test_detect_outliers(self):
        # Ejecutar análisis de outliers
        alerts, z_scores = VulnerabilityAnalyzer.detect_outliers(
            self.noisy_matrix, self.clean_matrix, z_threshold=3.0
        )
        
        # Debe haber detectado la anomalía en la fila 12
        self.assertGreater(len(alerts), 0)
        
        found_row_12 = False
        for alert in alerts:
            if "Traza de Datos 12" in alert["component"]:
                found_row_12 = True
                self.assertEqual(alert["type"], "INTEGRITY_TAMPERING")
                self.assertEqual(alert["severity"], "CRITICAL")
                
        self.assertTrue(found_row_12)
        
        # El Z-score de la fila 12 debe ser masivo (muy superior a 3.0)
        self.assertGreater(abs(z_scores[12]), 3.0)

    def test_consolidate_alerts(self):
        sca_alerts = [
            {"severity": "WARNING", "component": "A"},
            {"severity": "CRITICAL", "component": "B"}
        ]
        outlier_alerts = [
            {"severity": "WARNING", "component": "C"}
        ]
        
        consolidated = AlertGenerator.consolidate_alerts(sca_alerts, outlier_alerts)
        
        # Debe tener 3 alertas y la primera debe ser CRITICAL
        self.assertEqual(len(consolidated), 3)
        self.assertEqual(consolidated[0]["severity"], "CRITICAL")
        self.assertEqual(consolidated[0]["component"], "B")

if __name__ == "__main__":
    unittest.main()
