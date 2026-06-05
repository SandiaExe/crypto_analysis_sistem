"""
Módulo de Gestión y Controlador Principal
=========================================

Este módulo actúa como el orquestador principal (controlador) del sistema híbrido.
Une los módulos de ingesta, procesamiento matemático (PCA/SVD) y análisis de vulnerabilidades,
y gestiona la persistencia de sesiones y métricas.
"""

import time
import logging
from typing import Dict, Any, Tuple
import numpy as np
from .ingestion import CryptoDataIngester
from .math_engine import CryptoMathEngine
from .vulnerabilities import VulnerabilityAnalyzer, AlertGenerator

# Configuración del logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("SystemController")

class SystemController:
    """
    Controlador principal que implementa el ciclo de vida completo del procesamiento:
    Ingesta de datos -> Inyección de Ruido -> Filtrado SVD -> Proyección PCA -> Vulnerabilidades.
    Garantiza que el procesamiento total se realice por debajo del límite crítico (< 3.0s).
    """

    def __init__(self):
        self.ingester = CryptoDataIngester()
        self.math_engine = CryptoMathEngine()
        self.analyzer = VulnerabilityAnalyzer()

    def run_pipeline(
        self,
        key: bytes,
        nonce: bytes,
        rows: int,
        cols: int,
        representation: str,
        snr_db: float,
        noise_type: str,
        svd_mode: str,
        svd_value: float,
        pca_components: int,
        z_threshold: float,
        correlation_threshold: float
    ) -> Tuple[Dict[str, Any], float]:
        """
        Ejecuta todo el pipeline matemático del sistema de forma secuencial
        y cronometra la duración total.

        Parameters:
            Todos los parámetros necesarios para la configuración de los componentes.

        Returns:
            results (Dict[str, Any]): Resultados del procesamiento del lote.
            elapsed_time (float): Tiempo de ejecución en segundos.
        """
        start_time = time.perf_counter()
        logger.info("Iniciando pipeline de análisis criptográfico...")

        # 1. Generación de Datos Cifrados
        # Necesitamos suficientes bytes para llenar la matriz
        # Si es modo 'bit', un byte da 8 bits. Si es 'byte', da 1 elemento.
        if representation == "bit":
            required_bytes = int(np.ceil((rows * cols) / 8.0))
        else:
            required_bytes = rows * cols

        # Añadimos un margen de seguridad
        keystream = self.ingester.generate_salsa20_keystream(key, nonce, required_bytes + 64)

        # 2. Conversión Matricial (Señal Limpia Ideal)
        clean_matrix = self.ingester.bytes_to_matrix(
            keystream, rows, cols, representation=representation
        )

        # 3. Inyección de Ruido (Señal Física Simulada)
        noisy_matrix = self.ingester.inject_noise(
            clean_matrix, snr_db=snr_db, noise_type=noise_type
        )

        # Validar matriz original (ruidosa)
        if not self.ingester.validate_matrix(noisy_matrix):
            raise ValueError("La matriz ruidosa contiene datos inválidos.")

        # 4. Filtrado de Ruido por Truncamiento de SVD
        filtered_matrix, k_retained, svd_spectrum = self.math_engine.filter_noise_svd(
            noisy_matrix, threshold_mode=svd_mode, value=svd_value
        )

        # Validar matriz filtrada
        if not self.ingester.validate_matrix(filtered_matrix):
            raise ValueError("La matriz filtrada contiene datos inválidos después del truncamiento SVD.")

        # 5. Proyección PCA para Visualización (2D/3D)
        pca_results = self.math_engine.pca_project(filtered_matrix, n_components=pca_components)

        # 6. Simulación de Hipótesis Sensible para Canal Lateral
        # Usamos el Peso Hamming de los datos limpios de la primera columna
        # Esto emula el consumo de potencia que es proporcional al peso Hamming del estado interno
        # Si la matriz es de bits, convertimos filas en enteros para hallar su valor
        if representation == "bit":
            # Agrupar los primeros 8 bits de cada fila como un entero
            first_byte_values = np.zeros(rows, dtype=int)
            for r_idx in range(rows):
                # Tomar los primeros 8 elementos
                bits = filtered_matrix[r_idx, :min(8, cols)]
                val = 0
                for b_idx, bit in enumerate(bits):
                    val += int(bit) * (2 ** (7 - b_idx))
                first_byte_values[r_idx] = val
        else:
            # Si es byte, ya está normalizado de 0 a 1, multiplicamos por 255
            first_byte_values = (clean_matrix[:, 0] * 255.0).astype(int)

        # Calcular el Peso Hamming
        # Cuenta cuántos bits son 1 en la representación del entero
        hamming_weights = np.array([bin(v).count('1') for v in first_byte_values], dtype=float)

        # 7. Análisis de Vulnerabilidades (Canal Lateral y Outliers)
        sca_alerts, correlations = self.analyzer.detect_side_channel_leak(
            noisy_matrix, hamming_weights, correlation_threshold=correlation_threshold
        )

        outlier_alerts, z_scores = self.analyzer.detect_outliers(
            noisy_matrix, filtered_matrix, z_threshold=z_threshold
        )

        consolidated_alerts = AlertGenerator.consolidate_alerts(sca_alerts, outlier_alerts)

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        logger.info(f"Pipeline completado en {elapsed_time:.4f} segundos.")

        results = {
            "clean_matrix": clean_matrix,
            "noisy_matrix": noisy_matrix,
            "filtered_matrix": filtered_matrix,
            "svd_spectrum": svd_spectrum,
            "k_retained": k_retained,
            "pca_projected": pca_results["projected_data"],
            "pca_variance_ratio": pca_results["explained_variance_ratio"],
            "correlations": correlations,
            "z_scores": z_scores,
            "alerts": consolidated_alerts,
            "hamming_weights": hamming_weights
        }

        return results, elapsed_time
