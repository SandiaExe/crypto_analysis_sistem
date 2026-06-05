"""
Módulo de Análisis de Vulnerabilidades
======================================

Este módulo se encarga de analizar las señales criptográficas reducidas y procesadas
para identificar vulnerabilidades críticas, emulando la detección de ataques en una
institución de salud.

Justificación Matemática del Análisis de Canal Lateral y Detección de Outliers:
-------------------------------------------------------------------------------
1. Detección de Fugas de Canal Lateral (Side-Channel Leakage):
   Los ataques de canal lateral (SCA), como el Análisis de Correlación Electromagnética (CEMA)
   o de Potencia (CPA), explotan la dependencia estadística entre los datos físicos medidos X
   (amplitud de señal, voltaje) y un valor intermedio de la clave criptográfica.
   
   Calculamos el coeficiente de correlación de Pearson r entre cada columna (muestra temporal t)
   de la matriz de trazas X y un vector de hipótesis de consumo h (por ejemplo, el Peso Hamming
   de un byte del keystream de Salsa20):
       r_t = Cov(X_t, h) / (sigma_X_t * sigma_h)
   
   Si |r_t| supera un determinado umbral crítico (por ejemplo, 0.35), se diagnostica una
   fuga de información en el instante de tiempo t, indicando que el hardware revela de forma
   involuntaria información del estado interno o de la clave.

2. Detección de Anomalías e Inyecciones de Fallos (Outliers):
   Los ataques activos por inyección de fallos o las alteraciones físicas de hardware
   maliciosas introducen anomalías estructurales en las señales que se apartan del comportamiento
   criptográfico regular.
   
   Para detectar estas anomalías, calculamos el error de reconstrucción (L2) entre la traza ruidosa
   original Y_i y la reconstrucción limpia truncada por SVD X_clean_i:
       e_i = || Y_i - X_clean_i ||_2
   
   Dado que X_clean_i reside en el subespacio de señales criptográficas legítimas, una anomalía
   física o un fallo inyectado no se proyectará correctamente sobre el subespacio k-dimensional
   y presentará un error de reconstrucción atípicamente grande. Calculamos la puntuación Z (Z-score)
   de los errores:
       Z_i = (e_i - mu_e) / sigma_e
   donde mu_e y sigma_e son la media y desviación estándar de los errores del lote.
   Si Z_i > umbral (e.g. 3.0), la traza i es marcada como Outlier (anomalía de integridad).
"""

import logging
from typing import List, Dict, Any, Tuple
import numpy as np

# Configuración del logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("VulnerabilityAnalyzer")

class VulnerabilityAnalyzer:
    """
    Analizador estadístico de vulnerabilidades criptográficas en señales procesadas.
    Permite detectar fugas de información y anomalías de hardware/inyecciones de fallos.
    """

    @staticmethod
    def detect_side_channel_leak(
        matrix: np.ndarray,
        target_hypothesis: np.ndarray,
        correlation_threshold: float = 0.35
    ) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """
        Detecta fugas de canal lateral calculando la correlación de Pearson entre las
        muestras temporales de las trazas de señal y un vector de hipótesis sensible.

        Parameters:
            matrix (np.ndarray): Matriz de trazas (M x N), donde M es el número de trazas
                                 y N es la longitud temporal del registro.
            target_hypothesis (np.ndarray): Vector (M,) con el valor intermedio hipotético.
            correlation_threshold (float): Umbral de correlación absoluto para emitir alerta.

        Returns:
            alerts (List[Dict[str, Any]]): Lista de alertas con detalles del canal que fuga.
            correlations (np.ndarray): Vector de correlaciones de longitud N.
        """
        M, N = matrix.shape
        if len(target_hypothesis) != M:
            raise ValueError("La longitud del vector de hipótesis debe coincidir con el número de filas (trazas).")

        correlations = np.zeros(N)
        alerts = []

        # Calcular correlación para cada instante de tiempo t (columna)
        # Evitar división por cero si la varianza es cero
        std_h = np.std(target_hypothesis)
        if std_h == 0:
            logger.warning("La hipótesis objetivo tiene varianza cero. Correlación indefinida.")
            return alerts, correlations

        for t in range(N):
            trace_col = matrix[:, t]
            std_t = np.std(trace_col)
            if std_t == 0:
                correlations[t] = 0.0
                continue
            
            # Coeficiente de correlación de Pearson
            r = np.corrcoef(trace_col, target_hypothesis)[0, 1]
            if np.isnan(r):
                r = 0.0
            correlations[t] = r

            # Generar alerta si supera el umbral crítico
            if abs(r) >= correlation_threshold:
                alerts.append({
                    "type": "SIDE_CHANNEL_LEAK",
                    "severity": "WARNING" if abs(r) < 0.6 else "CRITICAL",
                    "component": f"Muestra Temporal {t}",
                    "metric": f"Correlación r = {r:.4f}",
                    "description": (
                        f"Fuga potencial detectada en el instante {t}. El consumo/emisión físico "
                        f"se correlaciona estadísticamente con la variable secreta."
                    )
                })

        if alerts:
            logger.warning(f"Se detectaron {len(alerts)} puntos de fuga de canal lateral.")
        else:
            logger.info("No se detectaron fugas de canal lateral significativas.")

        return alerts, correlations

    @staticmethod
    def detect_outliers(
        original_matrix: np.ndarray,
        clean_matrix: np.ndarray,
        z_threshold: float = 3.0
    ) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """
        Detecta outliers y modificaciones maliciosas (inyecciones de fallos/tampering)
        basándose en el error de reconstrucción cuadrático medio residual (RMSE).

        Parameters:
            original_matrix (np.ndarray): Matriz ruidosa original Y (M x N).
            clean_matrix (np.ndarray): Matriz reconstruida y filtrada X_clean (M x N).
            z_threshold (float): Umbral de puntuación Z para clasificar una traza como anomalía.

        Returns:
            alerts (List[Dict[str, Any]]): Lista de alertas por anomalía de datos.
            z_scores (np.ndarray): Array de Z-scores para cada una de las M trazas.
        """
        if original_matrix.shape != clean_matrix.shape:
            raise ValueError("Las matrices original y limpia deben tener las mismas dimensiones.")

        # Calcular el error cuadrático medio por fila (RMSE)
        # representa la distancia residual que no se pudo modelar con el subespacio k-dimensional
        residuals = original_matrix - clean_matrix
        rmse_per_trace = np.sqrt(np.mean(residuals ** 2, axis=1))

        mean_rmse = np.mean(rmse_per_trace)
        std_rmse = np.std(rmse_per_trace)

        if std_rmse == 0:
            std_rmse = 1e-9  # Evitar división por cero

        # Calcular Z-score para normalizar los errores
        z_scores = (rmse_per_trace - mean_rmse) / std_rmse
        alerts = []

        # Identificar trazas atípicas
        outlier_indices = np.where(np.abs(z_scores) >= z_threshold)[0]

        for idx in outlier_indices:
            alerts.append({
                "type": "INTEGRITY_TAMPERING",
                "severity": "CRITICAL" if abs(z_scores[idx]) > 4.5 else "WARNING",
                "component": f"Traza de Datos {idx}",
                "metric": f"Z-score = {z_scores[idx]:.2f} (RMSE: {rmse_per_trace[idx]:.4f})",
                "description": (
                    f"La muestra número {idx} presenta un error de reconstrucción atípico. "
                    f"Esto sugiere una inyección física de fallos, hardware alterado o corrupción severa."
                )
            })

        if alerts:
            logger.warning(f"Se detectaron {len(alerts)} trazas anómalas en el lote.")
        else:
            logger.info("Análisis de anomalías completado. Integridad del lote validada.")

        return alerts, z_scores


class AlertGenerator:
    """
    Consolidador de alertas de seguridad del sistema.
    Estructura y formatea las alertas matemáticas para consumo del Frontend.
    """
    @staticmethod
    def consolidate_alerts(
        sca_alerts: List[Dict[str, Any]],
        outlier_alerts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Combina todas las alertas ordenándolas por nivel de gravedad (CRITICAL > WARNING).
        """
        all_alerts = sca_alerts + outlier_alerts
        severity_weight = {"CRITICAL": 3, "WARNING": 2, "INFO": 1}
        
        # Ordenar descendentemente por peso de severidad
        sorted_alerts = sorted(
            all_alerts,
            key=lambda x: severity_weight.get(x.get("severity", "INFO"), 0),
            reverse=True
        )
        return sorted_alerts
