"""
Módulo del Motor Matemático (PCA/SVD)
=====================================

Este módulo implementa el núcleo algebraico de cómputo para la reducción de ruido y la
proyección de baja dimensionalidad en el análisis de señales y claves criptográficas.

Justificación Matemática Detallada del Filtrado de Ruido por Truncamiento de SVD:
---------------------------------------------------------------------------------
Dada una matriz ruidosa Y de dimensiones M x N, la descomposición en valores singulares (SVD)
se define como:
    Y = U * Sigma * V^T
donde:
    - U es una matriz ortogonal de tamaño M x M (vectores singulares izquierdos).
    - Sigma es una matriz diagonal de tamaño M x N con los valores singulares ordenados de
      mayor a menor (sigma_1 >= sigma_2 >= ... >= sigma_min >= 0).
    - V es una matriz ortogonal de tamaño N x N (vectores singulares derechos).

El espectro de valores singulares proporciona una medida de la varianza capturada por cada
dirección ortogonal. En presencia de ruido Gaussiano aditivo blanco (AWGN):
    Y = X + E
- La señal útil X (el estado o keystream de Salsa20) tiene una fuerte correlación interna,
  lo que significa que su energía se concentra en los primeros k valores singulares dominantes.
- El ruido E es isotrópico y aleatorio, por lo que su energía se distribuye uniformemente
  a lo largo de todas las dimensiones, manifestándose en una larga "cola" de valores
  singulares pequeños pero no nulos (el piso de ruido).

El Filtro de Ruido por Truncamiento de SVD aplica el teorema de Eckart-Young-Mirsky, que
establece que la mejor aproximación de rango k para una matriz dada en términos de la norma
de Frobenius se obtiene reteniendo únicamente los k valores singulares mayores y haciendo el
resto cero:
    X_clean = U_k * Sigma_k * V_k^T
donde:
    - U_k contiene las primeras k columnas de U.
    - Sigma_k es una matriz diagonal de k x k con los k mayores valores singulares.
    - V_k^T contiene las primeras k filas de V^T.

Al eliminar los componentes menores (valores singulares correspondientes al ruido), se filtra
la varianza no correlacionada de la señal física sin destruir la estructura subyacente.

Análisis de Componentes Principales (PCA):
------------------------------------------
Una vez limpia la señal, el Motor PCA proyecta la matriz reconstituida en un espacio bidimensional
o tridimensional (e.g., k = 2 o k = 3 componentes principales) maximizando la varianza de la
proyección. Esto permite:
1. Visualizar clústeres o agrupaciones de estados criptográficos en 3D a alta velocidad (>30 FPS).
2. Detectar desviaciones estadísticas que revelen fugas de canal lateral u outliers.
"""

import logging
from typing import Tuple, Dict, Any, Union
import numpy as np
from scipy.linalg import svd
from sklearn.decomposition import PCA

# Configuración del logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("MathEngine")

class CryptoMathEngine:
    """
    Motor matemático que concentra las operaciones avanzadas de Álgebra Lineal Computacional:
    Descomposición SVD, filtrado por truncamiento y reducción de dimensionalidad por PCA.
    """

    @staticmethod
    def svd_decompose(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calcula la Descomposición en Valores Singulares (SVD) reducida para optimizar
        el tiempo de procesamiento y no exceder los límites temporales (< 3.0s).

        Usa 'full_matrices=False' para calcular la SVD económica (de tamaño delgado),
        donde si M >= N, U tiene dimensiones M x N y V^T tiene dimensiones N x N. Esto reduce
        drásticamente la complejidad computacional de O(M^3) a O(M * N^2).

        Parameters:
            matrix (np.ndarray): Matriz real M x N a descomponer.

        Returns:
            U (np.ndarray): Matriz de vectores singulares izquierdos (M x min(M, N)).
            S (np.ndarray): Array 1D con los valores singulares ordenados descendentemente (min(M, N),).
            Vt (np.ndarray): Matriz de vectores singulares derechos (min(M, N) x N).
        """
        if matrix.ndim != 2:
            raise ValueError("SVD requiere una matriz estrictamente bidimensional (M x N).")

        # Ejecución optimizada de SVD usando la biblioteca SciPy
        U, S, Vt = svd(matrix, full_matrices=False)
        logger.info(f"SVD calculada con éxito. U: {U.shape}, S: {S.shape}, Vt: {Vt.shape}")
        return U, S, Vt

    @staticmethod
    def filter_noise_svd(
        matrix: np.ndarray,
        threshold_mode: str = "percentage",
        value: float = 0.90
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """
        Limpia la matriz de entrada eliminando el ruido mediante truncamiento de valores singulares.

        Soporta tres modos de umbralización:
        1. 'components': Mantiene un número entero fijo de componentes principales (k).
        2. 'percentage': Mantiene los componentes necesarios para explicar una proporción acumulada
           de la suma de valores singulares (varianza acumulada explicada, por defecto 90%).
        3. 'hard': Conserva valores singulares mayores que un umbral flotante absoluto (sigma > value).

        Parameters:
            matrix (np.ndarray): Matriz original ruidosa Y.
            threshold_mode (str): Estrategia de filtrado ('components', 'percentage', 'hard').
            value (float): Parámetro de corte correspondiente al modo seleccionado.

        Returns:
            clean_matrix (np.ndarray): Matriz reconstruida sin ruido (rango k).
            k (int): Número de componentes (valores singulares) retenidos.
            S (np.ndarray): Espectro de valores singulares completo original (para graficar varianza).
        """
        # 1. Obtener la descomposición SVD de la matriz
        U, S, Vt = CryptoMathEngine.svd_decompose(matrix)
        n_values = len(S)

        # 2. Determinar el rango de truncamiento (k)
        if threshold_mode == "components":
            k = int(clip(value, 1, n_values))
        elif threshold_mode == "percentage":
            # Calcular la energía acumulada (suma acumulada de valores singulares)
            cumulative_energy = np.cumsum(S) / np.sum(S)
            # Encontrar el primer índice donde se supera el porcentaje deseado (e.g. 0.90)
            indices = np.where(cumulative_energy >= value)[0]
            k = int(indices[0] + 1) if len(indices) > 0 else n_values
        elif threshold_mode == "hard":
            # Filtrar valores singulares estrictamente superiores al valor de corte
            indices = np.where(S >= value)[0]
            k = int(indices[-1] + 1) if len(indices) > 0 else 1
        else:
            raise ValueError("Modo de umbral no soportado. Use 'components', 'percentage' o 'hard'.")

        logger.info(f"Filtrado SVD: Reteniendo k={k} de {n_values} valores singulares (Modo: {threshold_mode}, Valor: {value}).")

        # 3. Reconstrucción truncada: X_clean = U_k * diag(Sigma_k) * V_k^T
        # Multiplicación optimizada: escalar las columnas de U con Sigma y luego multiplicar por Vt
        U_k = U[:, :k]
        S_k = S[:k]
        Vt_k = Vt[:k, :]

        # X_clean = (U_k * S_k) @ Vt_k
        clean_matrix = np.dot(U_k * S_k, Vt_k)
        return clean_matrix, k, S

    @staticmethod
    def pca_project(
        clean_matrix: np.ndarray,
        n_components: int = 3
    ) -> Dict[str, Any]:
        """
        Proyecta la señal limpia en un subespacio de baja dimensionalidad (2D o 3D) mediante PCA.

        Esta proyección permite visualizar patrones de agrupación de los estados criptográficos
        e identificar anomalías de manera visual a alta frecuencia (>30 FPS en el cliente).

        Parameters:
            clean_matrix (np.ndarray): Matriz previamente filtrada.
            n_components (int): Número de componentes principales destino (usualmente 3 para visualización 3D).

        Returns:
            Dict[str, Any] con:
                - 'projected_data' (np.ndarray): Matriz reducida de tamaño M x n_components.
                - 'explained_variance_ratio' (np.ndarray): Varianza explicada por cada componente.
                - 'components' (np.ndarray): Los componentes principales (loadings) del espacio original.
        """
        # Limitar componentes si la matriz es más pequeña que n_components
        max_components = min(clean_matrix.shape[0], clean_matrix.shape[1])
        actual_components = min(n_components, max_components)

        pca = PCA(n_components=actual_components)
        projected_data = pca.fit_transform(clean_matrix)

        logger.info(
            f"PCA completado: Proyectado de {clean_matrix.shape} a {projected_data.shape}. "
            f"Varianza explicada total: {np.sum(pca.explained_variance_ratio_)*100:.2f}%."
        )

        return {
            "projected_data": projected_data,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "components": pca.components_
        }


def clip(val: float, min_val: float, max_val: float) -> float:
    """Función auxiliar de ayuda para recortar límites numéricos."""
    return max(min_val, min(val, max_val))


class ParameterManager:
    """
    Gestor de Parámetros interactivos: permite al controlador del backend y a la
    interfaz de visualización regular dinámicamente los umbrales de truncamiento y
    componentes de PCA en tiempo real.
    """
    def __init__(self, default_mode: str = "percentage", default_value: float = 0.90, default_pca_components: int = 3):
        self.threshold_mode = default_mode
        self.threshold_value = default_value
        self.pca_components = default_pca_components

    def update_parameters(self, mode: str, value: float, pca_comps: int) -> None:
        """
        Actualiza el estado de los filtros del motor matemático.
        """
        if mode not in ["components", "percentage", "hard"]:
            raise ValueError("Modo inválido.")
        self.threshold_mode = mode
        self.threshold_value = value
        self.pca_components = pca_comps
        logger.info(f"Parámetros actualizados: Modo={mode}, Valor={value}, Componentes PCA={pca_comps}")

    def get_config(self) -> Dict[str, Any]:
        """
        Retorna la configuración actual.
        """
        return {
            "threshold_mode": self.threshold_mode,
            "threshold_value": self.threshold_value,
            "pca_components": self.pca_components
        }
