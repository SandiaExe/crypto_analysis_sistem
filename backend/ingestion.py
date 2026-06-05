"""
Módulo de Ingesta de Datos y Simulación
=======================================

Este módulo es responsable de emular la generación de datos cifrados usando el algoritmo
Salsa20 (vía PyCryptodome), inyectar ruido (electromagnético o térmico) y transformar los
flujos de datos en representaciones matriciales (M x N) aptas para análisis mediante PCA y SVD.

Justificación Matemática de la Representación Matricial y Limpieza:
------------------------------------------------------------------
En el análisis de seguridad de canales laterales o canales de comunicación ruidosos,
representamos un conjunto de M trazas de señal o bloques de datos, cada uno con N características
(por ejemplo, muestras de consumo de corriente en el tiempo o valores de bits de un keystream),
como una matriz X de tamaño M x N.

Bajo condiciones ideales, el estado criptográfico determinista subyacente de Salsa20 define
un subespacio de baja dimensionalidad. Sin embargo, las mediciones físicas introducen
ruido experimental (térmico, electromagnético o de cuantización) de tipo aditivo:
    Y = X + E
donde E es una matriz de ruido Gaussiano. Dado que el ruido está distribuido de forma
isotrópica en todo el espacio de dimensión N, mientras que la señal útil X está altamente
correlacionada y contenida en un subespacio de dimensión k << N, el análisis de valores
singulares (SVD) nos permitirá descomponer Y y separar los autovalores y valores singulares
dominantes (señal) de aquellos pequeños y uniformes que corresponden al ruido (E).
La conversión matricial adecuada y la inyección controlada de ruido en este módulo
sientan las bases para la posterior reconstrucción matemática y eliminación de ruido.
"""

import logging
from typing import Tuple, Optional
import numpy as np
from Crypto.Cipher import Salsa20

# Configuración del logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("DataIngester")

class CryptoDataIngester:
    """
    Clase encargada de la simulación de datos Salsa20, la conversión matricial,
    la inyección de ruido físico (Gaussiano/Electromagnético) y la validación de matrices.
    """

    @staticmethod
    def generate_salsa20_keystream(key: bytes, nonce: bytes, length: int) -> bytes:
        """
        Genera una secuencia de bytes pseudoaleatorios (keystream) simulando el cifrado Salsa20.

        Salsa20 utiliza una clave de 256 bits (32 bytes) y un nonce de 64 bits (8 bytes).
        El estado interno es una matriz de 4x4 palabras de 32 bits que se somete a
        20 rondas de transformaciones (dobles rondas).

        Parameters:
            key (bytes): Clave de 32 bytes.
            nonce (bytes): Nonce de 8 bytes.
            length (int): Cantidad de bytes de keystream a generar.

        Returns:
            bytes: Keystream generado.
        """
        if len(key) != 32:
            raise ValueError("La clave para Salsa20 debe ser estrictamente de 32 bytes.")
        if len(nonce) != 8:
            raise ValueError("El nonce para Salsa20 debe ser estrictamente de 8 bytes.")
        if length <= 0:
            raise ValueError("La longitud del keystream debe ser mayor que cero.")

        # Salsa20 en PyCryptodome requiere cifrar un bloque de ceros para obtener el puro keystream
        cipher = Salsa20.new(key=key, nonce=nonce)
        dummy_plaintext = b'\x00' * length
        keystream = cipher.encrypt(dummy_plaintext)
        logger.info(f"Keystream de Salsa20 generado con éxito. Longitud: {length} bytes.")
        return keystream

    @staticmethod
    def bytes_to_matrix(data: bytes, rows: int, cols: int, representation: str = "bit") -> np.ndarray:
        """
        Convierte una secuencia de bytes en una matriz real de dimensiones (rows x cols).

        Justificación de las Representaciones:
        1. Representación 'bit': Cada byte se expande en 8 valores binarios {0.0, 1.0}.
           Esto es ideal para analizar dependencias de bits a nivel de registros internos.
        2. Representación 'byte': Cada byte se mapea a un valor flotante normalizado en [0.0, 1.0] o [-1.0, 1.0].
           Emula una señal analógica digitalizada donde la amplitud corresponde al valor del byte.

        Parameters:
            data (bytes): Flujo de datos criptográficos de entrada.
            rows (int): Número de filas (M) de la matriz de salida.
            cols (int): Número de columnas (N) de la matriz de salida.
            representation (str): Tipo de representación ('bit' o 'byte').

        Returns:
            np.ndarray: Matriz de tipo float64 y dimensiones (rows, cols).
        """
        required_elements = rows * cols

        if representation == "bit":
            # Cada byte proporciona 8 bits
            total_bits_available = len(data) * 8
            if total_bits_available < required_elements:
                raise ValueError(
                    f"Datos insuficientes para la matriz de bits ({rows}x{cols}={required_elements}). "
                    f"Disponibles: {total_bits_available} bits."
                )
            
            # Convertir bytes a un array de bits
            bit_array = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
            # Seleccionar los necesarios y convertirlos a punto flotante de precisión doble
            matrix = bit_array[:required_elements].astype(np.float64)
            
        elif representation == "byte":
            if len(data) < required_elements:
                raise ValueError(
                    f"Datos insuficientes para la matriz de bytes ({rows}x{cols}={required_elements}). "
                    f"Disponibles: {len(data)} bytes."
                )
            # Convertir a flotantes y normalizar al rango [0, 1]
            byte_array = np.frombuffer(data, dtype=np.uint8)[:required_elements].astype(np.float64)
            matrix = byte_array / 255.0
            
        else:
            raise ValueError("Representación no soportada. Use 'bit' o 'byte'.")

        # Redimensionar a la estructura M x N requerida
        reshaped_matrix = matrix.reshape((rows, cols))
        logger.info(f"Matriz criptográfica creada con dimensiones {rows}x{cols} usando representación '{representation}'.")
        return reshaped_matrix

    @staticmethod
    def inject_noise(matrix: np.ndarray, snr_db: float, noise_type: str = "gaussian") -> np.ndarray:
        """
        Inyecta ruido simulado (térmico o electromagnético) en la matriz criptográfica.

        Justificación Matemática:
        La relación señal-ruido en decibelios (SNR_dB) define la relación entre la potencia de
        la señal útil (P_signal) y la potencia del ruido aditivo (P_noise):
            SNR_dB = 10 * log10(P_signal / P_noise)
            => P_noise = P_signal / (10^(SNR_dB / 10))

        Para ruido Gaussiano aditivo blanco (AWGN):
            Ruido ~ N(0, sigma^2), donde sigma = sqrt(P_noise)

        El ruido altera los valores de la matriz simulando la captura imperfecta de una traza
        de canal lateral o interferencias electromagnéticas durante la transmisión de la clave.

        Parameters:
            matrix (np.ndarray): Matriz original (señal limpia).
            snr_db (float): Relación Señal/Ruido en Decibelios (SNR dB). Valores menores implican más ruido.
            noise_type (str): Tipo de ruido ('gaussian' o 'uniform').

        Returns:
            np.ndarray: Matriz ruidosa resultante.
        """
        if matrix.size == 0:
            raise ValueError("La matriz de entrada está vacía.")

        # Calcular la potencia de la señal (varianza de los datos o energía media)
        # Usamos la varianza si asumimos que la señal varía en torno a un valor de reposo,
        # o la media cuadrática (potencia media) si es una señal con componente DC.
        signal_power = np.mean(matrix ** 2)
        if signal_power == 0:
            # Evitar división por cero si la matriz es completamente nula
            signal_power = 1.0

        # Calcular la potencia del ruido requerida a partir del SNR en dB
        snr_linear = 10 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear
        sigma = np.sqrt(noise_power)

        if noise_type == "gaussian":
            noise = np.random.normal(0, sigma, size=matrix.shape)
        elif noise_type == "uniform":
            # Para distribución uniforme con varianza = noise_power:
            # Varianza de U(-a, a) es a^2 / 3 => a = sqrt(3 * noise_power)
            a = np.sqrt(3.0 * noise_power)
            noise = np.random.uniform(-a, a, size=matrix.shape)
        else:
            raise ValueError("Tipo de ruido no soportado. Elija 'gaussian' o 'uniform'.")

        noisy_matrix = matrix + noise
        logger.info(f"Ruido tipo '{noise_type}' inyectado. SNR: {snr_db} dB, Potencia del Ruido (sigma^2): {noise_power:.6f}.")
        return noisy_matrix

    @staticmethod
    def validate_matrix(matrix: np.ndarray) -> bool:
        """
        Validador de Datos: Verifica la integridad de la matriz.

        Verifica:
        1. Que sea una instancia válida de np.ndarray.
        2. Que no contenga valores faltantes (NaN) ni infinitos (Inf).
        3. Que tenga al menos 2 dimensiones y no esté vacía.

        Parameters:
            matrix (np.ndarray): Matriz a validar.

        Returns:
            bool: True si la matriz es válida y consistente para procesamiento algebraico.
        """
        if not isinstance(matrix, np.ndarray):
            logger.error("Error de validación: El objeto no es un numpy.ndarray.")
            return False

        if matrix.size == 0:
            logger.error("Error de validación: La matriz está vacía.")
            return False

        if len(matrix.shape) < 2:
            logger.error("Error de validación: La matriz debe tener al menos 2 dimensiones (M x N).")
            return False

        if np.any(np.isnan(matrix)):
            logger.error("Error de validación: La matriz contiene valores NaN.")
            return False

        if np.any(np.isinf(matrix)):
            logger.error("Error de validación: La matriz contiene valores infinitos (Inf).")
            return False

        logger.info("Validación de matriz completada con éxito. Datos íntegros.")
        return True
