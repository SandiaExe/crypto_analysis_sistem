import unittest
import numpy as np
from backend.ingestion import CryptoDataIngester

class TestCryptoDataIngester(unittest.TestCase):
    def setUp(self):
        # Configurar clave y nonce fijos para pruebas repetibles
        # Salsa20 requiere clave de 32 bytes y nonce de 8 bytes
        self.key = b"12345678901234567890123456789012"
        self.nonce = b"12345678"
        self.ingester = CryptoDataIngester()

    def test_generate_salsa20_keystream(self):
        # Probar la generación exitosa
        length = 100
        keystream = self.ingester.generate_salsa20_keystream(self.key, self.nonce, length)
        self.assertEqual(len(keystream), length)
        self.assertIsInstance(keystream, bytes)

        # Probar validaciones de longitud de clave y nonce
        with self.assertRaises(ValueError):
            self.ingester.generate_salsa20_keystream(b"shortkey", self.nonce, length)
        with self.assertRaises(ValueError):
            self.ingester.generate_salsa20_keystream(self.key, b"shortn", length)
        with self.assertRaises(ValueError):
            self.ingester.generate_salsa20_keystream(self.key, self.nonce, -1)

    def test_bytes_to_matrix_bit(self):
        # 16 bytes = 128 bits. Hacemos una matriz de 10x10 = 100 elementos.
        data = b"\xff" * 16
        rows, cols = 10, 10
        matrix = self.ingester.bytes_to_matrix(data, rows, cols, representation="bit")
        
        self.assertEqual(matrix.shape, (rows, cols))
        # Como los bytes son todo \xff (11111111 en binario), la matriz de bits debe ser todo unos
        np.testing.assert_array_equal(matrix, np.ones((rows, cols)))

    def test_bytes_to_matrix_byte(self):
        # 100 bytes para una matriz de 10x10
        data = bytes(range(100))
        rows, cols = 10, 10
        matrix = self.ingester.bytes_to_matrix(data, rows, cols, representation="byte")
        
        self.assertEqual(matrix.shape, (rows, cols))
        # El primer valor (0) debe ser 0.0, y los siguientes deben incrementarse linealmente
        self.assertAlmostEqual(matrix[0, 0], 0.0)
        self.assertAlmostEqual(matrix[0, 1], 1.0 / 255.0)

    def test_bytes_to_matrix_insufficient_data(self):
        # Intentar crear una matriz más grande que los datos disponibles
        data = b"\x00" * 5
        with self.assertRaises(ValueError):
            self.ingester.bytes_to_matrix(data, 10, 10, representation="byte")
        with self.assertRaises(ValueError):
            self.ingester.bytes_to_matrix(data, 10, 10, representation="bit")

    def test_inject_noise_gaussian(self):
        # Matriz de unos de 20x20
        clean_matrix = np.ones((20, 20))
        # Inyectamos ruido con SNR de 10 dB
        noisy_matrix = self.ingester.inject_noise(clean_matrix, snr_db=10.0, noise_type="gaussian")
        
        self.assertEqual(noisy_matrix.shape, clean_matrix.shape)
        # La matriz ruidosa debe ser diferente a la limpia
        self.assertFalse(np.array_equal(noisy_matrix, clean_matrix))
        
        # El promedio debe estar cerca de 1.0 si es ruido Gaussiano de media cero
        self.assertAlmostEqual(np.mean(noisy_matrix), 1.0, places=1)

    def test_validate_matrix(self):
        valid_matrix = np.random.rand(10, 10)
        self.assertTrue(self.ingester.validate_matrix(valid_matrix))

        # Matriz con NaN
        invalid_nan = valid_matrix.copy()
        invalid_nan[0, 0] = np.nan
        self.assertFalse(self.ingester.validate_matrix(invalid_nan))

        # Matriz con Inf
        invalid_inf = valid_matrix.copy()
        invalid_inf[0, 0] = np.inf
        self.assertFalse(self.ingester.validate_matrix(invalid_inf))

        # Objeto no matricial (ej. lista)
        self.assertFalse(self.ingester.validate_matrix([1, 2, 3]))

        # Matriz unidimensional
        self.assertFalse(self.ingester.validate_matrix(np.array([1.0, 2.0])))

if __name__ == "__main__":
    unittest.main()
