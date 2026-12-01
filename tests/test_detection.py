import tempfile
import unittest

import cv2
import numpy as np

import script


def desenhar_grade(imagem, x, y, largura, altura, cor):
    cv2.rectangle(imagem, (x, y), (x + largura, y + altura), cor, 8)
    for indice in range(1, 6):
        cx = x + round(largura * indice / 6)
        cv2.line(imagem, (cx, y), (cx, y + altura), cor, 6)
    for indice in range(1, 4):
        cy = y + round(altura * indice / 4)
        cv2.line(imagem, (x, cy), (x + largura, cy), cor, 6)


class DetectionTests(unittest.TestCase):
    def test_detecta_grade_em_cores_diferentes(self):
        cores = [(0, 255, 255), (255, 0, 0), (0, 0, 255),
                 (0, 255, 0), (255, 0, 255)]
        for cor in cores:
            with self.subTest(cor=cor):
                imagem = np.zeros((720, 1280, 3), dtype=np.uint8)
                desenhar_grade(imagem, 100, 150, 400, 300, cor)

                caixas = script.achar_grades(imagem)

                self.assertEqual(len(caixas), 1)
                x, y, largura, altura = caixas[0]
                self.assertAlmostEqual(x + largura / 2, 300, delta=10)
                self.assertAlmostEqual(y + altura / 2, 300, delta=10)

    def test_detecta_todas_as_grades_no_frame(self):
        imagem = np.zeros((720, 1280, 3), dtype=np.uint8)
        desenhar_grade(imagem, 100, 150, 400, 300, (0, 255, 255))
        desenhar_grade(imagem, 650, 150, 400, 300, (255, 0, 0))

        caixas = script.achar_grades(imagem)

        self.assertEqual(len(caixas), 2)

    def test_configura_matriz_conforme_orientacao(self):
        colunas, linhas, tamanho, celulas = script.configuracao_grade((0, 0, 400, 300))
        self.assertEqual((colunas, linhas, tamanho), (6, 4, (600, 400)))
        self.assertEqual(len(celulas), 24)

        colunas, linhas, tamanho, celulas = script.configuracao_grade((0, 0, 300, 400))
        self.assertEqual((colunas, linhas, tamanho), (4, 6, (400, 600)))
        self.assertEqual(len(celulas), 24)

    def test_associa_sessoes_independentes_a_grades_em_movimento(self):
        primeira = {'ultima_caixa': (100, 150, 400, 300), 'sem_grade': 1}
        segunda = {'ultima_caixa': (650, 150, 400, 300), 'sem_grade': 1}
        caixas = [(660, 150, 400, 300), (110, 150, 400, 300)]

        associacoes = script.associar_caixas([primeira, segunda], caixas)

        self.assertIs(associacoes[0], segunda)
        self.assertIs(associacoes[1], primeira)

    def test_fecha_sessao_horizontal_com_matriz_de_seis_por_quatro(self):
        colunas, linhas, tamanho, celulas = script.configuracao_grade((0, 0, 400, 300))
        sessao = {
            'id': 1,
            'frame_inicio': 1,
            'frame_fim': 5,
            'data_hora_inicio': '2026-01-01 00:00:00',
            'data_hora_fim': '2026-01-01 00:00:01',
            'visualizacoes': [],
            'frames': 5,
            'borrados': 0,
            'votos_vazia': np.zeros(linhas * colunas),
            'soma_pixels': np.zeros(linhas * colunas),
            'melhor_img': np.zeros((tamanho[1], tamanho[0], 3), dtype=np.uint8),
            'colunas': colunas,
            'linhas': linhas,
            'celulas': celulas,
        }
        registros = []

        with tempfile.TemporaryDirectory() as pasta_rel:
            script.fechar_sessao(sessao, registros, pasta_rel)

        self.assertEqual(len(registros[0]['posicoes']), 24)
        self.assertEqual(max(p['linha'] for p in registros[0]['posicoes']), 4)
        self.assertEqual(max(p['coluna'] for p in registros[0]['posicoes']), 6)


if __name__ == '__main__':
    unittest.main()
