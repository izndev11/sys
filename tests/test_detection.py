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


def criar_celula_marrom(com_garrafa, centro_x=44, escala=1.0):
    celula = np.full((88, 88, 3), (55, 68, 85), dtype=np.uint8)
    cv2.line(celula, (0, 65), (87, 65), (80, 90, 110), 2)
    if com_garrafa:
        meia_largura = round(25 * escala)
        cv2.rectangle(
            celula, (centro_x - meia_largura, 18),
            (centro_x + meia_largura, 87), (12, 22, 33), -1)
        cv2.ellipse(celula, (centro_x, 22),
                    (round(22 * escala), round(15 * escala)),
                    0, 0, 360, (125, 135, 145), -1)
        cv2.ellipse(celula, (centro_x, 22),
                    (round(14 * escala), round(9 * escala)),
                    0, 0, 360, (18, 24, 28), -1)
        cv2.ellipse(celula, (centro_x, 22),
                    (max(3, round(8 * escala)), max(2, round(5 * escala))),
                    0, 0, 360, (5, 8, 9), -1)
        cv2.line(celula, (centro_x - meia_largura + 4, 46),
                 (centro_x + meia_largura - 4, 46), (70, 80, 95), 2)
    return celula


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

    def test_roi_restringe_a_busca_a_regiao_configurada(self):
        imagem = np.zeros((720, 1280, 3), dtype=np.uint8)
        desenhar_grade(imagem, 200, 150, 300, 450, (0, 255, 255))
        desenhar_grade(imagem, 800, 150, 300, 450, (255, 0, 0))
        roi = ((0.1, 0.1), (0.8, 0.1), (0.8, 0.9), (0.1, 0.9))

        caixas = script.achar_grades(imagem, roi=roi)

        self.assertEqual(len(caixas), 1)
        self.assertLess(caixas[0][0] + caixas[0][2] / 2, 600)

    def test_rejeita_grade_encostada_na_borda_ou_com_proporcao_invalida(self):
        imagem = np.zeros((720, 1280, 3), dtype=np.uint8)
        desenhar_grade(imagem, 0, 150, 300, 450, (0, 255, 255))
        desenhar_grade(imagem, 650, 150, 400, 100, (255, 0, 0))

        self.assertEqual(script.achar_grades(imagem), [])

    def test_roi_invalida_gera_erro_explicito(self):
        imagem = np.zeros((720, 1280, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            script.achar_grades(imagem, roi=((0.1, 0.1), (1.2, 0.2), (0.2, 0.8)))

    def test_detecta_caixas_de_cores_diferentes_no_mesmo_frame(self):
        imagem = np.zeros((720, 1280, 3), dtype=np.uint8)
        desenhar_grade(imagem, 100, 150, 300, 450, (0, 255, 255))
        desenhar_grade(imagem, 650, 150, 300, 450, (170, 170, 170))

        caixas = script.achar_grades(imagem)

        self.assertEqual(len(caixas), 2)

    def test_detecta_caixa_pequena_com_cor_de_baixa_saturacao(self):
        imagem = np.zeros((480, 640, 3), dtype=np.uint8)
        hsv_cor = np.array([[[15, 30, 150]]], dtype=np.uint8)
        cor = tuple(int(v) for v in cv2.cvtColor(
            hsv_cor, cv2.COLOR_HSV2BGR)[0, 0])
        desenhar_grade(imagem, 120, 100, 200, 180, cor)

        caixas = script.achar_grades(imagem)

        self.assertEqual(len(caixas), 1)
        x, y, largura, altura = caixas[0]
        self.assertAlmostEqual(x + largura / 2, 220, delta=12)
        self.assertAlmostEqual(y + altura / 2, 190, delta=12)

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
            'votos_sem_tampa': np.zeros(linhas * colunas),
            'votos_casco_quebrado': np.zeros(linhas * colunas),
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

    def test_classifica_garrafa_marrom_com_gargalo_escuro(self):
        grade = np.full((600, 400, 3), (55, 68, 85), dtype=np.uint8)
        celulas = script.gerar_celulas()
        for indice, (x, y, w, h) in enumerate(celulas):
            if indice == 0:
                imagem_celula = criar_celula_marrom(True, centro_x=24, escala=0.65)
            elif indice == 3:
                imagem_celula = criar_celula_marrom(True, centro_x=64, escala=0.65)
            else:
                imagem_celula = criar_celula_marrom(True)
            grade[y:y + h, x:x + w] = cv2.resize(
                imagem_celula, (w, h))

        _, vazias, _, _, _ = script.analisar_grade(grade, celulas)

        self.assertFalse(any(vazias))

    def test_classifica_posicao_vazia_em_grade_de_garrafas_marrons(self):
        grade = np.full((600, 400, 3), (55, 68, 85), dtype=np.uint8)
        celulas = script.gerar_celulas()
        for indice, (x, y, w, h) in enumerate(celulas):
            grade[y:y + h, x:x + w] = cv2.resize(
                criar_celula_marrom(indice != 9), (w, h))

        _, vazias, _, _, _ = script.analisar_grade(grade, celulas)

        self.assertEqual([i for i, vazia in enumerate(vazias) if vazia], [9])


if __name__ == '__main__':
    unittest.main()
