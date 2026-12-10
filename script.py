import os
import datetime
import cv2
import numpy as np

# ======================= CONFIGURAÇÕES (ajuste aqui) =======================
NOME_VIDEO = 'video1.mp4'
# 'video' usa NOME_VIDEO; 'camera' usa a câmera configurada abaixo.
ORIGEM = 'video'
INDICE_CAMERA = 0
RESOLUCAO_CAMERA = (1280, 720)
MOSTRAR_JANELAS = True

# Polígono da pista em coordenadas normalizadas (x, y entre 0 e 1).
# Exemplo: ((0.08, 0.20), (0.92, 0.20), (0.92, 0.85), (0.08, 0.85)).
# None mantém a imagem inteira como região de busca.
ROI_NORMALIZADA = None

# Opcional: cor da caixa em HSV para um material específico.
# Deixe None para detectar automaticamente caixas coloridas ou cinzas.
COR_CAIXA_HSV = None  # Exemplo: (30, 80, 40) para verde
TOLERANCIA_HSV = (12, 90, 90)

COLUNAS, LINHAS = 4, 6              # 24 posições por grade
TAM_GRADE = (400, 600)              # (largura, altura) padrão após o recorte
MARGEM_INTERNA = 0.06               # corta a borda da grade (fração do tamanho)

AREA_MINIMA_ABSOLUTA = 10000        # evita confundir ruído pequeno com caixas
AREA_MINIMA_FRACAO = 0.012          # mínimo relativo à resolução do frame
MARGEM_BORDA = 5                    # grade encostando na borda do frame = incompleta
PROPORCAO_MINIMA_GRADE = 0.50
PROPORCAO_MAXIMA_GRADE = 2.0
SATURACAO_MINIMA = 35               # ignora áreas neutras; aceita qualquer matiz colorido

FRAMES_SEM_GRADE = 10               # frames sem grade pra encerrar a sessão
MIN_FRAMES_VISIVEIS = 5             # menos frames que isso = ruído, descarta a sessão
MIN_FRAMES_NITIDOS = 3              # menos frames nítidos que isso = grade NÃO INSPECIONADA

# Filtro de borrão para o recorte redimensionado da grade.
# Ajustado aos valores observados no video1.mp4 (82.7 a 132.2).
LIMIAR_NITIDEZ = 80
PERCENTUAL_VOTOS = 0.5              # % de frames em que a posição precisa falhar

kernelGrade = np.ones((7, 7), np.uint8)
kernelCelula = np.ones((3, 3), np.uint8)


def data_hora_agora():
    return datetime.datetime.now().isoformat(sep=' ', timespec='milliseconds')


# ============================ ETAPA 2: achar grade ============================
def mascara_regiao(img, roi):
    """Cria a máscara e os limites da ROI, validando coordenadas normalizadas."""
    altura, largura = img.shape[:2]
    if roi is None:
        return np.full((altura, largura), 255, dtype=np.uint8), (0, 0, largura, altura)

    pontos = np.asarray(roi, dtype=np.float32)
    if (pontos.ndim != 2 or pontos.shape[1] != 2 or len(pontos) < 3 or
            not np.isfinite(pontos).all() or
            np.any(pontos < 0) or np.any(pontos > 1)):
        raise ValueError('ROI_NORMALIZADA deve conter ao menos 3 pontos entre 0 e 1.')

    pontos_px = np.rint(pontos * (largura - 1, altura - 1)).astype(np.int32)
    mascara = np.zeros((altura, largura), dtype=np.uint8)
    cv2.fillPoly(mascara, [pontos_px], 255)
    x, y, w, h = cv2.boundingRect(pontos_px)
    return mascara, (x, y, w, h)


def achar_grades(img, roi=ROI_NORMALIZADA):
    """Devolve as caixas (x, y, w, h) de todas as grades completas no frame."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mascara_roi, limites_roi = mascara_regiao(img, roi)
    if COR_CAIXA_HSV is not None:
        h, s, v = COR_CAIXA_HSV
        th, ts, tv = TOLERANCIA_HSV
        inferior = (max(0, h - th), max(0, s - ts), max(0, v - tv))
        superior = (min(179, h + th), min(255, s + ts), min(255, v + tv))
        mascaras = [cv2.inRange(hsv, inferior, superior)]
    else:
        colorida = cv2.inRange(
            hsv, (0, SATURACAO_MINIMA, 40), (179, 255, 255))
        cinza = cv2.inRange(hsv, (0, 0, 20), (179, 24, 245))
        apagada = cv2.inRange(hsv, (0, 25, 20), (179, 34, 220))
        mascaras = [colorida, cinza, apagada]

    altura, largura = img.shape[:2]
    area_minima = max(
        AREA_MINIMA_ABSOLUTA,
        int(altura * largura * AREA_MINIMA_FRACAO),
    )
    candidatas = []
    for mascara in mascaras:
        mascara = cv2.bitwise_and(mascara, mascara_roi)
        mascara = cv2.morphologyEx(
            mascara, cv2.MORPH_CLOSE, kernelGrade, iterations=2)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernelCelula)
        mascara = cv2.bitwise_and(mascara, mascara_roi)
        contornos, _ = cv2.findContours(
            mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contornos:
            x, y, w, h = cv2.boundingRect(c)
            area_caixa = w * h
            proporcao = w / float(h) if h else 0
            if (area_caixa < area_minima or
                    not PROPORCAO_MINIMA_GRADE <= proporcao <= PROPORCAO_MAXIMA_GRADE):
                continue
            encosta_frame = (
                x <= MARGEM_BORDA or y <= MARGEM_BORDA or
                x + w >= largura - MARGEM_BORDA or
                y + h >= altura - MARGEM_BORDA)
            rx, ry, rw, rh = limites_roi
            encosta_roi = roi is not None and (
                x <= rx + MARGEM_BORDA or y <= ry + MARGEM_BORDA or
                x + w >= rx + rw - MARGEM_BORDA or
                y + h >= ry + rh - MARGEM_BORDA)
            if not encosta_frame and not encosta_roi:
                candidatas.append((area_caixa, (x, y, w, h)))

    grades = []
    for _, caixa in sorted(candidatas, reverse=True):
        x, y, w, h = caixa
        sobreposicao = False
        for gx, gy, gw, gh in grades:
            intersecao = max(0, min(x + w, gx + gw) - max(x, gx)) * \
                max(0, min(y + h, gy + gh) - max(y, gy))
            uniao = w * h + gw * gh - intersecao
            if uniao and intersecao / float(uniao) >= 0.6:
                sobreposicao = True
                break
        if not sobreposicao:
            grades.append(caixa)
    return sorted(grades, key=lambda caixa: (caixa[1], caixa[0]))


# ===================== ETAPA 4: dividir em 24 posições =====================
def gerar_celulas(colunas=COLUNAS, linhas=LINHAS, tamanho=TAM_GRADE):
    """Mesma ideia das 'vagas', mas calculadas pela matriz em vez de à mão."""
    larg, alt = tamanho
    mx, my = int(larg * MARGEM_INTERNA), int(alt * MARGEM_INTERNA)
    lc = (larg - 2 * mx) // colunas
    ac = (alt - 2 * my) // linhas
    celulas = []
    for lin in range(linhas):
        for col in range(colunas):
            celulas.append([mx + col * lc, my + lin * ac, lc, ac])
    return celulas


def configuracao_grade(caixa):
    """Escolhe a matriz e o tamanho de análise conforme a orientação da grade."""
    _, _, largura, altura = caixa
    if largura >= altura:
        colunas, linhas = LINHAS, COLUNAS
        tamanho = (TAM_GRADE[1], TAM_GRADE[0])
    else:
        colunas, linhas = COLUNAS, LINHAS
        tamanho = TAM_GRADE
    return colunas, linhas, tamanho, gerar_celulas(colunas, linhas, tamanho)


def associar_caixas(sessoes, caixas):
    """Associa detecções atuais às sessões ativas pela proximidade dos centros."""
    pares = []
    for indice_sessao, sessao in enumerate(sessoes):
        sx, sy, sw, sh = sessao['ultima_caixa']
        centro_sessao = (sx + sw / 2, sy + sh / 2)
        for indice_caixa, caixa in enumerate(caixas):
            x, y, w, h = caixa
            distancia = np.hypot(x + w / 2 - centro_sessao[0],
                                 y + h / 2 - centro_sessao[1])
            limite = max(40, max(w, h) * 0.3) * min(sessao['sem_grade'], 3)
            if distancia <= limite:
                pares.append((distancia, indice_sessao, indice_caixa))

    associacoes = {}
    sessoes_associadas = set()
    for _, indice_sessao, indice_caixa in sorted(pares):
        if (indice_sessao not in sessoes_associadas and
                indice_caixa not in associacoes):
            associacoes[indice_caixa] = sessoes[indice_sessao]
            sessoes_associadas.add(indice_sessao)
    return associacoes


def preparar(grade):
    """Mesmo pré-processamento do contador de vagas."""
    cinza = cv2.cvtColor(grade, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(cinza, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 25, 16)
    blur = cv2.medianBlur(th, 5)
    return cv2.dilate(blur, kernelCelula)


def nitidez(imagem):
    """Variância do Laplaciano: quanto menor, mais borrada a imagem."""
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(cinza, cv2.CV_64F).var()


def detectar_garrafa_celula(celula_img):
    """Reconhece o padrão visual circular da garrafa dentro da célula."""
    if celula_img is None or celula_img.size == 0:
        return False

    h, w = celula_img.shape[:2]
    if h < 20 or w < 20:
        return False

    cinza = cv2.cvtColor(celula_img, cv2.COLOR_BGR2GRAY)
    cinza = cv2.GaussianBlur(cinza, (5, 5), 1)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    y0, y1 = int(h * 0.02), int(h * 0.72)
    regiao_boca = cinza[y0:y1, x0:x1]
    menor_dimensao = min(regiao_boca.shape[:2])
    circulos = cv2.HoughCircles(
        regiao_boca,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(8, int(menor_dimensao * 0.25)),
        param1=100,
        param2=16,
        minRadius=max(5, int(menor_dimensao * 0.10)),
        maxRadius=max(8, int(menor_dimensao * 0.38)),
    )
    if circulos is not None:
        return True

    hsv = cv2.cvtColor(celula_img, cv2.COLOR_BGR2HSV)
    saturada = np.count_nonzero(hsv[:, :, 1] >= 55)
    bordas = cv2.Canny(cinza, 35, 100)
    bordas = cv2.dilate(bordas, kernelCelula)
    componentes = cv2.connectedComponentsWithStats(
        bordas, 8, cv2.CV_32S)[2]
    maior_borda = max(
        componentes[1:, cv2.CC_STAT_AREA],
        default=0,
    )
    proporcao_saturada = saturada / float(h * w)
    proporcao_borda = cv2.countNonZero(bordas) / float(h * w)
    return maior_borda >= max(35, h * w * 0.04) and \
        proporcao_saturada >= 0.08 and proporcao_borda >= 0.04


def analisar_grade(grade, celulas):
    """Devolve contagens, posições vazias e imagem processada."""
    proc = preparar(grade)
    contagens = []
    vazias = []
    sem_tampas = []
    cascos_quebrados = []
    for x, y, w, h in celulas:
        qt = cv2.countNonZero(proc[y:y + h, x:x + w])
        contagens.append(qt)

    for x, y, w, h in celulas:
        celula = grade[y:y + h, x:x + w]
        tem_garrafa = detectar_garrafa_celula(celula)
        vazias.append(not tem_garrafa)
        sem_tampas.append(not vazias[-1] and sem_tampa(celula))
        cascos_quebrados.append(not vazias[-1] and casco_quebrado(celula))
    return contagens, vazias, sem_tampas, cascos_quebrados, proc


# TODO (próximas etapas): você escreve estas duas
def sem_tampa(celula_img):
    """Indica possível ausência de tampa pela região superior da garrafa."""
    if celula_img.size == 0:
        return False
    h, w = celula_img.shape[:2]
    topo = celula_img[int(h * 0.02):int(h * 0.24),
                      int(w * 0.18):int(w * 0.82)]
    if topo.size == 0:
        return False
    hsv = cv2.cvtColor(topo, cv2.COLOR_BGR2HSV)
    bordas = cv2.Canny(cv2.cvtColor(topo, cv2.COLOR_BGR2GRAY), 35, 100)
    bordas_validas = cv2.countNonZero(bordas) / float(topo.shape[0] * topo.shape[1])
    saturacao = hsv[:, :, 1]
    valor = hsv[:, :, 2]
    pixels_relevantes = np.count_nonzero((saturacao > 55) | (valor < 150))
    proporcao = pixels_relevantes / float(topo.shape[0] * topo.shape[1])
    return proporcao < 0.08 or bordas_validas < 0.025

def casco_quebrado(celula_img):
    """Indica possível quebra pela concentração irregular de bordas no corpo."""
    if celula_img.size == 0:
        return False
    h, w = celula_img.shape[:2]
    corpo = celula_img[int(h * 0.35):int(h * 0.92),
                       int(w * 0.12):int(w * 0.88)]
    if corpo.size == 0:
        return False
    cinza = cv2.cvtColor(corpo, cv2.COLOR_BGR2GRAY)
    bordas = cv2.Canny(cinza, 30, 90)
    bordas = cv2.dilate(bordas, kernelCelula)
    linhas = cv2.HoughLinesP(bordas, 1, np.pi / 180,
                             threshold=12, minLineLength=8, maxLineGap=5)
    if linhas is None:
        return False
    segmentos = 0
    angulos = []
    for linha in np.asarray(linhas).reshape(-1, 4):
        x1, y1, x2, y2 = linha
        comprimento = np.hypot(x2 - x1, y2 - y1)
        if comprimento >= 8:
            segmentos += 1
            angulos.append(abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
    if segmentos < 30:
        return False
    angulos = np.asarray(angulos)
    verticais = np.count_nonzero((angulos < 25) | (angulos > 155))
    diagonais = segmentos - verticais
    return diagonais >= max(20, segmentos * 0.75)


# ============================ ETAPA 5: relatório ============================
def fechar_sessao(sessao, registros, pasta_rel):
    nitidos, borrados = sessao['frames'], sessao['borrados']
    colunas, linhas = sessao['colunas'], sessao['linhas']
    celulas = sessao['celulas']
    registro = {
        'id': sessao['id'],
        'frame_inicio': sessao['frame_inicio'],
        'frame_fim': sessao['frame_fim'],
        'data_hora_inicio': sessao['data_hora_inicio'],
        'data_hora_fim': sessao['data_hora_fim'],
        'visualizacoes': sessao['visualizacoes'],
        'frames_nitidos': nitidos,
        'frames_borrados': borrados,
        'posicoes_amostradas': nitidos * linhas * colunas,
        'posicoes': [],
        'posicoes_avaliadas': 0,
        'posicoes_presentes': 0,
        'posicoes_ausentes': 0,
        'observacao': '',
        'defeitos': [],
    }

    visiveis_suficientes = nitidos + borrados >= MIN_FRAMES_VISIVEIS
    inspecionada = visiveis_suficientes and nitidos >= MIN_FRAMES_NITIDOS
    if not visiveis_suficientes:
        registro['status'] = 'DESCARTADA'
        registro['observacao'] = (
            f'poucos frames visíveis: {nitidos + borrados}/{MIN_FRAMES_VISIVEIS}')
    elif not inspecionada:
        registro['status'] = 'NAO_INSPECIONADA'
        registro['observacao'] = (
            f'poucos frames nítidos: {nitidos}/{MIN_FRAMES_NITIDOS}')

    posicoes_ruins = []
    posicoes_defeituosas = []
    for i in range(linhas * colunas):
        votos_ausencia = int(sessao['votos_vazia'][i])
        proporcao = votos_ausencia / nitidos if nitidos else None
        if inspecionada:
            ausente = proporcao >= PERCENTUAL_VOTOS
            resultado = 'AUSENTE' if ausente else 'PRESENTE'
            if ausente:
                lin, col = divmod(i, colunas)
                registro['defeitos'].append(
                    f'posição {i + 1} (linha {lin + 1}, coluna {col + 1}): '
                    f'garrafa faltando ({proporcao:.0%} dos frames)')
                posicoes_ruins.append(i)
                posicoes_defeituosas.append(i)
            elif resultado == 'PRESENTE':
                votos_sem_tampa = int(sessao['votos_sem_tampa'][i])
                votos_quebrada = int(sessao['votos_casco_quebrado'][i])
                proporcao_tampa = votos_sem_tampa / nitidos if nitidos else None
                proporcao_quebrada = votos_quebrada / nitidos if nitidos else None
                lin, col = divmod(i, colunas)
                if proporcao_tampa is not None and proporcao_tampa >= PERCENTUAL_VOTOS:
                    registro['defeitos'].append(
                        f'posição {i + 1} (linha {lin + 1}, coluna {col + 1}): '
                        f'garrafa sem tampa ({proporcao_tampa:.0%} dos frames)')
                    resultado = 'SEM_TAMPA'
                    posicoes_defeituosas.append(i)
                if proporcao_quebrada is not None and proporcao_quebrada >= PERCENTUAL_VOTOS:
                    registro['defeitos'].append(
                        f'posição {i + 1} (linha {lin + 1}, coluna {col + 1}): '
                        f'casco quebrado ou papel em cima ({proporcao_quebrada:.0%} dos frames)')
                    resultado = 'QUEBRADA_OU_PAPEL'
                    posicoes_defeituosas.append(i)
        else:
            resultado = registro['status']

        lin, col = divmod(i, colunas)
        registro['posicoes'].append({
            'posicao': i + 1,
            'linha': lin + 1,
            'coluna': col + 1,
            'votos_presenca': nitidos - votos_ausencia,
            'votos_ausencia': votos_ausencia,
            'percentual_ausencia': proporcao,
            'votos_sem_tampa': int(sessao['votos_sem_tampa'][i]),
            'votos_casco_quebrado': int(sessao['votos_casco_quebrado'][i]),
            'pixels_medio': sessao['soma_pixels'][i] / nitidos if nitidos else None,
            'resultado': resultado,
        })

    if inspecionada:
        registro['status'] = 'REPROVADA' if posicoes_defeituosas else 'OK'
        registro['posicoes_avaliadas'] = linhas * colunas
        registro['posicoes_ausentes'] = len(posicoes_ruins)
        registro['posicoes_presentes'] = linhas * colunas - len(posicoes_ruins)

    registros.append(registro)


def salvar_relatorio(registros, pasta_rel, frames_lidos):
    analisadas = [r for r in registros if r['status'] in ('OK', 'REPROVADA')]
    ok = sum(1 for r in analisadas if r['status'] == 'OK')
    rep = sum(1 for r in analisadas if r['status'] == 'REPROVADA')
    presentes = sum(r['posicoes_presentes'] for r in registros)
    ausentes = sum(r['posicoes_ausentes'] for r in registros)

    with open(os.path.join(pasta_rel, 'relatorio.txt'), 'w', encoding='utf-8') as f:
        f.write('ANÁLISE GERAL\n')
        f.write(f'Frames lidos do vídeo: {frames_lidos}\n')
        f.write(f'Caixas analisadas: {len(analisadas)}\n')
        f.write(f'Caixas OK: {ok}\n')
        f.write(f'Caixas com falha: {rep}\n')
        f.write(f'Total de garrafas na caixa: {presentes}\n')
        f.write(f'Total de garrafas faltando: {ausentes}\n\n')
        f.write('DETALHE POR CAIXA\n')
        for r in registros:
            if r['status'] not in ('OK', 'REPROVADA'):
                f.write(f'Caixa {r["id"]}: {r["status"]}\n')
                if r['observacao']:
                    f.write(f'  - {r["observacao"]}\n')
                continue
            f.write(
                f'Caixa {r["id"]}: {r["posicoes_presentes"]} com garrafa, '
                f'{r["posicoes_ausentes"]} faltando\n')
            if r['observacao']:
                f.write(f'  - {r["observacao"]}\n')
            for d in r['defeitos']:
                f.write(f'  - {d}\n')


def main():
    pasta = os.path.dirname(os.path.abspath(__file__))
    caminho = os.path.join(pasta, NOME_VIDEO)
    pasta_rel = os.path.join(pasta, 'relatorio')
    os.makedirs(pasta_rel, exist_ok=True)

    if ORIGEM.lower() == 'camera':
        video = cv2.VideoCapture(INDICE_CAMERA)
        if video.isOpened():
            video.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUCAO_CAMERA[0])
            video.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUCAO_CAMERA[1])
        origem_descricao = f'câmera {INDICE_CAMERA}'
    else:
        video = cv2.VideoCapture(caminho)
        origem_descricao = caminho
    if not video.isOpened():
        raise OSError(f'Não foi possível abrir a origem: {origem_descricao}')

    registros = []
    sessoes = []
    contador_id = 0
    num_frame = 0

    while True:
        check, img = video.read()
        if not check or img is None:
            break
        num_frame += 1

        caixas = achar_grades(img)
        mostrar_frame = not caixas
        for sessao in sessoes:
            sessao['sem_grade'] += 1

        caixas_associadas = associar_caixas(sessoes, caixas)

        for indice_caixa, caixa in enumerate(caixas):
            x, y, w, h = caixa
            colunas, linhas, tamanho, celulas = configuracao_grade(caixa)
            grade = cv2.resize(img[y:y + h, x:x + w], tamanho)
            sessao = caixas_associadas.get(indice_caixa)

            if sessao is None:
                contador_id += 1
                agora = data_hora_agora()
                quantidade = linhas * colunas
                sessao = {
                    'id': contador_id,
                    'frame_inicio': num_frame,
                    'frame_fim': num_frame,
                    'data_hora_inicio': agora,
                    'data_hora_fim': agora,
                    'visualizacoes': [],
                    'frames': 0,
                    'borrados': 0,
                    'votos_vazia': np.zeros(quantidade),
                    'votos_sem_tampa': np.zeros(quantidade),
                    'votos_casco_quebrado': np.zeros(quantidade),
                    'soma_pixels': np.zeros(quantidade),
                    'melhor_img': grade,
                    'melhor_nitidez': 0,
                    'colunas': colunas,
                    'linhas': linhas,
                    'celulas': celulas,
                    'sem_grade': 0,
                    'ultima_caixa': caixa,
                }
                sessoes.append(sessao)

            sessao['sem_grade'] = 0
            sessao['ultima_caixa'] = caixa
            sessao['frame_fim'] = num_frame
            sessao['data_hora_fim'] = data_hora_agora()
            valor_nitidez = nitidez(grade)
            nitido = valor_nitidez >= LIMIAR_NITIDEZ
            sessao['visualizacoes'].append({
                'frame': num_frame,
                'data_hora': sessao['data_hora_fim'],
                'nitido': nitido,
            })
            cor = (0, 255, 0) if nitido else (0, 0, 255)

            cv2.rectangle(img, (x, y), (x + w, y + h), cor, 3)
            cv2.putText(img, f'GRADE {sessao["id"]}  nit={valor_nitidez:.0f}',
                        (x, max(y - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor, 2)

            if nitido:
                contagens, vazias, sem_tampas, cascos_quebrados, proc = analisar_grade(
                    grade, celulas)
                sessao['soma_pixels'] += contagens
                for i, (vazia, sem_tampa, quebrada) in enumerate(
                        zip(vazias, sem_tampas, cascos_quebrados)):
                    if vazia:
                        sessao['votos_vazia'][i] += 1
                    if sem_tampa:
                        sessao['votos_sem_tampa'][i] += 1
                    if quebrada:
                        sessao['votos_casco_quebrado'][i] += 1
                sessao['frames'] += 1
                if valor_nitidez > sessao['melhor_nitidez']:
                    sessao['melhor_nitidez'] = valor_nitidez
                    sessao['melhor_img'] = grade
                    mostrar_frame = True
                    vis = grade.copy()
                    for (cx, cy, cw, ch), qt, vazia in zip(celulas, contagens, vazias):
                        cor_celula = (0, 0, 255) if vazia else (0, 255, 0)
                        cv2.rectangle(vis, (cx, cy), (cx + cw, cy + ch), cor_celula, 2)
                        cv2.putText(vis, str(qt), (cx + 3, cy + 18),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    if MOSTRAR_JANELAS:
                        cv2.imshow('celulas', vis)
                        cv2.imshow('celulas TH', proc)
            else:
                sessao['borrados'] += 1

        sessoes_ativas = []
        for sessao in sessoes:
            if sessao['sem_grade'] >= FRAMES_SEM_GRADE:
                fechar_sessao(sessao, registros, pasta_rel)
            else:
                sessoes_ativas.append(sessao)
        sessoes = sessoes_ativas

        if MOSTRAR_JANELAS:
            if mostrar_frame:
                cv2.imshow('video', cv2.resize(img, None, fx=0.7, fy=0.7))
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    for sessao in sessoes:
        fechar_sessao(sessao, registros, pasta_rel)

    salvar_relatorio(registros, pasta_rel, num_frame)
    video.release()
    cv2.destroyAllWindows()
    print(f'Pronto: {len(registros)} grades. Relatório em: {pasta_rel}')


if __name__ == '__main__':
    main()