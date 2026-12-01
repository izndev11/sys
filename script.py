import os
import csv
import datetime
import cv2
import numpy as np

# ======================= CONFIGURAÇÕES (ajuste aqui) =======================
NOME_VIDEO = 'video1.mp4'
MOSTRAR_JANELAS = True

COLUNAS, LINHAS = 4, 6              # 24 posições por grade
TAM_GRADE = (400, 600)              # (largura, altura) padrão após o recorte
MARGEM_INTERNA = 0.06               # corta a borda da grade (fração do tamanho)

AREA_MINIMA = 100000                # área mínima pra considerar que é uma grade
MARGEM_BORDA = 5                    # grade encostando na borda do frame = incompleta
SATURACAO_MINIMA = 35               # ignora áreas neutras; aceita qualquer matiz colorido

LIMIAR_CELULA_VAZIA = 600           # pixels brancos abaixo disso = posição vazia
LIMIAR_MARCA_GARRAFA = 80           # área mínima do gargalo escuro na célula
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
def achar_grades(img):
    """Devolve as caixas (x, y, w, h) de todas as grades completas no frame."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mascara = cv2.inRange(
        hsv, (0, SATURACAO_MINIMA, 40), (179, 255, 255))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernelGrade, iterations=2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernelCelula)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    altura, largura = img.shape[:2]
    grades = []
    for c in contornos:
        if cv2.contourArea(c) < AREA_MINIMA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        completa = (x > MARGEM_BORDA and y > MARGEM_BORDA and
                    x + w < largura - MARGEM_BORDA and y + h < altura - MARGEM_BORDA)
        if completa:
            grades.append((x, y, w, h))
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


def analisar_grade(grade, celulas):
    """Devolve contagens, posições vazias e imagem processada."""
    proc = preparar(grade)
    contagens = []
    vazias = []
    for x, y, w, h in celulas:
        qt = cv2.countNonZero(proc[y:y + h, x:x + w])
        contagens.append(qt)

        celula = grade[y:y + h, x:x + w]
        cinza = cv2.cvtColor(celula, cv2.COLOR_BGR2GRAY)
        topo = cinza[int(h * 0.03):int(h * 0.55), int(w * 0.08):int(w * 0.92)]
        marca = cv2.inRange(topo, 0, 100)
        marca = cv2.morphologyEx(marca, cv2.MORPH_OPEN, kernelCelula)
        _, _, estatisticas, _ = cv2.connectedComponentsWithStats(marca)
        tem_garrafa = np.any(
            estatisticas[1:, cv2.CC_STAT_AREA] >= LIMIAR_MARCA_GARRAFA)
        vazias.append(qt < LIMIAR_CELULA_VAZIA and not tem_garrafa)
    return contagens, vazias, proc


# TODO (próximas etapas): você escreve estas duas
def sem_tampa(celula_img):
    return False

def casco_quebrado(celula_img):
    return False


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
            'pixels_medio': sessao['soma_pixels'][i] / nitidos if nitidos else None,
            'resultado': resultado,
        })

    if inspecionada:
        registro['status'] = 'REPROVADA' if posicoes_ruins else 'OK'
        registro['posicoes_avaliadas'] = linhas * colunas
        registro['posicoes_ausentes'] = len(posicoes_ruins)
        registro['posicoes_presentes'] = linhas * colunas - len(posicoes_ruins)

    registros.append(registro)

    img = sessao['melhor_img'].copy()
    cores = {'PRESENTE': (0, 255, 0), 'AUSENTE': (0, 0, 255)}
    for celula, posicao in zip(celulas, registro['posicoes']):
        x, y, w, h = celula
        cor = cores.get(posicao['resultado'], (128, 128, 128))
        cv2.rectangle(img, (x, y), (x + w, y + h), cor, 3)
    cv2.putText(img, f'G{registro["id"]} {registro["status"]} '
                     f'N:{nitidos} B:{borrados}', (5, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    caminho_img = os.path.join(pasta_rel, f'grade_{sessao["id"]}.jpg')
    if not cv2.imwrite(caminho_img, img):
        raise OSError(f'Não foi possível salvar a imagem de análise: {caminho_img}')


def salvar_relatorio(registros, pasta_rel, frames_lidos):
    with open(os.path.join(pasta_rel, 'relatorio.csv'), 'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f, delimiter=';')
        escritor.writerow(['grade', 'status', 'frame_inicio', 'frame_fim',
                           'data_hora_inicio', 'data_hora_fim',
                           'frames_nitidos', 'frames_borrados', 'posicoes_amostradas',
                           'posicoes_avaliadas',
                           'posicoes_presentes', 'posicoes_ausentes', 'observacao', 'defeitos'])
        for r in registros:
            escritor.writerow([r['id'], r['status'], r['frame_inicio'], r['frame_fim'],
                               r['data_hora_inicio'], r['data_hora_fim'],
                               r['frames_nitidos'], r['frames_borrados'],
                               r['posicoes_amostradas'], r['posicoes_avaliadas'],
                               r['posicoes_presentes'],
                               r['posicoes_ausentes'], r['observacao'],
                               ' | '.join(r['defeitos'])])

    with open(os.path.join(pasta_rel, 'visualizacoes_grades.csv'),
              'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f, delimiter=';')
        escritor.writerow(['grade', 'frame', 'data_hora', 'nitido'])
        for r in registros:
            for visualizacao in r['visualizacoes']:
                escritor.writerow([
                    r['id'],
                    visualizacao['frame'],
                    visualizacao['data_hora'],
                    'SIM' if visualizacao['nitido'] else 'NAO',
                ])

    with open(os.path.join(pasta_rel, 'analise_posicoes.csv'),
              'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f, delimiter=';')
        escritor.writerow(['grade', 'status_grade', 'posicao', 'linha', 'coluna',
                           'frames_nitidos', 'votos_presenca', 'votos_ausencia',
                           'percentual_ausencia', 'pixels_brancos_medio', 'resultado'])
        for r in registros:
            for p in r['posicoes']:
                escritor.writerow([
                    r['id'], r['status'], p['posicao'], p['linha'], p['coluna'],
                    r['frames_nitidos'], p['votos_presenca'], p['votos_ausencia'],
                    '' if p['percentual_ausencia'] is None
                    else f'{p["percentual_ausencia"]:.1%}',
                    '' if p['pixels_medio'] is None else f'{p["pixels_medio"]:.1f}',
                    p['resultado'],
                ])

    analisadas = [r for r in registros if r['status'] in ('OK', 'REPROVADA')]
    ok = sum(1 for r in analisadas if r['status'] == 'OK')
    rep = sum(1 for r in analisadas if r['status'] == 'REPROVADA')
    nao = sum(1 for r in registros if r['status'] == 'NAO_INSPECIONADA')
    descartadas = sum(1 for r in registros if r['status'] == 'DESCARTADA')
    frames_com_grade = sum(r['frames_nitidos'] + r['frames_borrados'] for r in registros)
    frames_nitidos = sum(r['frames_nitidos'] for r in registros)
    frames_borrados = sum(r['frames_borrados'] for r in registros)
    posicoes_amostradas = sum(r['posicoes_amostradas'] for r in registros)
    posicoes_avaliadas = sum(r['posicoes_avaliadas'] for r in registros)
    presentes = sum(r['posicoes_presentes'] for r in registros)
    ausentes = sum(r['posicoes_ausentes'] for r in registros)

    with open(os.path.join(pasta_rel, 'relatorio.txt'), 'w', encoding='utf-8') as f:
        f.write('ANÁLISE GERAL\n')
        f.write(f'Frames lidos do vídeo: {frames_lidos}\n')
        f.write(f'Sessões de grade detectadas: {len(registros)}\n')
        f.write(f'Grades inspecionadas: {len(analisadas)} | OK: {ok} | Reprovadas: {rep}\n')
        f.write(f'Não inspecionadas: {nao} | Descartadas como ruído: {descartadas}\n')
        f.write(f'Frames com grade detectada: {frames_com_grade} '
                f'| Nítidos: {frames_nitidos} | Borrados: {frames_borrados}\n')
        f.write(f'Posições amostradas: {posicoes_amostradas}\n')
        f.write(f'Posições com classificação final: {posicoes_avaliadas} '
                f'| Garrafas presentes: {presentes} | Ausentes: {ausentes}\n\n')
        f.write('DETALHE POR GRADE\n')
        for r in registros:
            f.write(f'Grade {r["id"]}: {r["status"]} '
                    f'({r["frames_nitidos"]} frames nítidos, {r["frames_borrados"]} borrados)\n')
            f.write(f'   - Visualização iniciada em: {r["data_hora_inicio"]}\n')
            f.write(f'   - Visualização encerrada em: {r["data_hora_fim"]}\n')
            f.write('   - Visualizações por frame:\n')
            for visualizacao in r['visualizacoes']:
                nitidez_texto = 'nítido' if visualizacao['nitido'] else 'borrado'
                f.write(f'     Frame {visualizacao["frame"]}: '
                        f'{visualizacao["data_hora"]} ({nitidez_texto})\n')
            f.write(f'   - Posições amostradas: {r["posicoes_amostradas"]}\n')
            f.write(f'   - Posições com classificação final: {r["posicoes_avaliadas"]} '
                    f'| Presentes: {r["posicoes_presentes"]} '
                    f'| Ausentes: {r["posicoes_ausentes"]}\n')
            if r['observacao']:
                f.write(f'   - {r["observacao"]}\n')
            for d in r['defeitos']:
                f.write(f'   - {d}\n')


def main():
    pasta = os.path.dirname(os.path.abspath(__file__))
    caminho = os.path.join(pasta, NOME_VIDEO)
    pasta_rel = os.path.join(pasta, 'relatorio')
    os.makedirs(pasta_rel, exist_ok=True)

    video = cv2.VideoCapture(caminho)
    if not video.isOpened():
        raise OSError(f'Não foi possível abrir o vídeo: {caminho}')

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
                contagens, vazias, proc = analisar_grade(grade, celulas)
                sessao['soma_pixels'] += contagens
                for i, vazia in enumerate(vazias):
                    if vazia:
                        sessao['votos_vazia'][i] += 1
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