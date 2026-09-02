import random
import numpy as np
from scipy.stats import norm


# ============================================================
# CONFIGURAÇÕES GERAIS DO SISTEMA
# ============================================================

MEDIA_SCORE = 650
DESVIO_PADRAO_SCORE = 100

SCORE_MINIMO = 300
SCORE_MAXIMO = 850

QUANTIDADE_CLIENTES_POPULACAO = 10000


# ============================================================
# FUNÇÕES
# ============================================================

def gerar_score_aleatorio():
    """
    Gera um score de crédito aleatório utilizando
    uma Distribuição Normal.

    Média = 650
    Desvio padrão = 100
    """

    score = np.random.normal(
        loc=MEDIA_SCORE,
        scale=DESVIO_PADRAO_SCORE
    )

    # Garante que o score fique entre 300 e 850
    if score < SCORE_MINIMO:
        score = SCORE_MINIMO

    elif score > SCORE_MAXIMO:
        score = SCORE_MAXIMO

    return int(round(score))


def calcular_percentual_abaixo(score):
    """
    Calcula a probabilidade de encontrar um cliente
    com score menor ou igual ao score informado.
    """

    probabilidade = norm.cdf(
        score,
        MEDIA_SCORE,
        DESVIO_PADRAO_SCORE
    )

    return probabilidade * 100


def calcular_percentual_acima(score):
    """
    Calcula a probabilidade de encontrar um cliente
    com score maior que o score informado.
    """

    probabilidade = norm.sf(
        score,
        MEDIA_SCORE,
        DESVIO_PADRAO_SCORE
    )

    return probabilidade * 100


def classificar_risco(score):
    """
    Classifica o risco do cliente com base no score.
    """

    if score < 500:
        return "MUITO ALTO"

    elif score < 600:
        return "ALTO"

    elif score < 700:
        return "MÉDIO"

    else:
        return "BAIXO"


def gerar_recomendacao(risco):
    """
    Retorna uma recomendação de crédito
    de acordo com o risco identificado.
    """

    if risco == "MUITO ALTO":
        return "Crédito não recomendado."

    elif risco == "ALTO":
        return "Realizar uma análise financeira adicional."

    elif risco == "MÉDIO":
        return "Crédito pode ser analisado com atenção."

    else:
        return "Cliente apresenta um bom perfil para análise de crédito."


def analisar_cliente(score):
    """
    Realiza a análise completa de um cliente.
    """

    percentual_abaixo = calcular_percentual_abaixo(score)
    percentual_acima = calcular_percentual_acima(score)

    risco = classificar_risco(score)

    recomendacao = gerar_recomendacao(risco)

    print("\n==============================================")
    print("        RESULTADO DA ANÁLISE DE CRÉDITO")
    print("==============================================")

    print(f"\nScore do cliente: {score}")

    print(f"Média da população: {MEDIA_SCORE}")

    print(f"Desvio padrão: {DESVIO_PADRAO_SCORE}")

    print(
        f"\nProbabilidade de encontrar clientes "
        f"com score menor ou igual a {score}: "
        f"{percentual_abaixo:.2f}%"
    )

    print(
        f"Probabilidade de encontrar clientes "
        f"com score maior que {score}: "
        f"{percentual_acima:.2f}%"
    )

    print(f"\nClassificação de risco: {risco}")

    print(f"Recomendação do sistema: {recomendacao}")

    print("==============================================\n")


def analisar_cliente_manual():
    """
    Permite ao usuário informar manualmente
    o score de um cliente.
    """

    print("\n==============================================")
    print("          ANÁLISE DE UM CLIENTE")
    print("==============================================")

    try:

        score = int(
            input(
                f"\nDigite o score do cliente "
                f"({SCORE_MINIMO} a {SCORE_MAXIMO}): "
            )
        )

        if score < SCORE_MINIMO or score > SCORE_MAXIMO:

            print(
                "\nErro: o score deve estar entre "
                f"{SCORE_MINIMO} e {SCORE_MAXIMO}."
            )

            return

        analisar_cliente(score)

    except ValueError:

        print("\nErro: digite apenas números inteiros.")


def gerar_clientes_aleatorios():
    """
    Gera vários clientes fictícios
    utilizando Distribuição Normal.
    """

    print("\n==============================================")
    print("        GERAÇÃO DE CLIENTES ALEATÓRIOS")
    print("==============================================")

    try:

        quantidade = int(
            input(
                "\nQuantos clientes deseja gerar? "
            )
        )

        if quantidade <= 0:

            print("\nDigite uma quantidade maior que zero.")

            return

        print("\nClientes gerados:\n")

        for i in range(quantidade):

            score = gerar_score_aleatorio()

            risco = classificar_risco(score)

            percentual = calcular_percentual_abaixo(score)

            print(
                f"Cliente {i + 1}: "
                f"Score = {score} | "
                f"Percentual abaixo = {percentual:.2f}% | "
                f"Risco = {risco}"
            )

    except ValueError:

        print("\nErro: digite apenas números inteiros.")


def simular_cenarios():
    """
    Simula clientes com diferentes níveis de score.
    """

    print("\n==============================================")
    print("        SIMULAÇÃO DE DIFERENTES CENÁRIOS")
    print("==============================================")

    clientes = [
        ["Cliente A", 450],
        ["Cliente B", 550],
        ["Cliente C", 650],
        ["Cliente D", 750],
        ["Cliente E", 820]
    ]

    for cliente in clientes:

        nome = cliente[0]
        score = cliente[1]

        risco = classificar_risco(score)

        percentual_abaixo = calcular_percentual_abaixo(score)

        percentual_acima = calcular_percentual_acima(score)

        print("\n----------------------------------------------")

        print(nome)

        print(f"Score: {score}")

        print(
            f"Probabilidade de score menor ou igual: "
            f"{percentual_abaixo:.2f}%"
        )

        print(
            f"Probabilidade de score maior: "
            f"{percentual_acima:.2f}%"
        )

        print(f"Risco: {risco}")

    print("\n----------------------------------------------")


def exibir_estatisticas_populacao():
    """
    Cria uma população fictícia com 1000 clientes
    seguindo aproximadamente uma Distribuição Normal.
    """

    print("\n==============================================")
    print("       ESTATÍSTICAS DA POPULAÇÃO SIMULADA")
    print("==============================================")

    scores = []

    for i in range(QUANTIDADE_CLIENTES_POPULACAO):

        score = gerar_score_aleatorio()

        scores.append(score)

    media = np.mean(scores)

    desvio = np.std(scores)

    menor_score = np.min(scores)

    maior_score = np.max(scores)

    baixo_risco = 0
    medio_risco = 0
    alto_risco = 0
    muito_alto_risco = 0

    for score in scores:

        risco = classificar_risco(score)

        if risco == "BAIXO":

            baixo_risco += 1

        elif risco == "MÉDIO":

            medio_risco += 1

        elif risco == "ALTO":

            alto_risco += 1

        else:

            muito_alto_risco += 1

    print(
        f"\nQuantidade de clientes simulados: "
        f"{QUANTIDADE_CLIENTES_POPULACAO}"
    )

    print(
        f"Média dos scores simulados: "
        f"{media:.2f}"
    )

    print(
        f"Desvio padrão dos scores simulados: "
        f"{desvio:.2f}"
    )

    print(
        f"Menor score encontrado: "
        f"{menor_score}"
    )

    print(
        f"Maior score encontrado: "
        f"{maior_score}"
    )

    print("\nDistribuição por nível de risco:")

    print(
        f"Muito alto risco: "
        f"{muito_alto_risco} clientes "
        f"({muito_alto_risco / QUANTIDADE_CLIENTES_POPULACAO * 100:.2f}%)"
    )

    print(
        f"Alto risco: "
        f"{alto_risco} clientes "
        f"({alto_risco / QUANTIDADE_CLIENTES_POPULACAO * 100:.2f}%)"
    )

    print(
        f"Médio risco: "
        f"{medio_risco} clientes "
        f"({medio_risco / QUANTIDADE_CLIENTES_POPULACAO * 100:.2f}%)"
    )

    print(
        f"Baixo risco: "
        f"{baixo_risco} clientes "
        f"({baixo_risco / QUANTIDADE_CLIENTES_POPULACAO * 100:.2f}%)"
    )

    print("\n==============================================")


def sorteio_cliente():
    """
    Gera um cliente aleatório e realiza
    automaticamente sua análise.
    """

    print("\n==============================================")
    print("          CLIENTE ALEATÓRIO")
    print("==============================================")

    score = gerar_score_aleatorio()

    print(
        f"\nUm cliente foi gerado aleatoriamente "
        f"com score {score}."
    )

    analisar_cliente(score)


    """
    Exibe uma explicação simples sobre
    a Distribuição Normal utilizada.
    """

    print("\n==============================================")
    print("           DISTRIBUIÇÃO NORMAL")
    print("==============================================")

    print(
        f"""
Nesta simulação consideramos que os scores de crédito
seguem aproximadamente uma Distribuição Normal.

Média dos scores:
{MEDIA_SCORE}

Desvio padrão:
{DESVIO_PADRAO_SCORE}

A média representa o valor central da população.

O desvio padrão indica o quanto os scores podem variar
em relação à média.

A função norm.cdf() calcula a probabilidade acumulada
até determinado valor.

A função norm.sf() calcula a probabilidade de ocorrer
um valor acima do valor informado.

Esses conceitos probabilísticos podem ser utilizados
por sistemas inteligentes para auxiliar na análise
de situações de incerteza.
"""
    )


# ============================================================
# MENU PRINCIPAL
# ============================================================

def menu():

    while True:

        print("\n==============================================")
        print("   SISTEMA INTELIGENTE DE ANÁLISE DE CRÉDITO")
        print("==============================================")

        print("\n1 - Analisar um cliente")
        print("2 - Gerar clientes aleatórios")
        print("3 - Simular diferentes cenários")
        print("4 - Exibir estatísticas da população")
        print("5 - Gerar e analisar um cliente aleatório")
        print("0 - Sair")

        opcao = input("\nEscolha uma opção: ")

        if opcao == "1":

            analisar_cliente_manual()

        elif opcao == "2":

            gerar_clientes_aleatorios()

        elif opcao == "3":

            simular_cenarios()

        elif opcao == "4":

            exibir_estatisticas_populacao()

        elif opcao == "5":

            sorteio_cliente()

        elif opcao == "0":

            print("\nSistema encerrado.")
            print("Obrigado por utilizar o sistema!\n")

            break

        else:

            print("\nOpção inválida. Tente novamente.")


# ============================================================
# INÍCIO DO PROGRAMA
# ============================================================

menu()