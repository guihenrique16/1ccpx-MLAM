"""GS CitizenTech / Cadu - preparação auditável de dados reais da EPE.

Execute na pasta Global_Solution_Cadu:
    python preparar_dados.py

Entrada:  dados/Dados_abertos_Consumo_Mensal.csv
Saída:    dados/consumo_residencial_tratado.csv
          resultados/relatorio_preparacao.txt

Não cria dados fictícios: apenas filtra, agrega e calcula indicadores.
"""
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parent
ENTRADA = RAIZ / 'dados' / 'Dados_abertos_Consumo_Mensal.csv'
SAIDA = RAIZ / 'dados' / 'consumo_residencial_tratado.csv'
RELATORIO = RAIZ / 'resultados' / 'relatorio_preparacao.txt'
DATA_INICIO = '2023-01-01'
DATA_FIM = '2025-12-31'
REGIOES = {'Norte', 'Nordeste', 'Centro-Oeste', 'Sudeste', 'Sul'}


def preparar():
    if not ENTRADA.exists():
        raise FileNotFoundError(f'CSV original não encontrado: {ENTRADA}')
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    RELATORIO.parent.mkdir(parents=True, exist_ok=True)

    # A fonte usa separador de colunas ',' e notação numérica brasileira.
    bruto = pd.read_csv(ENTRADA, sep=',', decimal=',', thousands='.', encoding='utf-8-sig')
    colunas = {'Data', 'Regiao', 'Sistema', 'Classe', 'TipoConsumidor', 'Consumo', 'Consumidores'}
    faltantes = colunas - set(bruto.columns)
    if faltantes:
        raise ValueError(f'Colunas ausentes: {sorted(faltantes)}')
    bruto['Data'] = pd.to_datetime(bruto['Data'].astype(str), format='%Y%m%d', errors='raise')
    for coluna in ('Consumo', 'Consumidores'):
        bruto[coluna] = pd.to_numeric(bruto[coluna], errors='raise')
    if bruto[['Consumo', 'Consumidores']].isna().any().any():
        raise ValueError('Há valores inválidos nos campos de consumo ou consumidores.')

    # Cativo e Residencial: recorte explícito para o público do Cadu.
    filtro = (
        bruto['Data'].between(DATA_INICIO, DATA_FIM)
        & bruto['Classe'].eq('Residencial')
        & bruto['TipoConsumidor'].eq('Cativo')
        & bruto['Regiao'].isin(REGIOES)
    )
    filtrado = bruto.loc[filtro].copy()
    if filtrado.empty:
        raise ValueError('Nenhuma observação encontrada com os filtros definidos.')
    if (filtrado[['Consumo', 'Consumidores']] < 0).any().any():
        raise ValueError('Há valores negativos; investigue antes de agregar.')

    # Algumas regiões possuem diferentes sistemas elétricos. Somamos cada
    # componente da mesma região no mesmo mês, evitando duplicar observações.
    dados = (filtrado.groupby(['Data', 'Regiao'], as_index=False)
             .agg(Consumo_MWh=('Consumo', 'sum'), Consumidores=('Consumidores', 'sum'))
             .sort_values(['Regiao', 'Data']).reset_index(drop=True))
    if (dados['Consumidores'] <= 0).any():
        raise ValueError('Consumo médio indefinido: existem totais de consumidores <= 0.')
    dados['Consumo_Medio_kWh'] = 1000.0 * dados['Consumo_MWh'] / dados['Consumidores']
    dados['Ano'] = dados['Data'].dt.year
    dados['Mes'] = dados['Data'].dt.month
    dados['Indice_Tempo'] = (dados['Ano'] - int(dados['Ano'].min())) * 12 + dados['Mes'] - 1
    # Defasagem temporal observada: calculada apenas a partir do mês anterior da mesma região.
    dados['Consumo_Medio_Anterior_kWh'] = dados.groupby('Regiao')['Consumo_Medio_kWh'].shift(1)
    dados['Consumidores_Anterior'] = dados.groupby('Regiao')['Consumidores'].shift(1)
    dados.to_csv(SAIDA, index=False, encoding='utf-8-sig', float_format='%.8f')

    esperado = len(pd.date_range(DATA_INICIO, DATA_FIM, freq='MS')) * len(REGIOES)
    resumo = [
        'GS 2026.2 - Cadu | Preparação dos dados (EPE)',
        f'Fonte original: {ENTRADA.name}',
        'Fonte institucional: https://www.epe.gov.br/pt/publicacoes-dados-abertos/dados-abertos/dados-do-consumo-mensal-de-energia-eletrica',
        f'Registros originais: {len(bruto)}',
        f'Registros após filtro: {len(filtrado)}',
        f'Observações agregadas (região x mês): {len(dados)} (esperadas: {esperado})',
        f'Período: {DATA_INICIO} a {DATA_FIM}',
        'Filtros: Classe=Residencial; TipoConsumidor=Cativo; cinco regiões.',
        'Consumo_MWh = soma do consumo dos subsistemas (em MWh).',
        'Consumidores = soma dos consumidores dos subsistemas.',
        'Consumo_Medio_kWh = 1000 * Consumo_MWh / Consumidores.',
        'Valores ausentes nas duas colunas de defasagem são esperados no primeiro mês de cada região.',
        'CONTROLE: Não inferir consumo de famílias do CadÚnico a partir destas médias regionais.',
        f'Duplicidade região/mês: {int(dados.duplicated(["Data", "Regiao"]).sum())}',
        f'Valores ausentes em colunas centrais: {int(dados[["Data", "Regiao", "Consumo_MWh", "Consumidores", "Consumo_Medio_kWh"]].isna().sum().sum())}',
        '\nQuantidade de meses por região:\n' + dados.groupby('Regiao').size().to_string(),
        '\nResumo do consumo médio (kWh):\n' + dados.groupby('Regiao')['Consumo_Medio_kWh'].agg(['mean','median','std','min','max']).round(2).to_string(),
    ]
    RELATORIO.write_text('\n'.join(resumo), encoding='utf-8')
    print('\n'.join(resumo))
    print(f'\nCSV tratado gerado: {SAIDA}')
    return dados


if __name__ == '__main__':
    preparar()
