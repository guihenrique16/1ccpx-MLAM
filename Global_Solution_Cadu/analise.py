"""Global Solution 2026.2 | Cadu | Modelagem Linear | Questões 02 a 07.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score

PASTA_PROJETO = Path(__file__).resolve().parent
ARQUIVO = PASTA_PROJETO / 'dados' / 'consumo_residencial_tratado.csv'
PASTA_RESULTADOS = PASTA_PROJETO / 'resultados'
PASTA_RESULTADOS.mkdir(exist_ok=True)
if not ARQUIVO.exists():
    raise FileNotFoundError('Execute preparar_dados.py antes de analise.py.')

df = pd.read_csv(ARQUIVO, parse_dates=['Data'], encoding='utf-8-sig')
df = df.sort_values(['Regiao', 'Data']).reset_index(drop=True)
sns.set_theme(style='whitegrid')
print(f'CADU | {len(df)} observações | {df.Data.min():%m/%Y} a {df.Data.max():%m/%Y}')


def secao(numero, nome):
    print(f'\n{"=" * 65}\nQUESTÃO {numero} — {nome}\n{"=" * 65}')


def salvar_grafico(nome):
    plt.tight_layout()
    destino = PASTA_RESULTADOS / nome
    plt.savefig(destino, dpi=180, bbox_inches='tight')
    plt.close()
    print(f'Gráfico salvo: {destino}')


# QUESTÃO 02 — Distribuição Normal
secao('02', 'Distribuição Normal (assumida no enunciado)')
x = df['Consumo_Medio_kWh'].to_numpy()
media, mediana, desvio = x.mean(), np.median(x), x.std(ddof=0)
p_a = stats.norm.cdf(media, loc=media, scale=desvio)
p_b = stats.norm.sf(mediana, loc=media, scale=desvio)
print(f'Média: {media:.4f} | Mediana: {mediana:.4f} | σ: {desvio:.4f} kWh')
print(f'a) P(X < média) = {p_a:.2%} — evento equiprovável')
print(f'b) P(X > mediana) = {p_b:.2%} — evento possível, abaixo de 50%')
print('Aviso: a normalidade é suposição da questão, não normalidade demonstrada.')
grade = np.linspace(media - 4 * desvio, media + 4 * desvio, 400)
plt.figure(figsize=(10, 5))
plt.hist(x, bins=18, density=True, alpha=.35, label='Observado')
plt.plot(grade, stats.norm.pdf(grade, media, desvio), label='Normal assumida')
plt.axvline(media, ls='--', label='Média')
plt.axvline(mediana, ls=':', label='Mediana')
plt.title('Q02 | Distribuição normal assumida')
plt.xlabel('Consumo médio (kWh/unidade/mês)')
plt.ylabel('Densidade')
plt.legend()
salvar_grafico('q02_distribuicao_normal.png')


# QUESTÃO 03 — Testes de Hipótese
secao('03', 'Testes Z unilaterais')
referencia, sigma = media, desvio
# Mantém o critério do trabalho anterior: menor e maior média regional.
medias_regiao = df.groupby('Regiao')['Consumo_Medio_kWh'].mean().sort_values()
for letra, regiao, n, alfa, lado in [
    ('a', medias_regiao.index[0], 20, .06, 'menor'),
    ('b', medias_regiao.index[-1], 25, .09, 'maior')
]:
    amostra = df.loc[df['Regiao'] == regiao, 'Consumo_Medio_kWh'].sample(n=n, random_state=2026)
    media_amostra = amostra.mean()
    z = (media_amostra - referencia) / (sigma / np.sqrt(n))
    p = stats.norm.cdf(z) if lado == 'menor' else stats.norm.sf(z)
    critico = stats.norm.ppf(alfa if lado == 'menor' else 1 - alfa)
    print(f'{letra}) {regiao} | n={n} | α={alfa:.0%} | H0: μ={referencia:.3f} | H1: μ {"<" if lado == "menor" else ">"} {referencia:.3f}')
    print(f'   média amostral={media_amostra:.3f} | Z={z:.4f} | Z crítico={critico:.4f} | p={p:.6g}')
    print('   Decisão:', 'Rejeitar H0' if p < alfa else 'Não rejeitar H0')
print('Limitação: amostras regionais com meses dependentes; os testes são exploratórios.')


# QUESTÃO 04 — Análise Bivariada e Regressão Linear Simples
secao('04', 'Análise bivariada')
variaveis = df[['Consumidores', 'Consumo_MWh']]
cov = variaveis.cov().iloc[0, 1]
r = variaveis.corr().iloc[0, 1]
modelo_simples = sm.OLS(df['Consumo_MWh'], sm.add_constant(df[['Consumidores']])).fit()
a, b = modelo_simples.params['const'], modelo_simples.params['Consumidores']
exemplo = int(df['Consumidores'].median())
previsao = a + b * exemplo
print(f'Covariância: {cov:.3f} | Pearson r: {r:.6f}')
print(f'Regressão: Consumo_MWh = {a:.6f} + {b:.6f} × Consumidores')
print(f'R²={modelo_simples.rsquared:.6f} | Teste F={modelo_simples.fvalue:.3f} | p={modelo_simples.f_pvalue:.3g}')
print(f'Previsão para {exemplo:,} consumidores: {previsao:,.2f} MWh')
plt.figure(figsize=(10, 5))
sns.scatterplot(data=df, x='Consumidores', y='Consumo_MWh', hue='Regiao')
valores = np.linspace(df.Consumidores.min(), df.Consumidores.max(), 100)
plt.plot(valores, a + b * valores, color='black', label='Regressão')
plt.title('Q04 | Consumo versus número de consumidores')
plt.xlabel('Unidades consumidoras')
plt.ylabel('Consumo total (MWh)')
plt.legend()
salvar_grafico('q04_dispersao_reta.png')
plt.figure(figsize=(6, 4))
sns.heatmap(variaveis.corr(), annot=True, vmin=-1, vmax=1, cmap='coolwarm', fmt='.4f')
plt.title('Q04 | Correlação de Pearson')
salvar_grafico('q04_correlacao_pearson.png')


# QUESTÃO 05 — Análise Multivariada e Regressão Linear Múltipla
secao('05', 'Análise multivariada')
colunas = ['Consumo_MWh', 'Consumidores', 'Indice_Tempo']
print('Matriz de covariância:\n', df[colunas].cov().round(3).to_string())
print('Matriz de Pearson:\n', df[colunas].corr().round(4).to_string())
modelo_multiplo = sm.OLS(df['Consumo_MWh'], sm.add_constant(df[['Consumidores', 'Indice_Tempo']])).fit()
a2, b2, c2 = [modelo_multiplo.params[k] for k in ['const', 'Consumidores', 'Indice_Tempo']]
linha = df.iloc[len(df) // 2]
pred2 = a2 + b2 * linha['Consumidores'] + c2 * linha['Indice_Tempo']
print(f'Equação: Consumo_MWh = {a2:.6f} + {b2:.6f} × Consumidores + {c2:.6f} × Indice_Tempo')
print(f'R²={modelo_multiplo.rsquared:.6f} | Teste F={modelo_multiplo.fvalue:.3f} | p={modelo_multiplo.f_pvalue:.3g}')
print(f'Previsão (Consumidores={linha.Consumidores:,.0f}, tempo={linha.Indice_Tempo:.0f}): {pred2:,.2f} MWh')
pd.plotting.scatter_matrix(df[colunas], figsize=(9, 8), diagonal='hist', alpha=.6)
plt.suptitle('Q05 | Dispersões entre variáveis quantitativas', y=1.02)
salvar_grafico('q05_dispersoes.png')
plt.figure(figsize=(7, 5))
sns.heatmap(df[colunas].corr(), annot=True, vmin=-1, vmax=1, cmap='coolwarm', fmt='.3f')
plt.title('Q05 | Matriz de Pearson')
salvar_grafico('q05_matriz_correlacao.png')


# QUESTÃO 06 — Regressão Logística Binária
secao('06', 'Regressão logística')
dados = df.dropna(subset=['Consumo_Medio_Anterior_kWh', 'Consumidores_Anterior']).copy()
treino = dados[dados['Ano'] <= 2024].copy()
teste = dados[dados['Ano'] == 2025].copy()
limite = treino['Consumo_Medio_kWh'].quantile(.75)
for parte in [treino, teste]:
    parte['Alto_Consumo'] = (parte['Consumo_Medio_kWh'] > limite).astype(int)
features = ['Consumo_Medio_Anterior_kWh', 'Consumidores_Anterior', 'Indice_Tempo']
logistica = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=2026))
logistica.fit(treino[features], treino['Alto_Consumo'])
y = teste['Alto_Consumo']
y_pred = logistica.predict(teste[features])
matriz = confusion_matrix(y, y_pred, labels=[0, 1])
reg = logistica.named_steps['logisticregression']
betas = reg.coef_.ravel()
termos = ''.join(f' {"+" if coef >= 0 else "-"} {abs(coef):.6f} × z({nome})' for nome, coef in zip(features, betas))
print(f'Alto consumo: acima de {limite:.3f} kWh/unidade/mês (percentil 75 do treino)')
print(f'log(p/(1-p)) = {reg.intercept_[0]:.6f}{termos}')
print('z(X) = (X − média do treino) / desvio do treino; classe 1 se p ≥ 0,5')
print('Matriz de confusão [real nas linhas, previsto nas colunas]:\n', matriz)
print(f'Acurácia: {accuracy_score(y, y_pred):.2%} | Balanceada: {balanced_accuracy_score(y, y_pred):.2%}')
ex = teste.iloc[[0]]
print(f'Exemplo: {ex.iloc[0].Regiao} em {ex.iloc[0].Data:%m/%Y} | P(alto)={logistica.predict_proba(ex[features])[0, 1]:.2%} | Classe={logistica.predict(ex[features])[0]}')
print('Alto consumo é rótulo estatístico, NÃO regra da Tarifa Social.')
plt.figure(figsize=(6, 5))
sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues', xticklabels=['Prev. normal', 'Prev. alto'], yticklabels=['Real normal', 'Real alto'])
plt.title('Q06 | Matriz de confusão — teste 2025')
salvar_grafico('q06_matriz_confusao.png')


# QUESTÃO 07 — Indicadores e Interpretação para o Relatório
secao('07', 'Indicadores regionais e anuais')
print('Média e desvio regional (kWh/unidade/mês):\n', df.groupby('Regiao')['Consumo_Medio_kWh'].agg(['mean', 'std']).round(2).to_string())
print('Resumo anual:\n', df.groupby('Ano')['Consumo_Medio_kWh'].agg(['mean', 'median', 'std']).round(2).to_string())
print('Insight: há diferenças relevantes entre regiões; estes números NÃO representam individualmente famílias do CadÚnico.')
print('Limitações: dados agregados, variação sazonal, dependência temporal e diferenças fixas regionais.')
plt.figure(figsize=(11, 5))
sns.lineplot(data=df, x='Data', y='Consumo_Medio_kWh', hue='Regiao', estimator=None)
plt.title('Q07 | Consumo médio por região — 2023 a 2025')
plt.xlabel('Mês')
plt.ylabel('kWh por unidade consumidora')
plt.legend(title='Região', bbox_to_anchor=(1.02, 1), loc='upper left')
salvar_grafico('q07_evolucao_regional.png')

print(f'\nFIM. Gráficos salvos em: {PASTA_RESULTADOS}')
