import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



# =====================================================================
# 1. CARREGAMENTO DOS DADOS (Exercício 01)
# =====================================================================
try:
    # Usando o arquivo principal de eventos CME de 2 anos
    df = pd.read_csv("cme_events_2year.csv")
    print("✅ Base de dados 'cme_events_2year.csv' carregada com sucesso!")
    
    # Vamos exibir as colunas para checar o que tem no arquivo
    print("\nCampos identificados na telemetria:", list(df.columns))
except FileNotFoundError:
    print("❌ Erro: O arquivo 'cme_events_2year.csv' não foi encontrado na pasta.")
    print("Certifique-se de mover o arquivo do ZIP para a pasta aberta no VS Code.")
    exit()

# Mapeamento das Variáveis para o Edital:
# Contínua: Velocidade (speed) do vento solar/plasma em km/s
col_continua = 'speed' 

# Discreta: Meio-ângulo (half_angle) do arco da ejeção. 
# Como os ângulos costumam ser registrados em graus inteiros, funciona perfeitamente como discreta.
col_discreta = 'half_angle' 

# Tratamento de dados: Removendo linhas vazias nessas colunas cruciais
df = df.dropna(subset=[col_continua, col_discreta])

# Garante que o ângulo seja tratado matematicamente como número inteiro (discreto)
df[col_discreta] = df[col_discreta].astype(int)


# =====================================================================
# 2. TABELAS DE DISTRIBUIÇÃO DE FREQUÊNCIAS (Exercício 02)
# =====================================================================
print("\n" + "="*60)
print("EXERCÍCIO 02 - TABELAS DE DISTRIBUIÇÃO DE FREQUÊNCIA")
print("="*60)

# a) Variável Quantitativa Discreta (half_angle)
print(f"\na) Tabela de Frequência - Variável Discreta ({col_discreta} em graus):")
tab_discreta = df[col_discreta].value_counts().sort_index().to_frame(name='Freq. Absoluta (Fi)')
tab_discreta['Freq. Relativa % (Fr)'] = (df[col_discreta].value_counts(normalize=True) * 100).sort_index()
tab_discreta['Freq. Acumulada (F_ac)'] = tab_discreta['Freq. Absoluta (Fi)'].cumsum()
# Mostrando apenas as 15 ocorrências mais comuns para não inundar o terminal
print(tab_discreta.head(15).round(2))
print("... (tabela truncada para melhor visualização no terminal) ...")

# b) Variável Quantitativa Contínua (speed) - com F_ac
classes_continua = pd.cut(df[col_continua], bins=5)
tab_continua = classes_continua.value_counts().sort_index().to_frame(name='Freq. Absoluta (Fi)')
tab_continua['Freq. Relativa % (Fr)'] = (classes_continua.value_counts(normalize=True) * 100).sort_index()
tab_continua['Freq. Acumulada (F_ac)'] = tab_continua['Freq. Absoluta (Fi)'].cumsum()
print(tab_continua.round(2))


# =====================================================================
# 3. GRÁFICOS ESTATÍSTICOS (Exercício 03)
# =====================================================================
print("\n📊 Gerando gráficos e salvando na pasta do projeto...")
sns.set_theme(style="darkgrid")

# Gráfico 1: Barras para a Variável Discreta (Top 10 ângulos mais frequentes)
plt.figure(figsize=(10, 5))
top_angulos = df[col_discreta].value_counts().head(10).index
df_filtrado_grafico = df[df[col_discreta].isin(top_angulos)]

sns.countplot(data=df_filtrado_grafico, x=col_discreta, order=top_angulos, palette="plasma")
plt.title('Monitoramento Espacial: Ângulos de Dispersão Mais Frequentes (CME)', fontsize=14, fontweight='bold')
plt.xlabel('Meio-Ângulo da Ejeção (Graus º)', fontsize=12)
plt.ylabel('Frequência Absoluta (Contagem de Eventos)', fontsize=12)
plt.tight_layout()
plt.savefig('grafico_var_discreta.png', dpi=300)
plt.close()

# Gráfico 2: Histograma para a Variável Contínua (Velocidade CME)
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x=col_continua, bins=5, kde=True, color="#d95f02", edgecolor="black")
plt.title('Análise de Telemetria Orbital: Distribuição das Velocidades das CMEs', fontsize=14, fontweight='bold')
plt.xlabel('Velocidade de Propagação (km/s)', fontsize=12)
plt.ylabel('Frequência Absoluta', fontsize=12)
plt.tight_layout()
plt.savefig('grafico_var_continua.png', dpi=300)
plt.close()

print("✅ Gráficos salvos como 'grafico_var_discreta.png' e 'grafico_var_continua.png'.")


# =====================================================================
# 4. ESTATÍSTICA DESCRITIVA / ANÁLISE UNIVARIADA (Exercício 04)
# =====================================================================
print("\n" + "="*60)
print("EXERCÍCIO 04 - ESTATÍSTICA DESCRITIVA (ANÁLISE UNIVARIADA)")
print("="*60)

def calcular_metricas(dataframe, coluna, unidade):
    print(f"\n📊 VARIÁVEL: {coluna.upper()} ({unidade})")
    
    # a) Tendência Central
    media = dataframe[coluna].mean()
    mediana = dataframe[coluna].median()
    moda = dataframe[coluna].mode()[0]
    
    # b) Dispersão
    v_min = dataframe[coluna].min()
    v_max = dataframe[coluna].max()
    amplitude = v_max - v_min
    variancia = dataframe[coluna].var()
    desvio_padrao = dataframe[coluna].std()
    coef_variacao = (desvio_padrao / media) * 100
    
    # c) Separatrizes
    q1 = dataframe[coluna].quantile(0.25)
    q2 = dataframe[coluna].quantile(0.50)
    q3 = dataframe[coluna].quantile(0.75)
    
    print(f"   [Tendência Central] Média: {media:.2f} | Mediana: {mediana:.2f} | Moda: {moda:.2f}")
    print(f"   [Dispersão Básica]  Mínimo: {v_min:.2f} | Máximo: {v_max:.2f} | Amplitude: {amplitude:.2f}")
    print(f"   [Dispersão Avanç.]  Variância: {variancia:.2f} | Desvio Padrão: {desvio_padrao:.2f} | CV: {coef_variacao:.2f}%")
    print(f"   [Separatrizes]      Q1 (25%): {q1:.2f} | Q2 (50%): {q2:.2f} | Q3 (75%): {q3:.2f}")
    
    return q3

# Executando cálculos para as duas colunas
q3_angulo = calcular_metricas(df, col_discreta, "graus")
q3_velocidade = calcular_metricas(df, col_continua, "km/s")


# =====================================================================
# 5. MÓDULO LOGÍCO AUTOMATIZADO (Contexto do Briefing)
# =====================================================================
print("\n" + "="*60)
print("MÓDULO DE TOMADA DE DECISÃO BÁSICA DA MISSÃO")
print("="*60)

# Simulação de análise lógica baseada nos dados reais calculados
print("📡 Escaneando dados recentes dos sensores externos...")

# Simulando a leitura do pior cenário registrado na base para testar o sistema de alerta
velocidade_detectada = df[col_continua].max() 
angulo_detectado = df[col_discreta].max()

print(f"-> Sensores Orbitais: Detectada CME viajando a {velocidade_detectada:.1f} km/s com ângulo de {angulo_detectado}º.")

# Estrutura lógica de tomada de decisão (IA Introdutória/Regras de Negócio)
# Se a velocidade ultrapassar o Terceiro Quartil (Q3), significa que está nos 25% eventos mais severos.
if velocidade_detectada > q3_velocidade:
    print("\n🚨 [ALERTA CRÍTICO DE CLIMA ESPACIAL]")
    print(f"🤖 MOTIVO: Velocidade detectada ultrapassou o limite do Q3 estipulado ({q3_velocidade:.1f} km/s).")
    print("🤖 RESPOSTA AUTOMATIZADA ATIVADA: Recolhendo hastes de comunicação secundárias.")
    print("🤖 STATUS DA MISSÃO: Alterado para [MODO DE SOBREVIVÊNCIA OBLÍQUO].")
else:
    print("\n🟢 [STATUS OPERACIONAL: ESTÁVEL]")
    print("🤖 RESPOSTA AUTOMATIZADA: Manter monitoramento de rotina. Níveis normais.")
print("="*60)