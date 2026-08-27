#  PREPARANDO O AMBIENTE:
import numpy as np
from scipy.stats import norm

# Exercicio 1
"""Uma determinada população possui média de altura igual a 175cm, 
com desvio padrão de 10cm. Sabendo que as alturas dessa população 
seguem uma Distribuição Normal, determine:
a) A probabilidade de encontrarmos uma pessoa com altura menor que 
164cm, na sequência classifique este evento quanto ao resultado 
probabilístico. 
b) A probabilidade de encontrarmos uma pessoa com altura maior que 
164cm, na sequência classifique este evento quanto ao resultado 
probabilístico. 
c) A probabilidade de encontrarmos uma pessoa com altura entre             
164cm e 174cm, na sequência classifique este evento quanto ao 
resultado probabilístico. """
#---a---)
a = norm.cdf(164, 175, 10)
print(a)

#---b---)
b = norm.sf(164, 175, 10)
print(b)
#ou
ab = 1-norm.cdf(164, 175, 10)
print(ab)

#c)
ac = norm.cdf(164, 175, 10)
bc = norm.cdf(174, 175, 10)
c = (bc-ac)
print(c)


# Exercicio 2
"""Uma companhia elétrica fabrica resistores que têm uma resistência 
média de 100Ω e um desvio padrão de 10Ω. A distribuição de 
resistência é normal. Qual a probabilidade de uma amostra aleatória de 
25 resistores ter uma resistência média menor que 95Ω? Classifique 
este evento quanto ao resultado probabilístico."""


# Primeiro devemos encontrar o erro padrão da média amostral:                             
dp = 10 / np.sqrt(25)
# Agora podemos encontrar a probabilidade:
print(norm.cdf(95, 100, dp))                                    
# Portanto, P(≤ 95) ≈ 0,0062 ; é um evento pouco provável.

#Exercicio 3
"""Um homem normal bebe cerca de 2L de água quando pratica atividades 
ao ar livre, com desvio padrão de 0,7L.
Você está planejando um dia inteiro na natureza com 50 homens e 
levará 110L de água. Qual a probabilidade de você ficar sem água? 
Classifique este evento quanto ao resultado probabilístico."""

# Primeiro devemos encontrar a média amostral:
m = 110 / 50
# Agora devemos encontrar o erro padrão da média amostral:                              
dp = 0.7 / np.sqrt(50)
# Agora podemos encontrar a probabilidade:
print(norm.sf(m, 2, dp))                                                   
# Portanto, P(     ≥ 2) ≈ 0,0216 ; é um evento pouco provável.


