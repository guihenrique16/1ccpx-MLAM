import random
import numpy as np

numeros = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
vies = [
    0.111, 0.111, 0.111, 0.111,
    0.01,
    0.111, 0.111, 0.111, 0.111, 0.111
]
moedas = 0

input("Pressione Enter para sortear...")

numero_sorteado = np.random.choice(
    numeros,
    size=1,
    replace=False,
    p=vies
)

print("Número sorteado:", numero_sorteado[0])

if numero_sorteado[0] == 5:
    moedas = moedas + 10
    print("Parabéns! Você ganhou 10 moedas!")
else:
    print("Você não ganhou desta vez.")

print("Quantidade de moedas:", moedas)