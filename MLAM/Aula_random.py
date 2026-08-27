import random
import numpy as np

# - Gerar Números Inteiros Pseudoaleatórios:
print(random.sample(range(1, 11), 5))

# - Gerar Números Decimais Pseudoaleatórios:
print([random.randint(1, 10) for _ in range(5)])

print([round(random.uniform(1, 10), 2) for _ in range(5)])

# - Gerar Números Pseudoaleatórios Viciados:
random.seed(1)
print([random.randint(1, 100) for _ in range(9)])

# - Gerar Sorteios com Nomes Pseudoaleatórios:
Amostra = ["Gabriel", "Gustavo", "Lucas", "Camila", "João", "Gabriela"]
print(random.sample(Amostra, 3))

# - Gerar Sorteios com Nomes Pseudoaleatórios Viciados:
Amostra2 = ["Gabriel", "Gustavo", "Lucas", "Camila", "João", "Gabriela"]
vies = [0.1, 0.2, 0.05, 0.15, 0.1, 0.4]
print(np.random.choice(Amostra2, size=3, replace=False, p=vies))

