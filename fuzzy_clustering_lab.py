import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import skfuzzy as fuzz

# 1. Завдання
# Сегментація користувачів інтернет-магазину за двома ознаками:
# - середній місячний виторг
# - кількість відвідувань сайту
# Мета: автоматично виділити 3 сегменти користувачів.

# 2. Генерація даних (імітація трьох груп користувачів)
centers = [[1, 5], [5, 6], [3, 3]]
data, _ = make_blobs(n_samples=400, centers=centers, random_state=42)

plt.scatter(data[:, 0], data[:, 1])
plt.title("Згенеровані дані (користувачі)")
plt.xlabel("Ознака 1")
plt.ylabel("Ознака 2")
plt.show()

# 3. Кластеризація методом нечітких c-середніх
#    - data.T тому що skfuzzy очікує (features, samples)
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
    data.T, c=3, m=2, error=0.005, maxiter=1000, init=None
)

# Жорсткі мітки — беремо максимальну приналежність
fuzzy_labels = np.argmax(u, axis=0)

# Відображення кластерів
for i in range(3):
    cluster_points = data[fuzzy_labels == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Кластер {i+1}')

plt.scatter(cntr[:, 0], cntr[:, 1], marker='*', s=200, color='yellow', label='Центри')
plt.title("Кластери з центрами (skfuzzy)")
plt.xlabel("Ознака 1")
plt.ylabel("Ознака 2")
plt.legend()
plt.show()

# Графік зміни значень цільової функції
plt.plot(jm)
plt.xlabel("Ітерації")
plt.ylabel("Значення цільової функції")
plt.title("Зміна цільової функції (JM)")
plt.grid(True)
plt.show()

# Вивід центрів
print("Знайдені центри кластерів:")
for i, c in enumerate(cntr):
    print(f"Центр {i+1}: {c}")
