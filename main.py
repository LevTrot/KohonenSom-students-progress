import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

def generate_students(n=40):
    data = []

    for _ in range(n):
        avg_grade = np.random.uniform(4, 10)          # средний балл
        attendance = np.random.uniform(40, 100)       # посещаемость
        study_hours = np.random.uniform(0, 25)        # часы подготовки
        absences = np.random.uniform(0, 20)           # пропуски
        labs_done = np.random.uniform(0, 10)          # выполненные лабы

        activity = np.random.randint(0, 3) / 2        # 0,0.5,1
        motivation = np.random.randint(1, 6) / 5
        stress = np.random.randint(1, 6) / 5

        budget = np.random.randint(0, 2)              # 0/1
        format_type = np.random.randint(0, 2)         # 0/1

        data.append([
            avg_grade, attendance, study_hours, absences, labs_done,
            activity, motivation, stress, budget, format_type
        ])

    return np.array(data)

data = generate_students(40)

def normalize(X):
    return (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-8)

data_norm = normalize(data)

class KohonenNetwork:
    def __init__(self, n_clusters, input_dim, lr=0.5):
        self.n_clusters = n_clusters
        self.lr = lr
        self.weights = np.random.rand(n_clusters, input_dim)

    def winner(self, x):
        distances = np.linalg.norm(self.weights - x, axis=1)
        return np.argmin(distances)

    def train(self, X, epochs=100):
        for epoch in range(epochs):
            lr = self.lr * (1 - epoch / epochs)

            for x in X:
                w = self.winner(x)
                self.weights[w] += lr * (x - self.weights[w])

    def predict(self, X):
        return np.array([self.winner(x) for x in X])

errors = []
cluster_range = range(2, 7)

for k in cluster_range:
    model = KohonenNetwork(k, data_norm.shape[1])
    model.train(data_norm, epochs=100)

    labels = model.predict(data_norm)

    error = 0
    for i, x in enumerate(data_norm):
        error += np.linalg.norm(x - model.weights[labels[i]])

    errors.append(error)

plt.figure()
plt.plot(cluster_range, errors, marker='o')
plt.title("Подбор числа кластеров")
plt.xlabel("Количество кластеров")
plt.ylabel("Ошибка")
plt.show()

optimal_clusters = 4

model = KohonenNetwork(optimal_clusters, data_norm.shape[1])
model.train(data_norm, epochs=200)
labels = model.predict(data_norm)

print("Кластеры студентов:")
print(labels)

class KohonenSOM:
    def __init__(self, m, n, input_dim, lr=0.5, sigma=1.0):
        self.m = m
        self.n = n
        self.lr = lr
        self.sigma = sigma
        self.weights = np.random.rand(m, n, input_dim)

    def winner(self, x):
        distances = np.linalg.norm(self.weights - x, axis=2)
        return np.unravel_index(np.argmin(distances), (self.m, self.n))

    def train(self, X, epochs=100):
        for epoch in range(epochs):
            lr = self.lr * (1 - epoch / epochs)
            sigma = self.sigma * (1 - epoch / epochs)

            for x in X:
                win = self.winner(x)

                for i in range(self.m):
                    for j in range(self.n):
                        dist = np.linalg.norm(np.array([i, j]) - np.array(win))
                        h = np.exp(-(dist**2) / (2 * sigma**2))

                        self.weights[i, j] += lr * h * (x - self.weights[i, j])

som = KohonenSOM(6, 6, data_norm.shape[1])
som.train(data_norm, epochs=200)

feature_index = 0

map_values = som.weights[:, :, feature_index]

print("\nРазбиение студентов по кластерам:\n")

for cluster in range(optimal_clusters):
    print(f"\nКластер {cluster}:")
    for i, label in enumerate(labels):
        if label == cluster:
            print(f"Студент {i}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

im1 = axes[0].imshow(som.weights[:, :, 0])
axes[0].set_title("Средний балл")
plt.colorbar(im1, ax=axes[0])

# Мотивация
im2 = axes[1].imshow(som.weights[:, :, 6])
axes[1].set_title("Мотивация")
plt.colorbar(im2, ax=axes[1])

# Выполненные лабы
im3 = axes[2].imshow(som.weights[:, :, 4])
axes[2].set_title("Выполненные лабы")
plt.colorbar(im3, ax=axes[2])

plt.tight_layout()
plt.show()