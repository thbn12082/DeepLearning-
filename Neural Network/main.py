import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# 1. Tạo dữ liệu 2D dạng "two moons" để có ranh giới phân lớp cong.
X, y = make_moons(n_samples=600, noise=0.25, random_state=42)

# Chia dữ liệu thành tập train/test để đo model trên dữ liệu chưa thấy.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


# 2. Logistic Regression: baseline tuyến tính.
logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(random_state=42),
)
logistic_model.fit(X_train, y_train)


# 3. Neural Network nhỏ bằng scikit-learn, không dùng PyTorch/TensorFlow.
nn_model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(16, 16),
        activation="tanh",
        solver="adam",
        learning_rate_init=0.01,
        max_iter=2000,
        random_state=42,
    ),
)
nn_model.fit(X_train, y_train)


# 4. In accuracy của hai model trên tập test.
logistic_acc = accuracy_score(y_test, logistic_model.predict(X_test))
nn_acc = accuracy_score(y_test, nn_model.predict(X_test))

print(f"Accuracy Logistic Regression: {logistic_acc:.3f}")
print(f"Accuracy Neural Network:      {nn_acc:.3f}")


def plot_decision_boundary(ax, model, X, y, title):
    """Vẽ vùng dự đoán của model trên mặt phẳng 2D."""
    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6

    # Tạo lưới điểm dày để hỏi model dự đoán từng vùng trên mặt phẳng.
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    proba = model.predict_proba(grid)[:, 1].reshape(xx.shape)

    # Nền màu là xác suất thuộc class 1, đường contour là ranh giới quyết định.
    ax.contourf(xx, yy, proba, levels=20, cmap="RdBu", alpha=0.55)
    ax.contour(xx, yy, proba, levels=[0.5], colors="black", linewidths=2)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="white", s=35)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")


# 5. Vẽ 3 hình: dữ liệu gốc, boundary Logistic Regression, boundary Neural Network.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu", edgecolor="white", s=35)
axes[0].set_title("Dữ liệu ban đầu")
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")

plot_decision_boundary(
    axes[1], logistic_model, X, y, "Logistic Regression: ranh giới gần tuyến tính"
)
plot_decision_boundary(
    axes[2], nn_model, X, y, "Neural Network: ranh giới cong hơn"
)

plt.tight_layout()
plt.savefig("decision_boundaries.png", dpi=150)

# Nếu môi trường hỗ trợ cửa sổ đồ họa thì hiển thị, nếu không thì chỉ lưu ảnh.
if "agg" not in plt.get_backend().lower():
    plt.show()
else:
    print("Đã lưu biểu đồ vào file: decision_boundaries.png")
