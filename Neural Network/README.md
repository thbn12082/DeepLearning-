# Mini Project: Neural Network từ gốc - Giai đoạn 1

Project này giúp bạn nhìn trực quan vì sao Neural Network có thể học ranh giới cong/phức tạp hơn Logistic Regression, nhưng vẫn chưa cần dùng PyTorch hoặc TensorFlow.

## Cách chạy

```bash
pip install -r requirements.txt
python main.py
```

Khi chạy, console sẽ in accuracy của hai model:

- Logistic Regression
- Neural Network bằng `MLPClassifier` của scikit-learn

Script cũng hiển thị biểu đồ và lưu ảnh vào file `decision_boundaries.png`.

## Dữ liệu là gì?

Demo dùng dữ liệu giả lập `two moons` từ scikit-learn.

Dữ liệu có 2 feature, nên ta có thể vẽ trực tiếp trên mặt phẳng 2D. Hai class tạo thành hai hình bán nguyệt đan vào nhau. Đây là bài toán tốt để quan sát ranh giới phân lớp cong.

## Vì sao Logistic Regression khó học dữ liệu cong?

Logistic Regression học một ranh giới quyết định tuyến tính trong không gian feature gốc. Với dữ liệu 2D, ranh giới đó gần giống một đường thẳng.

Vì dữ liệu `two moons` cần một đường cong uốn theo hai cụm điểm, một đường thẳng thường không thể tách tốt hai class.

## Neural Network khác gì Logistic Regression?

Logistic Regression có thể xem như một model đơn giản gồm:

- input
- một phép biến đổi tuyến tính
- sigmoid để ra xác suất

Neural Network có thêm một hoặc nhiều hidden layer. Mỗi hidden layer học các cách biến đổi dữ liệu trung gian, giúp model tạo ra ranh giới quyết định linh hoạt hơn.

Trong project này, Neural Network là:

```python
MLPClassifier(hidden_layer_sizes=(16, 16), activation="tanh")
```

Nghĩa là model có 2 hidden layer, mỗi layer có 16 neuron.

## Hidden layer có vai trò gì?

Hidden layer giúp model học các đặc trưng trung gian từ dữ liệu ban đầu.

Thay vì chỉ vẽ một đường thẳng trực tiếp trên 2 feature gốc, Neural Network có thể kết hợp nhiều neuron để tạo ra các vùng phân chia phức tạp hơn. Vì vậy nó phù hợp hơn với dữ liệu có ranh giới cong.

## Activation giúp gì?

Activation như `tanh`, `relu`, hoặc `sigmoid` đưa tính phi tuyến vào model.

Nếu không có activation phi tuyến, nhiều layer tuyến tính chồng lên nhau vẫn chỉ tương đương một phép biến đổi tuyến tính lớn. Khi có activation, Neural Network mới có khả năng học các mẫu cong/phức tạp.

## Cần nhìn vào biểu đồ nào để hiểu bài?

Bạn nên nhìn theo thứ tự:

1. **Dữ liệu ban đầu**: hai class tạo thành hai vùng cong dạng bán nguyệt.
2. **Decision boundary của Logistic Regression**: ranh giới gần tuyến tính, nên khó ôm theo hình dạng dữ liệu.
3. **Decision boundary của Neural Network**: ranh giới cong hơn, bám sát cấu trúc hai bán nguyệt tốt hơn.

Điểm chính cần nhớ: Neural Network học tốt hơn không phải vì "thần kỳ", mà vì hidden layer + activation cho phép model tạo ranh giới phi tuyến.
