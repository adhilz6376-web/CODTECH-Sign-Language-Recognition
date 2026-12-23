import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the training and testing datasets
train = pd.read_csv("data/sign_mnist_train.csv")
test = pd.read_csv("data/sign_mnist_test.csv")

# Separate pixel values from labels
X_train = train.drop(columns=["label"])
y_train = train["label"]

X_test = test.drop(columns=["label"])
y_test = test["label"]

# Keep the original label positions for A to Z
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Create and train the model
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

print("Training the model...")
model.fit(X_train, y_train)

# Predict the signs in the test dataset
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Sign Language Recognition")
print(f"Accuracy: {accuracy * 100:.2f}%")

# Show the first test image and its predicted letter
index = 0
actual = letters[int(y_test.iloc[index])]
predicted = letters[int(predictions[index])]
image = X_test.iloc[index].values.reshape(28, 28)

plt.imshow(image, cmap="gray")
plt.title(f"Actual: {actual} | Predicted: {predicted}")
plt.axis("off")
plt.tight_layout()
plt.savefig("sign_prediction.png")
plt.show()