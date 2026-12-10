
import tensorflow as tf


def main():
    # Creating tensors
    a = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
    b = tf.constant([[5, 6], [7, 8]], dtype=tf.float32)

    print("Tensor A:")
    print(a.numpy())

    print("\nTensor Addition:")
    print((a + b).numpy())

    print("\nMatrix Multiplication:")
    print(tf.matmul(a, b).numpy())

    # Reshaping a tensor
    print("\nReshaped Tensor:")
    print(tf.reshape(a, (4,)).numpy())

    # Broadcasting
    print("\nBroadcasting:")
    print((a + [10, 20]).numpy())

    # Automatic differentiation
    x = tf.Variable(3.0)

    with tf.GradientTape() as tape:
        y = x**2 + 2*x + 1

    gradient = tape.gradient(y, x)

    print("\nFunction Value:", y.numpy())
    print("Gradient:", gradient.numpy())


if __name__ == "__main__":
    main()
