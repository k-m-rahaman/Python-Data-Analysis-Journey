
import tensorflow as tf


def main():
    print("TensorFlow Version:", tf.__version__)

    # Creating a constant tensor
    tensor = tf.constant([10, 20, 30, 40])

    print("\nTensor:")
    print(tensor)

    # Tensor properties
    print("\nShape:", tensor.shape)
    print("Data Type:", tensor.dtype)

    # Tensor operations
    print("\nAddition:", tensor + 5)
    print("Multiplication:", tensor * 2)
    print("Sum:", tf.reduce_sum(tensor))

    # Creating a variable
    variable = tf.Variable([10.0, 20.0, 30.0])

    print("\nOriginal Variable:", variable.numpy())

    # Updating variable values
    variable.assign_add([1.0, 1.0, 1.0])

    print("Updated Variable:", variable.numpy())


if __name__ == "__main__":
    main()
