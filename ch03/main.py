from relu import relu
from sigmoid import sigmoid
from step_function import step_function
import numpy as np

if __name__ == '__main__':
    # 입력층 -> 1층 신호 전달
    print('입력층 -> 1층')
    X = np.array([1.0, 0.5])
    W1 = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    B1 = np.array([0.1, 0.2, 0.3])

    print(W1.shape)
    print(X.shape)
    print(B1.shape)

    A1 = np.dot(X, W1) + B1 # 은닉층에서 가중치와 편향의 총합
    Z1 = sigmoid(A1) # 시그모이드 활성화 함수로 변환

    print(A1)
    print(Z1)

    # 1층 -> 2층 신호 전달
    W2 = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
    B2 = np.array([0.1, 0.2])

    print('\n1층 -> 2층')
    print(Z1.shape)
    print(W2.shape)
    print(B2.shape)

    A2 = np.dot(Z1, W2) + B2
    Z2 = sigmoid(A2)

    print(A2)
    print(Z2)

    # 2층 -> 출력층 신호 전달
    
    # 출력층 활성화 함수: 코드 일관성을 위해 항등 함수 사용
    def identity_function(x):
        return x
    
    W3 = np.array([[0.1, 0.3], [0.2, 0.4]])
    B3 = np.array([0.1, 0.2])

    A3 = np.dot(W3, Z2) + B3
    Y = identity_function(A3) # or Y = A3