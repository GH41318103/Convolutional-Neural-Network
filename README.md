# Simple Neural Network Training in C++17

This project implements a simple neural network training program in C++17, demonstrating multi-threading for faster training.
The program includes forward and backward propagation, learning rate adjustment, and exporting training results to a CSV file.

Features

  - ReLU and Sigmoid activation functions
  
  - Multi-threaded training using std::thread
  
  - Learning rate adjustment based on loss improvement
  
  - Exporting training results to training_results.csv in the data directory
  
  - Uses C++17 features such as std::filesystem for file handling

Usage

  1. Compile the program using a C++17 compatible compiler.
  
  2. Run the executable to start the training process.
  
  3. After training, check the data directory for the training_results.csv file containing epoch and loss data.

License

  - This project is licensed under the MIT License. See the LICENSE file for details.

Note

    This project is intended for educational and demonstration purposes only.
    The neural network architecture is a simplified model inspired by CNN concepts and is not suitable 
    for production or real-world applications without further enhancements such as data preprocessing,
    regularization, and more advanced architectures.

### Demo Video

https://youtu.be/bWhVZkobNac

===========================================================================

# C++17 簡易神經網路訓練範例

## 本專案使用 C++17 實作一個簡易神經網路訓練程式，示範如何透過多執行緒（multi-threading）提升訓練效能。內容包含前向傳播、反向傳播、學習率調整，以及將訓練結果輸出為 CSV 檔案。

功能特色

  - 支援 ReLU 與 Sigmoid 啟動函數
  
  - 使用 std::thread 進行多執行緒訓練
  
  - 根據 loss 改善情況自動調整學習率
  
  - 輸出訓練結果至 data/training_results.csv
  
  - 使用 C++17 功能如 std::filesystem 進行檔案處理

使用方式

  - 使用支援 C++17 的編譯器進行編譯。
  
  - 執行程式開始訓練流程。
  
  - 訓練完成後，至 data 資料夾查看 training_results.csv（包含 epoch 與 loss）。

授權條款

  - 本專案採用 MIT License 授權，詳見 LICENSE 檔案。

注意事項

    本專案僅供教學與示範用途。
    所使用的神經網路為簡化模型（概念上參考 CNN），若要應用於實務場景，仍需加入資料前處理、正則化、更複雜架構等機制以提升效能與泛化能力。

### 範例影片

https://youtu.be/bWhVZkobNac
