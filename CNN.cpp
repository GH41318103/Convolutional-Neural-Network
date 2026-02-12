/*
=====================================================================================================================================
這是一個使用 C++17 編寫的簡單神經網絡訓練程式，包含了前向傳播和反向傳播的實現，並使用多線程來加速訓練過程。程式中還包含了學習率調整機制，以及將訓練結果輸出到 CSV 檔案的功能。

內容包括：
1. 定義了 ReLU 和 Sigmoid 激活函數及其導數。
2. 定義了 Sample、Layer 和 Model 結構體來表示訓練樣本、神經網絡的層和整個模型。
3. 實現了 train_worker 函數，該函數在多個線程中運行，負責處理一部分訓練資料並更新模型參數.
4. 在 main 函數中，生成訓練資料，啟動多個線程進行訓練，並在每個 epoch 結束後調整學習率。
5. 最後，將每個 epoch 的平均損失輸出到上一層的 data 資料夾中的 training_results.csv 檔案中，並使用 C++17 的 filesystem 庫來處理資料夾和檔案的創建與寫入。
6. 使用 atomic 來確保在多線程環境中對 total_loss 的安全訪問，避免競爭條件。
7. 使用 shuffle 來打亂資料集，以促進更好的收斂。
8. 使用 He 初始化方法來初始化權重，這有助於促進神經網絡的收斂。
9. 使用 hardware_concurrency 來決定使用多少線程，以充分利用系統的硬體資源。
10. 使用 fixed 和 setprecision 來格式化輸出損失值，讓輸出更易讀。
11. 使用 max 來確保學習率不會低於設定的最小值。
12. 使用 try-catch 塊來捕捉並處理任何與檔案系統相關的錯誤，確保程式的健壯性。
13. 使用 ref 來傳遞資料集給線程，確保線程能夠正確訪問共享的資料。
14. 使用 join 來等待所有線程完成訓練，確保主線程在繼續執行之前所有訓練線程都已經完成。
15. 使用 atomic 的 store 和 load 來確保對 total_loss 的線程安全訪問，避免競爭條件.
16. 使用 vector 來動態管理資料結構，簡化記憶體管理。
17. 使用 uniform_real_distribution 來生成訓練資料，確保資料的多樣性和隨機性。
18. 使用 mt19937 作為隨機數生成器，提供高品質的隨機數。

運作流程：
1. 程式開始時，生成 10 萬筆訓練資料，每筆資料包含 5 個輸入特徵和 5 個對應的目標輸出。
2. 根據系統的硬體併發能力決定使用多少線程來進行訓練，並將資料分成多個 chunk，每個線程處理一個 chunk。
3. 每個線程在 train_worker 函數中進行前向傳播和反向傳播，更新模型的權重和偏置，並累加損失值到 total_loss 中。
4. 在每個 epoch 結束後，計算平均損失並根據損失的改善情況調整學習率。
5. 最後，將每個 epoch 的平均損失輸出到 CSV 檔案中，供後續分析和可視化使用.

視化使用：
1. 可以使用 Excel、Google Sheets 或任何支持 CSV 格式的工具來打開 training_results.csv 檔案，並繪製 epoch 與 loss 的折線圖，以觀察訓練過程中的損失變化趨勢.

本專案架構:
- thread.cpp (主程式檔案，包含神經網絡的定義、訓練邏輯和資料輸出功能)

所使用的函式庫:
- <iostream>：用於輸出訓練過程中的資訊。
- <vector>：用於動態管理資料結構，如訓練資料、模型層的權重和偏置等。
- <thread>：用於創建和管理多線程，以加速訓練過程。
- <cmath>：用於數學運算，如指數函數和平方根等。
- <iomanip>：用於格式化輸出，如設定小數點精度。
- <atomic>：用於確保在多線程環境中對 total_loss 的安全訪問，避免競爭條件。
- <chrono>：用於測量訓練過程的時間。
- <random>：用於生成訓練資料和初始化權重的隨機數。
- <algorithm>：用於打亂資料集以促進更好的收斂
- <fstream>：用於寫入訓練結果到 CSV 檔案。
- <filesystem>：用於處理資料夾和檔案的創建與寫入，確保程式能夠自動建立必要的資料夾並將結果保存到指定位置。


專案屬於 MIT License，允許任何人自由使用、修改和分發程式碼，但需要保留原始版權聲明和許可條款。

備註:
- 這個程式是一個簡化的神經網絡訓練範例(This is a simplified example of a neural network training program)，主要用於演示多線程訓練和基本的神經網絡結構，並不適合用於實際的生產環境或複雜的任務。
- 此神經網絡訓練架構非常基礎，僅包含了前向傳播和反向傳播的核心邏輯，並使用了簡單的激活函數和損失函數。在實際應用中，可能需要考慮更多的因素，如資料預處理、模型正則化、更多的激活函數選擇、更複雜的模型結構等，以提高模型的性能和泛化能力。
- 此神經網絡訓練架構屬於CNN（Convolutional Neural Network）的簡化版本，主要用於演示多線程訓練和基本的神經網絡結構，並不適合用於實際的生產環境或複雜的任務。
- 在實際應用中，可能需要考慮更多的因素，如資料預處理、模型正則化、更多的激活函數選擇、更複雜的模型結構等，以提高模型的性能和泛化能力。
- 此程式的目的是為了教育和演示目的，展示如何使用 C++17 來實現一個簡單的神經網絡訓練程式，並利用多線程來加速訓練過程。

Description(0/200):
    This is a simple neural network training program written in C++17, demonstrating the use of multi-threading to speed up the training process. 
    The program includes forward and backward propagation, learning rate adjustment, and exporting training results to a CSV file. 
    It is designed for educational purposes and is not intended for production use or complex tasks.

=====================================================================================================================================
*/
#include <iostream>
#include <vector>
#include <thread>
#include <cmath>
#include <iomanip>
#include <atomic>
#include <chrono>
#include <random>
#include <algorithm>
#include <fstream>
#include <filesystem> // C++17 標準庫，用於處理資料夾

using namespace std; // 使用 std 命名空間來簡化程式碼
namespace fs = std::filesystem; // 使用 std::filesystem 命名空間來簡化程式碼

// --- Math Functions ---
inline double relu(double x) { return x > 0 ? x : 0; } // ReLU 激活函數
inline double d_relu(double x) { return x > 0 ? 1 : 0; } // ReLU 的導數
inline double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); } // Sigmoid 激活函數
inline double d_sigmoid(double x) { return x * (1.0 - x); } // Sigmoid 的導數

// --- Data Structures ---
// Sample 結構體表示一個訓練樣本，包含輸入特徵 x 和對應的目標輸出 y
struct Sample {
    vector<double> x; // 輸入特徵
    vector<double> y; // 目標輸出
};

// Layer 結構體表示神經網絡中的一層，包含權重和偏置
struct Layer {
    vector<vector<double>> weights; // 權重矩陣，大小為 (out_size x in_size)
    vector<double> biases; // 偏置向量，大小為 out_size

    // Layer 的構造函數，初始化權重和偏置
    Layer(int in_size, int out_size) {
        weights.assign(out_size, vector<double>(in_size)); // 初始化權重矩陣
        biases.assign(out_size, 0.1); // 初始化偏置向量，初始值為 0.1
        mt19937 gen(random_device{}()); // 隨機數生成器
        // He Initialization
        // 使用 He 初始化方法來初始化權重，這有助於促進神經網絡的收斂
        normal_distribution<double> dist(0.0, sqrt(2.0 / in_size)); // 標準差為 sqrt(2/in_size) 的正態分布

        // 為權重矩陣中的每個元素生成一個隨機值
        for (auto& row : weights)
            for (auto& w : row) w = dist(gen); // 初始化權重為 He 初始化的隨機值
    }
};

// Model 結構體表示整個神經網絡模型，包含多層 Layer
struct Model {
    vector<Layer> layers; // 存放神經網絡的各層
    Model() {
        layers.emplace_back(5, 25);  // 第一層：輸入大小為 5，輸出大小為 25
        layers.emplace_back(25, 50); // 第二層：輸入大小為 25，輸出大小為 50
        layers.emplace_back(50, 25); // 第三層：輸入大小為 50，輸出大小為 25
        layers.emplace_back(25, 5);  // 第四層：輸入大小為 25，輸出大小為 5
    }
} model; // 全局模型實例

atomic<double> total_loss(0.0); // 使用 atomic 來確保在多線程環境中對 total_loss 的安全訪問，避免競爭條件
vector<double> loss_history; // 用於保存每個 epoch 的平均損失，以便後續分析和可視化

// --- Training Worker ---
// train_worker 函數是每個線程執行的訓練函數，負責處理一部分訓練資料並更新模型參數
void train_worker(const vector<Sample>& data, int start, int end, double lr) { // data: 訓練資料集，start: 本線程處理的起始索引，end: 本線程處理的結束索引，lr: 學習率
    int num_layers = model.layers.size(); // 獲取模型的層數
    vector<vector<double>> layer_outputs(num_layers); // 用於保存每層的輸出，大小為 num_layers，每層的輸出大小根據該層的偏置大小來確定
    vector<vector<double>> layer_raws(num_layers); // 用於保存每層的原始輸出（未經激活函數處理），大小同 layer_outputs

    // 初始化 layer_raws 的大小，使其與每層的輸出大小相匹配
    for(int i=0; i<num_layers; ++i) layer_raws[i].resize(model.layers[i].biases.size()); 

    // 遍歷本線程負責的資料範圍，對每個樣本進行前向傳播和反向傳播
    for (int i = start; i < end; ++i) {
        const auto& sample = data[i]; // 獲取當前樣本

        // 1. Forward
        // 前向傳播：從輸入層開始，逐層計算每層的輸出
        vector<double> current = sample.x; // 初始輸入為樣本的特徵向量
        for (int l = 0; l < num_layers; ++l) {
            layer_outputs[l] = current; // 保存當前層的輸出，供反向傳播使用
            vector<double> next(model.layers[l].biases.size()); // 下一層的輸出大小與當前層的偏置大小相同
            for (int j = 0; j < (int)model.layers[l].biases.size(); ++j) {
                double sum = model.layers[l].biases[j]; // 初始化 sum 為當前層的偏置
                for (int k = 0; k < (int)current.size(); ++k)
                    sum += model.layers[l].weights[j][k] * current[k]; // 計算加權和
                layer_raws[l][j] = sum; // 保存當前層的原始輸出，供反向傳播使用
                next[j] = (l == num_layers - 1) ? sigmoid(sum) : relu(sum); // 最後一層使用 sigmoid 激活函數，其他層使用 ReLU 激活函數
            }
            current = next; // 更新 current 為下一層的輸出，繼續前向傳播
        }

        // 2. Backward (Hogwild! - No locks)
        // 反向傳播：從輸出層開始，逐層計算每層的梯度並更新權重和偏置
        vector<double> delta(current.size()); // 初始化 delta 向量，大小與輸出層的輸出大小相同，用於保存每層的誤差項
        double s_loss = 0; // 用於計算當前樣本的損失，初始值為 0

        // 計算輸出層的誤差項和損失
        for (int j = 0; j < (int)current.size(); ++j) {
            double err = current[j] - sample.y[j]; // 計算當前輸出與目標輸出之間的誤差
            s_loss += 0.5 * err * err; // 計算當前樣本的損失，使用均方誤差損失函數
            delta[j] = err * d_sigmoid(current[j]); // 計算輸出層的誤差項，使用 sigmoid 的導數來調整誤差
        }
        total_loss.store(total_loss.load(memory_order_relaxed) + s_loss, memory_order_relaxed); // 將當前樣本的損失累加到 total_loss 中，使用 atomic 的 store 和 load 來確保線程安全

        // 從輸出層開始，逐層計算每層的梯度並更新權重和偏置
        for (int l = num_layers - 1; l >= 0; --l) {
            vector<double> next_delta(model.layers[l].weights[0].size(), 0.0); // 初始化下一層的 delta 向量，大小與當前層的輸入大小相同，初始值為 0

            // 更新當前層的權重和偏置，並計算下一層的 delta
            for (int j = 0; j < (int)model.layers[l].biases.size(); ++j) {
                double d = delta[j]; // 當前層的誤差項
                model.layers[l].biases[j] -= lr * d; // 更新當前層的偏置，使用學習率乘以誤差項來調整偏置

                // 更新當前層的權重，並計算下一層的 delta
                for (int k = 0; k < (int)model.layers[l].weights[j].size(); ++k) {
                    next_delta[k] += d * model.layers[l].weights[j][k] * (l > 0 ? d_relu(layer_raws[l-1][k]) : 1.0); // 計算下一層的 delta，使用 ReLU 的導數來調整誤差
                    model.layers[l].weights[j][k] -= lr * d * layer_outputs[l][k]; // 更新當前層的權重，使用學習率乘以誤差項和當前層的輸出來調整權重
                }
            }
            delta = next_delta; // 更新 delta 為下一層的 delta，繼續反向傳播到上一層
        }
    }
}

int main() {
    int data_size = 100000; // 10 萬筆資料
    int epochs = 50; // 50 個訓練週期
    double current_lr = 0.01; // 初始學習率
    double min_lr = 0.0001; // 最小學習率
    double lr_decay_factor = 0.5; // 學習率衰減因子
    int patience = 3; // 連續多少個 epoch 沒有改善就調整學習率
    int no_improvement_count = 0; // 沒有改善的 epoch 計數器
    double best_loss = 1e9; // 初始化最佳損失為一個很大的數字

    // --- Data Preparation ---
    vector<Sample> dataset; // 存放訓練資料
    mt19937 gen(42); // 固定隨機種子以確保可重現性
    uniform_real_distribution<double> dist(-1.0, 1.0); // 生成 -1 到 1 之間的隨機數
    for (int i = 0; i < data_size; ++i) { // 生成訓練資料
        vector<double> x(5), y(5); // 5 個輸入和 5 個輸出
        // 生成輸入特徵
        for(int j=0; j<5; ++j) { 
            x[j] = dist(gen);
            // 簡單的邏輯函數：如果前兩個特徵的和大於第三個特徵，則輸出 1，否則輸出 0
            y[j] = (x[0] + x[1] > x[2]) ? 1.0 : 0.0; 
        }
        dataset.push_back({x, y});
    }

    int num_threads = thread::hardware_concurrency(); // 使用系統的硬體併發能力來決定使用多少線程
    int chunk_size = data_size / num_threads; // 每個線程處理的資料量

    cout << "Training Started (5-25-50-25-5) | Threads: " << num_threads << endl;

    // --- Training Loop ---
    // 每個 epoch 都會打亂資料集以促進更好的收斂
    for (int e = 0; e < epochs; ++e) {
        total_loss = 0; // 重置總損失以計算當前 epoch 的平均損失
        vector<thread> workers; // 用於存放工作線程
        // 打亂資料集以確保每個 epoch 的訓練順序不同，這有助於模型更好地學習
        shuffle(dataset.begin(), dataset.end(), gen); 

        // 將資料分成多個 chunk，並為每個 chunk 啟動一個線程進行訓練
        for (int i = 0; i < num_threads; ++i) {
            int start = i * chunk_size;
            int end = (i == num_threads - 1 ? data_size : (i + 1) * chunk_size);
            workers.emplace_back(train_worker, ref(dataset), start, end, current_lr);
        }

        // 等待所有線程完成訓練
        for (auto& w : workers) w.join();

        double avg_loss = total_loss.load() / data_size; // 計算當前 epoch 的平均損失
        loss_history.push_back(avg_loss); // 保存損失歷史以便後續分析

        // --- Learning Rate Adjustment ---
        // 如果當前的平均損失比最佳損失改善了至少 0.0001，則更新最佳損失並重置沒有改善的計數器
        if (avg_loss < best_loss - 0.0001) {
            best_loss = avg_loss; // 更新最佳損失
            no_improvement_count = 0; // 重置沒有改善的計數器
        } else {
            no_improvement_count++; // 如果沒有改善，則增加沒有改善的計數器
        }

        cout << "Epoch " << setw(2) << e + 1 << " | Loss: " << fixed << setprecision(6) << avg_loss 
             << " | LR: " << current_lr;

        // 如果連續多個 epoch 沒有改善，則調整學習率
        if (no_improvement_count >= patience) {
            current_lr = max(min_lr, current_lr * lr_decay_factor); // 調整學習率，但不低於最小學習率
            no_improvement_count = 0; // 重置沒有改善的計數器
            cout << " [LR Adjusted]";
        }
        cout << endl;
    }

    // --- Export to CSV (上一層的 data 資料夾) ---
    // 使用 C++17 的 filesystem 庫來處理資料夾和檔案的創建與寫入
    try {
        // 1. 自動建立上一層的 data 資料夾 (如果不存在)
        fs::path dir("../data");
        // 如果資料夾不存在，則創建它
        if (!fs::exists(dir)) {
            fs::create_directories(dir); // 創建資料夾
            cout << "\n[Info] Created directory: " << fs::absolute(dir) << endl;
        }

        // 2. 寫入檔案
        fs::path filePath = dir / "training_results.csv";
        ofstream file(filePath);
        
        // 如果檔案成功打開，則寫入 epoch 和 loss 的資料
        if (file.is_open()) {
            file << "Epoch,Loss\n";
            // 將 epoch 和對應的 loss 寫入 CSV 檔案中
            for (int i = 0; i < (int)loss_history.size(); ++i) {
                file << (i + 1) << "," << loss_history[i] << "\n"; // 寫入 epoch 和對應的 loss，epoch 從 1 開始計數，loss_history 中保存了每個 epoch 的平均損失值
            }
            file.close(); // 關閉檔案
            cout << "\n[Success] Training data saved to: " << fs::absolute(filePath) << endl;
        } else {
            cerr << "\n[Error] Failed to open file for writing." << endl;
        }
    } catch (const fs::filesystem_error& e) { // 捕捉並處理任何與檔案系統相關的錯誤
        cerr << "\n[FileSystem Error] " << e.what() << endl;
    }

    return 0;
}