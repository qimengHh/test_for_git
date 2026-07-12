import torch
import torch.nn as nn
import numpy as np
import scipy.io
import shap

# =========================================================================
# 1. 重新定义模型结构 (必须与训练时完全一致)
# =========================================================================
class LSTMTimeSeries(nn.Module):
    def __init__(self, num_features, hidden_dim, num_layers, dropout_rate):
        super().__init__()
        actual_dropout = dropout_rate if num_layers > 1 else 0
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=actual_dropout,
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.output_fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_step_out = out[:, -1, :]
        last_step_out = self.dropout(last_step_out)
        prediction = self.output_fc(last_step_out)
        return prediction

# =========================================================================
# 2. 配置路径和参数
# =========================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 【请修改这里】指定你要分析的模型文件路径
MODEL_PATH = "D:/C/PythonApplication1/LSTM_BestModel/fixForce/Fold1_TestFUDS_LSTM_W128_H128.pth"
DATA_PATH = "training_data_fixForce.mat"

# 传感器名称列表 (根据你的实际物理意义修改)
FEATURE_NAMES = ["Current", "Pressure", "Voltage", "Temperature"]

# =========================================================================
# 3. 辅助函数：构建背景数据 (Background Data)
# =========================================================================
def create_windows_for_shap(x_data_list, window_size):
    x_windows = []
    for current_x_sensors in x_data_list:
        current_x_sensors = current_x_sensors.T
        num_samples = current_x_sensors.shape[0]
        if num_samples > window_size:
            for j in range(num_samples - window_size):
                x_win = current_x_sensors[j : j + window_size, :]
                x_windows.append(x_win)
    return np.array(x_windows)

# =========================================================================
# 4. 主分析流程
# =========================================================================
def main():
    print("1. 加载模型与配置...")
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    config = checkpoint["config"]
    win_size = config["WINDOW_SIZE"]

    model = LSTMTimeSeries(
        num_features=4,
        hidden_dim=config["HIDDEN_DIM"],
        num_layers=config["NUM_LSTM_LAYERS"],
        dropout_rate=config["DROPOUT_RATE"],
    ).to(DEVICE)
    
    state_dict = checkpoint["model_state_dict"]
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            new_key = k.replace("_orig_mod.", "")
            new_state_dict[new_key] = v
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict)
    model.eval()
    
    mu_X = checkpoint["norm_params"]["mu_X"]  
    sig_X = checkpoint["norm_params"]["sig_X"]
    mu_Y = checkpoint["norm_params"]["mu_Y"]
    sig_Y = checkpoint["norm_params"]["sig_Y"]

    print("2. 加载原始数据并严格划分训练集与测试集...")
    data = scipy.io.loadmat(DATA_PATH)
    X_data_raw = [arr.squeeze() for arr in data["X_data"].ravel()]
    
    limit = len(X_data_raw)
    def get_indices(start, end, limit):
        idx = np.arange(start, end)
        return idx[idx < limit]

    CC_IDX = np.concatenate([get_indices(0, 4, limit), get_indices(34, 36, limit), get_indices(66, 68, limit)])
    DST_IDX = np.concatenate([get_indices(4, 14, limit), get_indices(36, 46, limit), get_indices(68, 78, limit)])
    NEDC_IDX = np.concatenate([get_indices(14, 24, limit), get_indices(46, 56, limit), get_indices(78, 88, limit)])
    FUDS_IDX = np.concatenate([get_indices(24, 34, limit), get_indices(56, 66, limit), get_indices(88, 98, limit)])

    train_idx = np.concatenate([CC_IDX, NEDC_IDX, DST_IDX])
    test_idx = FUDS_IDX
    
    train_trips = [X_data_raw[i] for i in train_idx]
    test_trips = [X_data_raw[i] for i in test_idx]

    X_train_norm = [(x - mu_X) / sig_X for x in train_trips]
    X_test_norm = [(x - mu_X) / sig_X for x in test_trips]
    
    X_train_windows = create_windows_for_shap(X_train_norm, win_size)
    X_test_windows = create_windows_for_shap(X_test_norm, win_size)
    
    X_train_tensor = torch.tensor(X_train_windows, dtype=torch.float32, device=DEVICE)
    X_test_tensor = torch.tensor(X_test_windows, dtype=torch.float32, device=DEVICE)

    np.random.seed(42)
    bg_indices = np.random.choice(X_train_tensor.shape[0], 200, replace=False)
    background_tensor = X_train_tensor[bg_indices]

    num_test_samples = min(1500, X_test_tensor.shape[0]) 
    test_indices = np.random.choice(X_test_tensor.shape[0], num_test_samples, replace=False)
    test_tensor = X_test_tensor[test_indices]

    print("3. 初始化 SHAP GradientExplainer...")
    torch.backends.cudnn.enabled = False 
    explainer = shap.GradientExplainer(model, background_tensor) 
    
    print("4. 计算 SHAP 值...")
    shap_values = explainer.shap_values(test_tensor) 
    torch.backends.cudnn.enabled = True

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    print("5. 反归一化并准备导出 MATLAB 绘图数据...")
    shap_values_2d = shap_values.sum(axis=1)
    feature_values_2d = test_tensor.cpu().numpy().mean(axis=1)

    shap_values_2d = shap_values_2d * sig_Y
    feature_values_2d = feature_values_2d * sig_X.flatten() + mu_X.flatten()

    mean_abs_shap = np.abs(shap_values_2d).mean(axis=0)

    # 导出包含 Dependence Plot 所需的完整矩阵
    save_dict = {
        "shap_values": shap_values_2d.astype(float),
        "feature_values": feature_values_2d.astype(float),
        "mean_abs_shap": mean_abs_shap.astype(float),
        "feature_names": FEATURE_NAMES,
    }

    mat_filename = "shap_dependence_data.mat"
    scipy.io.savemat(mat_filename, save_dict)
    print(f"✅ SHAP 依赖图数据已成功导出至: '{mat_filename}'")

if __name__ == "__main__":
    main()