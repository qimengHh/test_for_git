import os
import torch
import torch.nn as nn
import numpy as np
import scipy.io
# 仅仅作为测试使用
# =========================================================================
# 1. 模型定义（必须与训练时一致）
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
# 2. 配置
# =========================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GLOBAL_SEED = 42

# =========================
# 请改成你的实际路径
# =========================
# MODEL_PATH = r"D:/C/PythonApplication1/ARLSTM_BestModel/Fold3_TestDST_LSTM_W128_H32.pth"
MODEL_PATH = r"D:/C/PythonApplication2/informer/informer/LSTM_W128_H128_L1.pth"
DATA_PATH = r"test_modual.mat"

SAVE_DIR = "val_prediction_results_mat"
os.makedirs(SAVE_DIR, exist_ok=True)

# 与训练时保持一致：4个传感器 + 1个历史SOC
FEATURE_NAMES = ["Current", "Pressure", "Voltage", "Temperature", "Historical_SOC"]
NUM_FEATURES = len(FEATURE_NAMES)

# 必须与加载的模型对应
TARGET_FOLD_NAME = "Fold3_TestDST"

# =========================================================================
# 3. 工具函数
# =========================================================================
def set_seed(seed=GLOBAL_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def fix_state_dict_keys(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            new_key = k.replace("_orig_mod.", "")
            new_state_dict[new_key] = v
        else:
            new_state_dict[k] = v
    return new_state_dict

def get_indices(start, end, limit):
    idx = np.arange(start, end)
    return idx[idx < limit]

def build_condition_indices(limit):
    CC_IDX = np.concatenate([
        get_indices(0, 4, limit),
        get_indices(34, 36, limit),
        get_indices(66, 68, limit)
    ])
    DST_IDX = np.concatenate([
        get_indices(4, 14, limit),
        get_indices(36, 46, limit),
        get_indices(68, 78, limit)
    ])
    NEDC_IDX = np.concatenate([
        get_indices(14, 24, limit),
        get_indices(46, 56, limit),
        get_indices(78, 88, limit)
    ])
    FUDS_IDX = np.concatenate([
        get_indices(24, 34, limit),
        get_indices(56, 66, limit),
        get_indices(88, 98, limit)
    ])
    return CC_IDX, DST_IDX, NEDC_IDX, FUDS_IDX

def build_folds_config(limit):
    CC_IDX, DST_IDX, NEDC_IDX, FUDS_IDX = build_condition_indices(limit)
    folds_config = [
        {
            "name": "Fold1_TestFUDS",
            "train_pool": np.concatenate([CC_IDX, DST_IDX, NEDC_IDX]),
            "test_idx": FUDS_IDX
        },
        {
            "name": "Fold2_TestNEDC",
            "train_pool": np.concatenate([CC_IDX, DST_IDX, FUDS_IDX]),
            "test_idx": NEDC_IDX
        },
        {
            "name": "Fold3_TestDST",
            "train_pool": np.concatenate([CC_IDX, NEDC_IDX, FUDS_IDX]),
            "test_idx": DST_IDX
        }
    ]
    return folds_config

def split_train_val_indices(train_pool, seed=GLOBAL_SEED, train_ratio=0.8):
    rng = np.random.RandomState(seed)
    shuffled = train_pool.copy()
    rng.shuffle(shuffled)

    split_point = int(len(shuffled) * train_ratio)
    real_train_idx = shuffled[:split_point]
    real_val_idx = shuffled[split_point:]
    return real_train_idx, real_val_idx

def normalize_trips(X_raw_list, Y_raw_list, mu_X, sig_X, mu_Y, sig_Y):
    X_norm = [(x - mu_X) / sig_X for x in X_raw_list]
    Y_norm = [(y - mu_Y) / sig_Y for y in Y_raw_list]
    return X_norm, Y_norm

# =========================================================================
# 4. 自回归预测
# =========================================================================
def predict_single_trip_autoregressive(
    model,
    x_norm_trip,
    y_norm_trip,
    win_size,
    mu_Y,
    sig_Y
):
    """
    对单个 trip 做自回归滚动预测
    返回：
      preds_real, true_real, metrics, initial_window_norm
    """
    input_sensors_full = x_norm_trip.T           # (T, num_sensors)
    target_soc_full = y_norm_trip.reshape(-1, 1) # (T, 1)
    total_len = input_sensors_full.shape[0]

    if total_len <= win_size:
        return None, None, None, None

    # 初始窗口：真实传感器 + 真实历史SOC
    # current_window_data = np.concatenate(
    #     (input_sensors_full[0:win_size], target_soc_full[0:win_size]),
    #     axis=1
    # )  # (win_size, num_features)
    # 用常数 100 初始化历史 SOC（注意先归一化）
    init_soc_real = 100
    init_soc_norm = (init_soc_real - mu_Y) / sig_Y

    init_soc_column = np.full((win_size, 1), init_soc_norm, dtype=np.float64)

    current_window_data = np.concatenate(
        (input_sensors_full[0:win_size], init_soc_column),
        axis=1
    )

    initial_window_norm = current_window_data.copy()
    preds_soc_norm = []

    with torch.no_grad():
        for t in range(win_size, total_len):
            inp = torch.tensor(
                current_window_data,
                dtype=torch.float32
            ).unsqueeze(0).to(DEVICE)  # (1, win_size, num_features)

            pred_val = model(inp).item()
            preds_soc_norm.append(pred_val)

            next_sensors = input_sensors_full[t]
            new_row = np.concatenate((next_sensors, [pred_val]))
            current_window_data = np.vstack((current_window_data[1:], new_row))

    preds_soc_norm = np.array(preds_soc_norm).reshape(-1, 1)
    target_soc_norm = target_soc_full[win_size:]

    preds_real = preds_soc_norm * sig_Y + mu_Y
    target_real = target_soc_norm * sig_Y + mu_Y

    rmse = np.sqrt(np.mean((preds_real - target_real) ** 2))
    max_error = np.max(np.abs(preds_real - target_real))

    metrics = {
        "rmse": float(rmse),
        "max_error": float(max_error)
    }

    return preds_real, target_real, metrics, initial_window_norm

# =========================================================================
# 5. 主流程
# =========================================================================
def main():
    set_seed(GLOBAL_SEED)

    print("1. 加载模型...")
    # checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    # config = checkpoint["config"]
    # # config = checkpoint['config']
    # fold_name_in_ckpt = checkpoint.get("fold_name", "UnknownFold")
    # 加载模型（仅权重）
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

    # ===================== 手动填写正确配置（根据模型名 LSTM_W128_H128_L1）=====================
    config = {
        "WINDOW_SIZE": 128,      # 窗口大小 W128
        "HIDDEN_DIM": 64,       # 隐藏层维度 H128
        "NUM_LSTM_LAYERS": 2,    # LSTM层数 L1
        "DROPOUT_RATE": 0.0,     # 单层LSTM dropout必须为0
    }

    # 归一化参数（必须和训练一致，这里给通用默认，若不对你再告诉我）
    norm_params = {
        "mu_X": np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        "sig_X": np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        "mu_Y": 50.0,
        "sig_Y": 25.0,
    }

    fold_name_in_ckpt = "Fold3_TestDST"
    # ==========================================================================================

    print(f"   模型记录 fold_name: {fold_name_in_ckpt}")
    print(f"   当前指定 fold_name: {TARGET_FOLD_NAME}")

    win_size = config["WINDOW_SIZE"]

    model = LSTMTimeSeries(
        num_features=NUM_FEATURES,
        hidden_dim=config["HIDDEN_DIM"],
        num_layers=config["NUM_LSTM_LAYERS"],
        dropout_rate=config["DROPOUT_RATE"],
    ).to(DEVICE)

    state_dict = fix_state_dict_keys(checkpoint["model_state_dict"])
    model.load_state_dict(state_dict)
    model.eval()

    norm_params = checkpoint["norm_params"]
    mu_X = norm_params["mu_X"]
    sig_X = norm_params["sig_X"]
    mu_Y = norm_params["mu_Y"]
    sig_Y = norm_params["sig_Y"]

    print("2. 加载原始数据...")
    data = scipy.io.loadmat(DATA_PATH)
    X_data_raw = [arr.squeeze() for arr in data["X_data"].ravel()]
    Y_data_raw = [arr.squeeze() for arr in data["Y_data"].ravel()]

    limit = len(X_data_raw)
    folds_config = build_folds_config(limit)

    target_fold = None
    for fold in folds_config:
        if fold["name"] == TARGET_FOLD_NAME:
            target_fold = fold
            break

    if target_fold is None:
        raise ValueError(f"未找到 TARGET_FOLD_NAME={TARGET_FOLD_NAME} 对应的 fold 配置。")

    print(f"3. 构建 {TARGET_FOLD_NAME} 的训练/验证/测试划分...")
    train_pool = target_fold["train_pool"]
    real_train_idx, real_val_idx = split_train_val_indices(train_pool, seed=GLOBAL_SEED, train_ratio=0.8)

    print(f"   Train count: {len(real_train_idx)}")
    print(f"   Val count  : {len(real_val_idx)}")
    print(f"   Test count : {len(target_fold['test_idx'])}")

    # 验证集原始数据
    X_val_raw = [X_data_raw[i] for i in real_val_idx]
    Y_val_raw = [Y_data_raw[i] for i in real_val_idx]

    # 验证集归一化
    X_val_norm, Y_val_norm = normalize_trips(X_val_raw, Y_val_raw, mu_X, sig_X, mu_Y, sig_Y)

    print("4. 对验证集每个工况做自回归SOC预测，并保存 .mat 文件...")

    all_rmse = []
    all_maxe = []

    test_idx = target_fold["test_idx"]

    X_test_raw = [X_data_raw[i] for i in test_idx]
    Y_test_raw = [Y_data_raw[i] for i in test_idx]

    X_test_norm, Y_test_norm = normalize_trips(
        X_test_raw, Y_test_raw, mu_X, sig_X, mu_Y, sig_Y
    )

    for local_i, global_trip_id in enumerate(test_idx):
        x_raw_trip = X_test_raw[local_i]
        y_raw_trip = Y_test_raw[local_i]
        x_norm_trip = X_test_norm[local_i]
        y_norm_trip = Y_test_norm[local_i]
    # for local_i, global_trip_id in enumerate(real_val_idx):
    #     x_raw_trip = X_val_raw[local_i]    # (num_sensors, T)
    #     y_raw_trip = Y_val_raw[local_i]    # (T,)
    #     x_norm_trip = X_val_norm[local_i]  # (num_sensors, T)
    #     y_norm_trip = Y_val_norm[local_i]  # (T,)

        pred_real, true_real, metrics, initial_window_norm = predict_single_trip_autoregressive(
            model=model,
            x_norm_trip=x_norm_trip,
            y_norm_trip=y_norm_trip,
            win_size=win_size,
            mu_Y=mu_Y,
            sig_Y=sig_Y
        )

        if pred_real is None:
            print(f"   跳过 Trip ID {global_trip_id}: 序列长度 <= 窗口长度")
            continue

        save_name = (
            f"{TARGET_FOLD_NAME}_VAL_TripID{int(global_trip_id)}_"
            f"W{config['WINDOW_SIZE']}_H{config['HIDDEN_DIM']}_"
            f"L{config['NUM_LSTM_LAYERS']}.mat"
        )
        save_path = os.path.join(SAVE_DIR, save_name)

        scipy.io.savemat(save_path, {
            # 预测结果
            "pred": pred_real.astype(np.float64),
            "true": true_real.astype(np.float64),

            # 指标
            "rmse": np.array([[metrics["rmse"]]], dtype=np.float64),
            "max_error": np.array([[metrics["max_error"]]], dtype=np.float64),

            # 基本信息
            "trip_id": np.array([[int(global_trip_id)]], dtype=np.int32),
            "fold_name": np.array([TARGET_FOLD_NAME], dtype=object),
            "window_size": np.array([[int(config["WINDOW_SIZE"])]], dtype=np.int32),
            "hidden_dim": np.array([[int(config["HIDDEN_DIM"])]], dtype=np.int32),
            "num_layers": np.array([[int(config["NUM_LSTM_LAYERS"])]], dtype=np.int32),
            "dropout_rate": np.array([[float(config["DROPOUT_RATE"])]], dtype=np.float64),

            # 该工况输入数据：原始
            "x_input_raw": x_raw_trip.astype(np.float64),
            "y_input_raw": y_raw_trip.reshape(-1, 1).astype(np.float64),

            # 该工况输入数据：归一化后
            "x_input_norm": x_norm_trip.astype(np.float64),
            "y_input_norm": y_norm_trip.reshape(-1, 1).astype(np.float64),

            # 初始送入模型的 warm-up 窗口
            "initial_window_norm": initial_window_norm.astype(np.float64),

            # 特征名
            "feature_names": np.array(FEATURE_NAMES, dtype=object),

            # 归一化参数（便于后处理）
            "mu_X": np.array(mu_X, dtype=np.float64),
            "sig_X": np.array(sig_X, dtype=np.float64),
            "mu_Y": np.array([[mu_Y]], dtype=np.float64),
            "sig_Y": np.array([[sig_Y]], dtype=np.float64),
        })

        all_rmse.append(metrics["rmse"])
        all_maxe.append(metrics["max_error"])

        print(
            f"   Saved: {save_path} | "
            f"RMSE={metrics['rmse']:.6f}, MaxE={metrics['max_error']:.6f}"
        )

    # 保存验证集汇总
    if len(all_rmse) > 0:
        summary_path = os.path.join(SAVE_DIR, f"{TARGET_FOLD_NAME}_VAL_summary.mat")
        scipy.io.savemat(summary_path, {
            "val_rmse_mean": np.array([[np.mean(all_rmse)]], dtype=np.float64),
            "val_rmse_std": np.array([[np.std(all_rmse)]], dtype=np.float64),
            "val_maxe_mean": np.array([[np.mean(all_maxe)]], dtype=np.float64),
            "val_maxe_max": np.array([[np.max(all_maxe)]], dtype=np.float64),
            "num_val_trips": np.array([[len(all_rmse)]], dtype=np.int32),
            "fold_name": np.array([TARGET_FOLD_NAME], dtype=object),
            "window_size": np.array([[int(config["WINDOW_SIZE"])]], dtype=np.int32),
            "hidden_dim": np.array([[int(config["HIDDEN_DIM"])]], dtype=np.int32),
            "num_layers": np.array([[int(config["NUM_LSTM_LAYERS"])]], dtype=np.int32),
            "dropout_rate": np.array([[float(config["DROPOUT_RATE"])]], dtype=np.float64),
        })

        print(f"\n5. 验证集汇总结果已保存: {summary_path}")
        print(f"   Mean RMSE = {np.mean(all_rmse):.6f}")
        print(f"   Std RMSE  = {np.std(all_rmse):.6f}")
        print(f"   Mean MaxE = {np.mean(all_maxe):.6f}")
        print(f"   Max  MaxE = {np.max(all_maxe):.6f}")
    else:
        print("\n5. 没有可保存的验证集结果。")

if __name__ == "__main__":
    main()
