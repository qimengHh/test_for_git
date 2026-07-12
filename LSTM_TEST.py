import os
import torch
import torch.nn as nn
import numpy as np
import scipy.io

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
GLOBAL_SEED = 42

# 【请修改这里】指定模型路径和数据路径
MODEL_PATH = r"D:/C/PythonApplication1/LSTM_BestModel/fixForce/Fold3_TestDST_LSTM_W128_H128.pth"
DATA_PATH = r"test_modual.mat"

# 输出保存目录
SAVE_DIR = "lstm_output_results_mat"
os.makedirs(SAVE_DIR, exist_ok=True)

# 传感器名称列表 (根据你的实际物理意义修改)
FEATURE_NAMES = ["Current", "Pressure", "Voltage", "Temperature"]
NUM_FEATURES = len(FEATURE_NAMES)

# 必须与模型对应
TARGET_FOLD_NAME = "Fold3_TestDST"

# 选择输出哪部分：
# "test" -> 输出该 fold 的测试集（论文主结果通常用这个）
# "val"  -> 输出该 fold 的验证集
OUTPUT_SPLIT = "test"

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
def batch_predict(model, x_windows, batch_size=512):
    preds = []
    total = x_windows.shape[0]

    with torch.no_grad():
        for i in range(0, total, batch_size):
            batch = x_windows[i:i+batch_size]

            x_tensor = torch.tensor(batch, dtype=torch.float32, device=DEVICE)
            out = model(x_tensor).cpu().numpy()

            preds.append(out)

            # 🔥 关键：释放显存
            del x_tensor
            torch.cuda.empty_cache()

    return np.vstack(preds)

# =========================================================================
# 4. 原始 LSTM 的逐工况预测（非自回归）
# =========================================================================
def predict_single_trip_non_autoregressive(model, x_norm_trip, y_norm_trip, win_size, mu_Y, sig_Y):
    """
    对单个工况进行一步预测序列计算（非自回归）
    输入:
      x_norm_trip: shape (num_features, T)
      y_norm_trip: shape (T,)
    输出:
      pred_real: shape (T-win_size, 1)
      true_real: shape (T-win_size, 1)
      metrics: dict
      x_windows_norm: shape (T-win_size, win_size, num_features)
    """
    input_sensors_full = x_norm_trip.T            # (T, num_features)
    target_soc_full = y_norm_trip.reshape(-1, 1)  # (T, 1)
    total_len = input_sensors_full.shape[0]

    if total_len <= win_size:
        return None, None, None, None

    x_windows = []
    y_targets = []

    for t in range(win_size, total_len):
        x_win = input_sensors_full[t - win_size:t, :]   # (win_size, num_features)
        y_tar = target_soc_full[t, 0]                   # scalar
        x_windows.append(x_win)
        y_targets.append(y_tar)

    x_windows = np.array(x_windows)                     # (N, win_size, num_features)
    y_targets = np.array(y_targets).reshape(-1, 1)     # (N, 1)

    with torch.no_grad():
        x_tensor = torch.tensor(x_windows, dtype=torch.float32, device=DEVICE)
        preds_norm = batch_predict(model, x_windows, batch_size=512)     # (N, 1)

    pred_real = preds_norm * sig_Y + mu_Y
    true_real = y_targets * sig_Y + mu_Y

    rmse = np.sqrt(np.mean((pred_real - true_real) ** 2))
    max_error = np.max(np.abs(pred_real - true_real))

    metrics = {
        "rmse": float(rmse),
        "max_error": float(max_error)
    }

    return pred_real, true_real, metrics, x_windows

# =========================================================================
# 5. 主流程
# =========================================================================
def main():
    set_seed(GLOBAL_SEED)

    print("1. 加载模型与配置...")
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    config = checkpoint["config"]
    win_size = config["WINDOW_SIZE"]
    fold_name_in_ckpt = checkpoint.get("fold_name", "UnknownFold")

    print(f"   模型记录 fold_name: {fold_name_in_ckpt}")
    print(f"   当前指定 fold_name: {TARGET_FOLD_NAME}")
    print(f"   输出数据集划分: {OUTPUT_SPLIT}")

    model = LSTMTimeSeries(
        num_features=NUM_FEATURES,
        hidden_dim=config["HIDDEN_DIM"],
        num_layers=config["NUM_LSTM_LAYERS"],
        dropout_rate=config["DROPOUT_RATE"],
    ).to(DEVICE)

    state_dict = fix_state_dict_keys(checkpoint["model_state_dict"])
    model.load_state_dict(state_dict)
    model.eval()

    mu_X = checkpoint["norm_params"]["mu_X"]
    sig_X = checkpoint["norm_params"]["sig_X"]
    mu_Y = checkpoint["norm_params"]["mu_Y"]
    sig_Y = checkpoint["norm_params"]["sig_Y"]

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

    print("3. 构建工况划分...")
    train_pool = target_fold["train_pool"]
    test_idx = target_fold["test_idx"]
    real_train_idx, real_val_idx = split_train_val_indices(
        train_pool, seed=GLOBAL_SEED, train_ratio=0.8
    )

    print(f"   Train count: {len(real_train_idx)}")
    print(f"   Val count  : {len(real_val_idx)}")
    print(f"   Test count : {len(test_idx)}")

    if OUTPUT_SPLIT.lower() == "test":
        selected_idx = test_idx
        split_name = "TEST"
    elif OUTPUT_SPLIT.lower() == "val":
        selected_idx = real_val_idx
        split_name = "VAL"
    else:
        raise ValueError("OUTPUT_SPLIT 只能是 'test' 或 'val'")

    X_sel_raw = [X_data_raw[i] for i in selected_idx]
    Y_sel_raw = [Y_data_raw[i] for i in selected_idx]

    X_sel_norm, Y_sel_norm = normalize_trips(X_sel_raw, Y_sel_raw, mu_X, sig_X, mu_Y, sig_Y)

    print(f"4. 对 {split_name} 集每个工况进行模型输出计算，并保存 .mat 文件...")

    all_rmse = []
    all_maxe = []

    for local_i, global_trip_id in enumerate(selected_idx):
        x_raw_trip = X_sel_raw[local_i]     # (4, T)
        y_raw_trip = Y_sel_raw[local_i]     # (T,)
        x_norm_trip = X_sel_norm[local_i]   # (4, T)
        y_norm_trip = Y_sel_norm[local_i]   # (T,)

        pred_real, true_real, metrics, x_windows_norm = predict_single_trip_non_autoregressive(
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
            f"{TARGET_FOLD_NAME}_{split_name}_TripID{int(global_trip_id)}_"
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
            "split_name": np.array([split_name], dtype=object),
            "window_size": np.array([[int(config["WINDOW_SIZE"])]], dtype=np.int32),
            "hidden_dim": np.array([[int(config["HIDDEN_DIM"])]], dtype=np.int32),
            "num_layers": np.array([[int(config["NUM_LSTM_LAYERS"])]], dtype=np.int32),
            "dropout_rate": np.array([[float(config["DROPOUT_RATE"])]], dtype=np.float64),

            # 原始输入数据
            "x_input_raw": x_raw_trip.astype(np.float64),
            "y_input_raw": y_raw_trip.reshape(-1, 1).astype(np.float64),

            # 归一化后输入数据
            "x_input_norm": x_norm_trip.astype(np.float64),
            "y_input_norm": y_norm_trip.reshape(-1, 1).astype(np.float64),

            # 实际送入模型的所有窗口输入
            "x_windows_norm": x_windows_norm.astype(np.float64),

            # 特征名
            "feature_names": np.array(FEATURE_NAMES, dtype=object),

            # 归一化参数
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

    if len(all_rmse) > 0:
        summary_path = os.path.join(SAVE_DIR, f"{TARGET_FOLD_NAME}_{split_name}_summary.mat")
        scipy.io.savemat(summary_path, {
            "rmse_mean": np.array([[np.mean(all_rmse)]], dtype=np.float64),
            "rmse_std": np.array([[np.std(all_rmse)]], dtype=np.float64),
            "maxe_mean": np.array([[np.mean(all_maxe)]], dtype=np.float64),
            "maxe_max": np.array([[np.max(all_maxe)]], dtype=np.float64),
            "num_trips": np.array([[len(all_rmse)]], dtype=np.int32),
            "fold_name": np.array([TARGET_FOLD_NAME], dtype=object),
            "split_name": np.array([split_name], dtype=object),
            "window_size": np.array([[int(config["WINDOW_SIZE"])]], dtype=np.int32),
            "hidden_dim": np.array([[int(config["HIDDEN_DIM"])]], dtype=np.int32),
            "num_layers": np.array([[int(config["NUM_LSTM_LAYERS"])]], dtype=np.int32),
            "dropout_rate": np.array([[float(config["DROPOUT_RATE"])]], dtype=np.float64),
        })

        print(f"\n5. 汇总结果已保存: {summary_path}")
        print(f"   Mean RMSE = {np.mean(all_rmse):.6f}")
        print(f"   Std RMSE  = {np.std(all_rmse):.6f}")
        print(f"   Mean MaxE = {np.mean(all_maxe):.6f}")
        print(f"   Max  MaxE = {np.max(all_maxe):.6f}")
    else:
        print("\n5. 没有可保存的结果。")

if __name__ == "__main__":
    main()