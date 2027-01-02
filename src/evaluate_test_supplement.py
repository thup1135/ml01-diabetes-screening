"""Đánh giá bổ sung RF/DT. Chỉ chạy một lần sau khi đã khóa ở Train/Validation.

Chạy từ repo: python -m src.evaluate_test_supplement
Nếu có kết quả, chỉ đọc lại. Không được thay đổi mô hình HistGB hoặc bảng Test gốc.
"""
from pathlib import Path
import ast, hashlib, json, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
    recall_score, precision_score, confusion_matrix)
from src.data_split import load_data, load_split_indices, check_saved_indices, ROOT
from src.train_trees import SPACES
from src.evaluate import evaluate, bootstrap_ci
from data.download_data import fingerprint

OUT = ROOT / "reports" / "test_bo_sung_rf_dt"
SOURCE = ROOT / "reports" / "results_m3.csv"
SPLIT = ROOT / "data" / "split_indices_seed42.npz"
ORIGINAL = ROOT / "reports" / "final" / "so_sanh_test.csv"
EXPECTED = {"results_m3.csv": "22bda662cd2d0f3b43064a4235b2b9548905c348",
            "split_indices_seed42.npz": "4417a8470a49b88f7a30ea1ef0146e1f4a4ab616",
            "so_sanh_test.csv": "d840109340e62b445fc1ab0531983fa6946d060d"}
NAMES = ["RandomForest", "DecisionTree"]
def git_blob(path):
    b = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()

def main():
    report = OUT / "ket_qua.csv"
    guard = OUT / "bat_dau_test.json"
    if report.exists():
        print(pd.read_csv(report).to_string(index=False))
        return
    if guard.exists():
        raise RuntimeError("Đã bắt đầu đánh giá; kiểm tra nhật ký, không tự chạy lại Test.")
    for f in (SOURCE, SPLIT, ORIGINAL):
        assert git_blob(f) == EXPECTED[f.name], f"Khác bản gốc: {f}"
    df = load_data(download=False)
    assert check_saved_indices(df)
    idx = load_split_indices()
    X, y = df.drop(columns="Diabetes_binary"), df.Diabetes_binary
    va, tr = idx["val"], idx["train"]
    Xtr, ytr = X.iloc[tr], y.iloc[tr]
    Xva, yva = X.iloc[va], y.iloc[va]
    saved = pd.read_csv(SOURCE).set_index("model")
    models, locks = {}, []
    # Giai đoạn 1: chỉ fit Train; đối chiếu cấu hình và ngưỡng đã lưu từ Validation.
    for name in NAMES:
        row = saved.loc[name]
        params = ast.literal_eval(row.params)
        model = clone(SPACES[name][0]).set_params(**params)
        if name == "RandomForest":
            model.set_params(n_jobs=2)
        start = time.monotonic()
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xva)[:, 1]
        m = evaluate(yva, prob)
        thr = float(row.Threshold)
        # Giữ nguyên ngưỡng lịch sử; sai số máy rất nhỏ cho phép đối chiếu float.
        for key in ["PR_AUC", "ROC_AUC", "Brier", "Threshold"]:
            assert np.isclose(m[key], float(row[key]), atol=1e-10, rtol=0), (name,key,m[key],row[key])
        pred = prob >= thr
        rec, prec = recall_score(yva, pred), precision_score(yva, pred)
        assert rec >= .8 and abs(rec - row.Actual_Recall) < .0002, (name,rec)
        assert abs(prec - row["Precision_at_Recall_0.80"]) < .0002, (name,prec)
        locks.append({"model":name, "params":params, "full_params":model.get_params(),
                      "threshold":thr,"validation_AP":m["PR_AUC"],"validation_recall":rec,
                      "validation_precision":prec,"fit_validation_seconds":time.monotonic()-start})
        models[name] = model
        print("Đã khóa", name, "Validation:", m, "ngưỡng gốc:", thr, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # Ghi khóa và dấu bắt đầu trước khi dự đoán Test, không chọn lại mô hình.
    lock = {"time_utc":datetime.now(timezone.utc).isoformat(),"seed":42,
            "data_sha256":fingerprint(df),"source_git_blob_sha1":EXPECTED,
            "sklearn_version":sklearn.__version__,
            "n_train":len(tr),"n_val":len(va),"n_test":len(idx["test"]),
            "final_model":"HistGradientBoosting","final_threshold":0.1361175167518457,
            "models":locks,"protocol":"Bổ sung hai mô hình đã lựa chọn từ Train/Validation trên đúng Test đã mở trước đây; không lựa chọn lại, không chỉnh tham số sau khi thấy Test."}
    (OUT/"khoa_train_validation.json").write_text(json.dumps(lock,ensure_ascii=False,indent=2))
    guard.write_text(json.dumps({"started_utc":datetime.now(timezone.utc).isoformat(),"models":NAMES}))
    # Giai đoạn 2: dự đoán Test đúng một lượt cho mỗi mô hình; CI tính từ dự đoán đã có.
    te = idx["test"]
    Xte, yte = X.iloc[te], y.iloc[te].to_numpy()
    scores, probs = [], {}
    for entry in locks:
        name, thr = entry["model"], entry["threshold"]
        p = models[name].predict_proba(Xte)[:, 1]
        pred = p >= thr
        tn, fp, fn, tp = confusion_matrix(yte,pred,labels=[0,1]).ravel()
        probs[name] = p
        lo, hi = bootstrap_ci(yte,p, n=200)
        scores.append({"mo_hinh":name,"PR_AUC":average_precision_score(yte,p),
            "ROC_AUC":roc_auc_score(yte,p),"Brier":brier_score_loss(yte,p),
            "Recall":recall_score(yte,pred),"Precision":precision_score(yte,pred),
            "nguong_validation":thr,"PR_AUC_low":lo,"PR_AUC_high":hi,
            "TP":tp,"FP":fp,"FN":fn,"TN":tn,"luot_xet_nghiem_moi_ca":(tp+fp)/tp,
            "n_test":len(yte),"thoi_diem_utc":datetime.now(timezone.utc).isoformat()})
    np.savez_compressed(OUT/"predictions.npz",y=yte,indices=te,**probs)
    table=pd.DataFrame(scores)
    table.to_csv(report,index=False)
    assert git_blob(ORIGINAL)==EXPECTED[ORIGINAL.name]
    print(table.to_string(index=False),flush=True)
if __name__=="__main__":
    main()
