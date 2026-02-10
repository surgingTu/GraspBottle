import numpy as np
import zipfile

def show_npz_structure(npz_path: str, max_preview: int = 5):
    print(f"NPZ: {npz_path}\n")

    # 1) 先用 zipfile 看“内部条目”（不会触发 numpy 解码大数组）
    try:
        with zipfile.ZipFile(npz_path) as zf:
            names = zf.namelist()
        print(f"[zip entries] {len(names)} items")
        for n in names[: min(50, len(names))]:
            print(" -", n)
        if len(names) > 50:
            print(" - ...")
        print()
    except Exception as e:
        print("[zip entries] failed:", repr(e), "\n")

    # 2) 再用 numpy 看“key -> ndarray”结构（并打印 dtype/shape）
    z = np.load(npz_path, allow_pickle=True)
    print(f"[np.load keys] {len(z.files)} keys")
    for k in z.files:
        try:
            arr = z[k]  # 这里会按需加载该 key
            print(f"- {k}: dtype={arr.dtype}, shape={arr.shape}")
            # 小预览（避免打印巨量内容）
            if max_preview > 0 and hasattr(arr, "size") and arr.size > 0:
                flat = arr.reshape(-1)
                preview = flat[:max_preview]
                print("  preview:", preview)
        except Exception as e:
            print(f"- {k}: <failed to load> {repr(e)}")

    z.close()

def extract_joint_positions(npz_path: str, out_npy_path: str, preview_rows: int = 5):
    """
    从 npz 里提取 joint_positions 并保存为单独的 .npy，然后打印结构与少量预览。
    """
    z = np.load(npz_path, allow_pickle=True)
    try:
        if "joint_positions" not in z.files:
            raise KeyError(f"'joint_positions' not found in {npz_path}. keys={z.files}")

        joint_positions = z["joint_positions"]
        np.save(out_npy_path, joint_positions)

        print(f"Extracted: {npz_path}")
        print(f"  -> saved: {out_npy_path}")
        print(f"  dtype={joint_positions.dtype}, shape={joint_positions.shape}")

        if preview_rows > 0 and getattr(joint_positions, "size", 0) > 0:
            # 尽量按“行”预览；如果是一维则按前 N 个元素预览
            if joint_positions.ndim >= 2:
                print(f"  preview (first {preview_rows} rows):")
                print(joint_positions[:preview_rows])
            else:
                print(f"  preview (first {preview_rows}):", joint_positions[:preview_rows])
        print()
    finally:
        z.close()

if __name__ == "__main__":
    base_dir = "/home/surgingtu/Grasp_Bottle/pick_the_bottle"

    npz1 = f"{base_dir}/data_0001.npz"
    npz2 = f"{base_dir}/data_0002.npz"

    out1 = f"{base_dir}/joint_positions_data_0001.npy"
    out2 = f"{base_dir}/joint_positions_data_0002.npy"

    # 如需先看整体结构，取消注释
    # show_npz_structure(npz1)
    # show_npz_structure(npz2)

    extract_joint_positions(npz1, out1, preview_rows=5)
    extract_joint_positions(npz2, out2, preview_rows=5)