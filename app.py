# app.py
# Streamlit Tire Cross-Stacking Angle Optimizer
# - 타이어 규격 입력값 기반
# - 최적 크로스 적재 패턴/각도 탐색까지만 수행
# - 전체 컨테이너 투영, offset 탐색, hybrid fill 과정은 제외

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from shapely.geometry import Polygon as ShapelyPolygon


# ============================================================
# 1. Runtime Config
# ============================================================

@dataclass(frozen=True)
class TireConfig:
    sw: float = 205.0              # Section Width [mm]
    ar: float = 0.55               # Aspect Ratio, 55% -> 0.55
    rim_inch: float = 16.0         # Rim Diameter [inch]
    fit_tol_mm: float = 5.0
    max_collision_area: float = 600.0
    grid_step: float = 12.0
    theta_min: float = 12.0
    theta_max: float = 44.0
    theta_step: float = 2.0
    pitch_x_min: float = 360.0
    pitch_x_max: float = 740.0
    pitch_x_step: float = 20.0
    pitch_y_min: float = 180.0
    pitch_y_max: float = 520.0
    pitch_y_step: float = 10.0
    shift_ratio_min: float = -0.5
    shift_ratio_max: float = 0.5
    shift_ratio_step: float = 0.1
    use_parallel: bool = False

    @property
    def rim_mm(self) -> float:
        return self.rim_inch * 25.4

    @property
    def od(self) -> float:
        return self.rim_mm + 2 * self.sw * self.ar

    @property
    def r_out(self) -> float:
        return self.od / 2

    @property
    def r_in(self) -> float:
        return self.rim_mm / 2

    @property
    def rect_l(self) -> float:
        return self.od

    @property
    def rect_h(self) -> float:
        return self.sw

    @property
    def flat_area_per_tire(self) -> float:
        return self.od * self.sw

    @property
    def flat_density(self) -> float:
        return 1 / self.flat_area_per_tire


def make_cfg_from_inputs() -> TireConfig:
    st.sidebar.header("1) 타이어 규격")
    sw = st.sidebar.number_input("단면폭 SW [mm]", min_value=100.0, max_value=500.0, value=205.0, step=5.0)
    ar_percent = st.sidebar.number_input("편평비 AR [%]", min_value=20.0, max_value=100.0, value=55.0, step=1.0)
    rim_inch = st.sidebar.number_input("림 직경 [inch]", min_value=8.0, max_value=30.0, value=16.0, step=1.0)

    st.sidebar.header("2) 끼임/충돌 판정")
    fit_tol_mm = st.sidebar.number_input("끼임 허용 여유 FIT_TOL_MM [mm]", min_value=0.0, max_value=50.0, value=5.0, step=1.0)
    max_collision_area = st.sidebar.number_input("최대 충돌 허용 면적 [mm²]", min_value=0.0, max_value=5000.0, value=600.0, step=100.0)
    grid_step = st.sidebar.number_input("검사 격자 간격 GRID_STEP [mm]", min_value=4.0, max_value=40.0, value=12.0, step=2.0)

    st.sidebar.header("3) 탐색 범위")
    theta_min, theta_max = st.sidebar.slider("각도 탐색 범위 [deg]", 0, 75, (12, 44), step=1)
    theta_step = st.sidebar.selectbox("각도 탐색 간격 [deg]", [1.0, 2.0, 3.0, 5.0], index=1)
    pitch_x_min = st.sidebar.number_input("pitch_x 최소 [mm]", min_value=100.0, max_value=1500.0, value=360.0, step=20.0)
    pitch_x_max = st.sidebar.number_input("pitch_x 최대 [mm]", min_value=100.0, max_value=1500.0, value=740.0, step=20.0)
    pitch_x_step = st.sidebar.selectbox("pitch_x 간격 [mm]", [10.0, 20.0, 40.0, 60.0], index=1)
    pitch_y_min = st.sidebar.number_input("pitch_y 최소 [mm]", min_value=50.0, max_value=1000.0, value=180.0, step=10.0)
    pitch_y_max = st.sidebar.number_input("pitch_y 최대 [mm]", min_value=50.0, max_value=1000.0, value=520.0, step=10.0)
    pitch_y_step = st.sidebar.selectbox("pitch_y 간격 [mm]", [5.0, 10.0, 20.0, 40.0], index=1)
    use_parallel = st.sidebar.checkbox("병렬 탐색 사용", value=False, help="Streamlit Cloud에서는 False 권장")

    return TireConfig(
        sw=float(sw),
        ar=float(ar_percent) / 100.0,
        rim_inch=float(rim_inch),
        fit_tol_mm=float(fit_tol_mm),
        max_collision_area=float(max_collision_area),
        grid_step=float(grid_step),
        theta_min=float(theta_min),
        theta_max=float(theta_max),
        theta_step=float(theta_step),
        pitch_x_min=float(pitch_x_min),
        pitch_x_max=float(pitch_x_max),
        pitch_x_step=float(pitch_x_step),
        pitch_y_min=float(pitch_y_min),
        pitch_y_max=float(pitch_y_max),
        pitch_y_step=float(pitch_y_step),
        use_parallel=bool(use_parallel),
    )


# ============================================================
# 2. Geometry
# ============================================================

def outer_chord(xp, cfg: TireConfig):
    val = np.maximum(cfg.r_out**2 - np.asarray(xp) ** 2, 0.0)
    return 2 * np.sqrt(val)


def inner_chord(xp, cfg: TireConfig):
    val = np.maximum(cfg.r_in**2 - np.asarray(xp) ** 2, 0.0)
    return 2 * np.sqrt(val)


def local_to_global(xp, yp, cx, cy, theta):
    x = cx + xp * np.cos(theta) - yp * np.sin(theta)
    y = cy + xp * np.sin(theta) + yp * np.cos(theta)
    return x, y


def global_to_local(x, y, cx, cy, theta):
    dx = x - cx
    dy = y - cy
    xp = dx * np.cos(theta) + dy * np.sin(theta)
    yp = -dx * np.sin(theta) + dy * np.cos(theta)
    return xp, yp


def rect_corners(tire, cfg: TireConfig):
    cx, cy, theta = tire
    pts = np.array([
        [-cfg.rect_l / 2, -cfg.rect_h / 2],
        [ cfg.rect_l / 2, -cfg.rect_h / 2],
        [ cfg.rect_l / 2,  cfg.rect_h / 2],
        [-cfg.rect_l / 2,  cfg.rect_h / 2],
    ])
    xg, yg = local_to_global(pts[:, 0], pts[:, 1], cx, cy, theta)
    return np.column_stack([xg, yg])


def tire_polygon(tire, cfg: TireConfig):
    p = ShapelyPolygon(rect_corners(tire, cfg))
    return p if p.is_valid else p.buffer(0)


def tire_values(X, Y, tire, cfg: TireConfig):
    cx, cy, theta = tire
    xp, yp = global_to_local(X, Y, cx, cy, theta)
    inside = (np.abs(xp) <= cfg.rect_l / 2) & (np.abs(yp) <= cfg.rect_h / 2)
    z = outer_chord(xp, cfg)
    w = inner_chord(xp, cfg)
    return inside, z, w


# ============================================================
# 3. Interlock Check
# ============================================================

def evaluate_outer_into_inner(outer_tire, inner_tire, cfg: TireConfig):
    p1 = tire_polygon(outer_tire, cfg)
    p2 = tire_polygon(inner_tire, cfg)
    inter = p1.intersection(p2)

    if inter.is_empty or inter.area <= cfg.max_collision_area:
        return {
            "overlap_area": 0.0,
            "allowed_area": 0.0,
            "collision_area": 0.0,
            "feasible": True,
            "has_interlock": False,
            "debug": None,
        }

    xmin, ymin, xmax, ymax = inter.bounds
    xs = np.arange(xmin, xmax + cfg.grid_step, cfg.grid_step)
    ys = np.arange(ymin, ymax + cfg.grid_step, cfg.grid_step)

    if len(xs) == 0 or len(ys) == 0:
        return {
            "overlap_area": 0.0,
            "allowed_area": 0.0,
            "collision_area": 0.0,
            "feasible": True,
            "has_interlock": False,
            "debug": None,
        }

    X, Y = np.meshgrid(xs, ys)
    inside_o, z_o, _ = tire_values(X, Y, outer_tire, cfg)
    inside_i, _, w_i = tire_values(X, Y, inner_tire, cfg)

    overlap = inside_o & inside_i
    fit = z_o <= (w_i + cfg.fit_tol_mm)
    allowed = overlap & fit
    collision = overlap & (~fit)
    cell_area = cfg.grid_step ** 2

    overlap_area = float(overlap.sum() * cell_area)
    allowed_area = float(allowed.sum() * cell_area)
    collision_area = float(collision.sum() * cell_area)

    return {
        "overlap_area": overlap_area,
        "allowed_area": allowed_area,
        "collision_area": collision_area,
        "feasible": collision_area <= cfg.max_collision_area,
        "has_interlock": allowed_area > cfg.max_collision_area,
        "debug": {"X": X, "Y": Y, "allowed": allowed, "collision": collision},
    }


def evaluate_pair_auto(t1, t2, cfg: TireConfig):
    inter_area = tire_polygon(t1, cfg).intersection(tire_polygon(t2, cfg)).area

    if inter_area <= cfg.max_collision_area:
        return {
            "kind": "free",
            "direction": None,
            "overlap_area": 0.0,
            "allowed_area": 0.0,
            "collision_area": 0.0,
            "feasible": True,
            "has_interlock": False,
            "debug": None,
        }

    r12 = evaluate_outer_into_inner(t1, t2, cfg)
    r21 = evaluate_outer_into_inner(t2, t1, cfg)
    candidates = [("t1_outer_into_t2_inner", r12), ("t2_outer_into_t1_inner", r21)]
    feasible_candidates = [c for c in candidates if c[1]["feasible"]]

    if feasible_candidates:
        direction, best = max(feasible_candidates, key=lambda c: (c[1]["allowed_area"], -c[1]["collision_area"]))
    else:
        direction, best = min(candidates, key=lambda c: c[1]["collision_area"])

    return {
        "kind": "interlock" if best["has_interlock"] else "overlap",
        "direction": direction,
        "overlap_area": best["overlap_area"],
        "allowed_area": best["allowed_area"],
        "collision_area": best["collision_area"],
        "feasible": best["feasible"],
        "has_interlock": best["has_interlock"],
        "debug": best["debug"],
    }


# ============================================================
# 4. Braid Pattern
# ============================================================

def braid_tire(row, col, theta_deg, pitch_x, pitch_y, row_shift):
    theta = math.radians(theta_deg)
    cx = col * pitch_x + pitch_x / 2
    cy = row * pitch_y + pitch_y / 2
    if row % 2 == 1:
        cx += row_shift
        th = -theta
    else:
        th = theta
    return (cx, cy, th)


def generate_patch(theta_deg, pitch_x, pitch_y, row_shift, row_min=-2, row_max=3, col_min=-3, col_max=4):
    tires, labels = [], []
    for r in range(row_min, row_max + 1):
        for c in range(col_min, col_max + 1):
            tires.append(braid_tire(r, c, theta_deg, pitch_x, pitch_y, row_shift))
            labels.append((r, c))
    return tires, labels


# ============================================================
# 5. Pattern Evaluation/Search
# ============================================================

def evaluate_pattern(theta_deg, pitch_x, pitch_y, row_shift, cfg: TireConfig, collect_debug=False):
    tires, labels = generate_patch(theta_deg, pitch_x, pitch_y, row_shift)
    central_keys = [(0, 0), (1, 0)]
    central_indices = [i for i, lab in enumerate(labels) if lab in central_keys]

    bad_area = 0.0
    allowed_area = 0.0
    interlock_count = 0
    overlap_count = 0
    central_interlocks = {idx: 0 for idx in central_indices}
    pair_logs = []

    for i in central_indices:
        for j in range(len(tires)):
            if i == j:
                continue
            rel = evaluate_pair_auto(tires[i], tires[j], cfg)
            if rel["kind"] == "free":
                continue
            overlap_count += 1
            allowed_area += rel["allowed_area"]
            if rel["feasible"]:
                interlock_count += 1
                central_interlocks[i] += 1
            else:
                bad_area += rel["collision_area"]
            if collect_debug:
                pair_logs.append({
                    "i": i,
                    "j": j,
                    "label_i": labels[i],
                    "label_j": labels[j],
                    "direction": rel["direction"],
                    "allowed_area": rel["allowed_area"],
                    "collision_area": rel["collision_area"],
                    "feasible": rel["feasible"],
                    "debug": rel["debug"],
                })

    central_ok = all(v >= 1 for v in central_interlocks.values())
    feasible = bad_area <= cfg.max_collision_area and central_ok
    cell_area = pitch_x * (2 * pitch_y)
    area_per_tire = cell_area / 2
    density = 1 / area_per_tire
    density_vs_flat = density / cfg.flat_density

    return {
        "theta": theta_deg,
        "pitch_x": pitch_x,
        "pitch_y": pitch_y,
        "row_shift": row_shift,
        "cell_area": cell_area,
        "area_per_tire": area_per_tire,
        "density_vs_flat": density_vs_flat,
        "bad_area": bad_area,
        "allowed_area": allowed_area,
        "interlock_count": interlock_count,
        "overlap_count": overlap_count,
        "central_ok": central_ok,
        "feasible": feasible,
        "tires": tires,
        "labels": labels,
        "central_keys": central_keys,
        "pair_logs": pair_logs,
    }


def find_min_pitch_y(theta, pitch_x, row_shift, cfg: TireConfig):
    for pitch_y in np.arange(cfg.pitch_y_min, cfg.pitch_y_max + cfg.pitch_y_step, cfg.pitch_y_step):
        res = evaluate_pattern(theta, pitch_x, pitch_y, row_shift, cfg, collect_debug=False)
        if res["feasible"]:
            return res
    return None


def search_one_theta(args):
    theta, cfg = args
    records = []
    best = None
    pitch_x_values = np.arange(cfg.pitch_x_min, cfg.pitch_x_max + cfg.pitch_x_step, cfg.pitch_x_step)

    for pitch_x in pitch_x_values:
        shift_values = np.arange(cfg.shift_ratio_min * pitch_x, (cfg.shift_ratio_max + 0.001) * pitch_x, cfg.shift_ratio_step * pitch_x)
        for row_shift in shift_values:
            res = find_min_pitch_y(theta, pitch_x, row_shift, cfg)
            if res is None:
                continue
            record = {
                "theta": res["theta"],
                "pitch_x": res["pitch_x"],
                "pitch_y": res["pitch_y"],
                "row_shift": res["row_shift"],
                "area_per_tire": res["area_per_tire"],
                "density_vs_flat": res["density_vs_flat"],
                "bad_area": res["bad_area"],
                "interlock_count": res["interlock_count"],
                "overlap_count": res["overlap_count"],
                "central_ok": res["central_ok"],
                "feasible": res["feasible"],
            }
            records.append(record)
            score = (res["density_vs_flat"], res["interlock_count"], -res["bad_area"])
            if best is None or score > best["score"]:
                best = {**res, "score": score}
    return theta, best, records


@st.cache_data(show_spinner=False)
def search_best_pattern_cached(cfg: TireConfig):
    theta_values = list(np.arange(cfg.theta_min, cfg.theta_max + cfg.theta_step, cfg.theta_step))
    all_records = []
    global_best = None

    if cfg.use_parallel and len(theta_values) > 1:
        max_workers = max(1, min(len(theta_values), (os.cpu_count() or 2) - 1))
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(search_one_theta, (theta, cfg)): theta for theta in theta_values}
            for future in as_completed(futures):
                _, best, records = future.result()
                all_records.extend(records)
                if best is not None and (global_best is None or best["score"] > global_best["score"]):
                    global_best = best
    else:
        for theta in theta_values:
            _, best, records = search_one_theta((theta, cfg))
            all_records.extend(records)
            if best is not None and (global_best is None or best["score"] > global_best["score"]):
                global_best = best

    return global_best, pd.DataFrame(all_records)


# ============================================================
# 6. Visualization
# ============================================================

def visualize_pattern(res, cfg: TireConfig):
    fig, ax = plt.subplots(figsize=(13, 7))
    central_keys = res["central_keys"]

    for tire, lab in zip(res["tires"], res["labels"]):
        is_central = lab in central_keys
        ax.add_patch(
            Polygon(
                rect_corners(tire, cfg),
                closed=True,
                facecolor="yellow" if is_central else "none",
                edgecolor="black",
                linewidth=2.0 if is_central else 1.0,
                alpha=0.85,
            )
        )
        if is_central:
            cx, cy, _ = tire
            ax.text(cx, cy, str(lab), ha="center", va="center", fontsize=10)

    labels_added = set()
    for log in res["pair_logs"]:
        dbg = log["debug"]
        if dbg is None:
            continue
        X, Y = dbg["X"], dbg["Y"]
        if dbg["allowed"].any():
            label = "allowed interlock" if "allowed" not in labels_added else None
            ax.scatter(X[dbg["allowed"]], Y[dbg["allowed"]], s=8, alpha=0.55, label=label)
            labels_added.add("allowed")
        if dbg["collision"].any():
            label = "collision" if "collision" not in labels_added else None
            ax.scatter(X[dbg["collision"]], Y[dbg["collision"]], s=10, alpha=0.75, label=label)
            labels_added.add("collision")

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_title(
        f"Selected Braid Pattern | theta={res['theta']}° | "
        f"pitch=({res['pitch_x']:.0f}, {res['pitch_y']:.0f}) | "
        f"shift={res['row_shift']:.1f} | density_vs_flat={res['density_vs_flat']:.3f}"
    )
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_xlim(-1000, 2200)
    ax.set_ylim(-350, 1100)
    if labels_added:
        ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


# ============================================================
# 7. Streamlit App
# ============================================================

def main():
    st.set_page_config(page_title="Tire Cross-Stacking Angle Optimizer", layout="wide")
    st.title("타이어 크로스 적재 최적 각도 탐색기")
    st.caption("타이어 규격을 입력하면, 전체 컨테이너 배치 전 단계인 최적 크로스 적재 패턴/각도까지만 탐색합니다.")

    cfg = make_cfg_from_inputs()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("외경 OD", f"{cfg.od:.1f} mm")
    col2.metric("단면폭 SW", f"{cfg.sw:.1f} mm")
    col3.metric("림 직경", f"{cfg.rim_mm:.1f} mm")
    col4.metric("평치 면적", f"{cfg.flat_area_per_tire:,.0f} mm²")

    with st.expander("계산식 확인", expanded=False):
        st.write(f"OD = Rim(mm) + 2 × SW × AR = {cfg.rim_mm:.1f} + 2 × {cfg.sw:.1f} × {cfg.ar:.2f} = {cfg.od:.1f} mm")
        st.write("현재 모델은 기존 코드와 동일하게 측면 투영 직사각형 기반으로, 원형 홀 끼임 가능성을 chord 비교로 판정합니다.")

    run = st.button("최적 각도 탐색 실행", type="primary")

    if run:
        with st.spinner("최적 각도와 pitch 조합을 탐색 중입니다."):
            best, records_df = search_best_pattern_cached(cfg)

        if best is None or records_df.empty:
            st.error("유효한 패턴을 찾지 못했습니다. FIT_TOL_MM, MAX_COLLISION_AREA, pitch 범위 또는 theta 범위를 완화해보세요.")
            return

        best_debug = evaluate_pattern(
            theta_deg=best["theta"],
            pitch_x=best["pitch_x"],
            pitch_y=best["pitch_y"],
            row_shift=best["row_shift"],
            cfg=cfg,
            collect_debug=True,
        )

        st.subheader("최적 탐색 결과")
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("최적 각도 θ", f"{best_debug['theta']:.1f}°")
        r2.metric("pitch_x", f"{best_debug['pitch_x']:.0f} mm")
        r3.metric("pitch_y", f"{best_debug['pitch_y']:.0f} mm")
        r4.metric("row_shift", f"{best_debug['row_shift']:.1f} mm")
        r5.metric("평치 대비 밀도", f"{best_debug['density_vs_flat']:.3f}x")

        result_table = pd.DataFrame([{
            "theta_deg": best_debug["theta"],
            "pitch_x_mm": best_debug["pitch_x"],
            "pitch_y_mm": best_debug["pitch_y"],
            "row_shift_mm": best_debug["row_shift"],
            "area_per_tire_mm2": best_debug["area_per_tire"],
            "density_vs_flat": best_debug["density_vs_flat"],
            "bad_area_mm2": best_debug["bad_area"],
            "allowed_area_mm2": best_debug["allowed_area"],
            "interlock_count": best_debug["interlock_count"],
            "overlap_count": best_debug["overlap_count"],
            "central_ok": best_debug["central_ok"],
            "feasible": best_debug["feasible"],
        }])
        st.dataframe(result_table, use_container_width=True, hide_index=True)

        st.subheader("선정 패턴 시각화")
        st.pyplot(visualize_pattern(best_debug, cfg), clear_figure=True)

        st.subheader("전체 후보 결과")
        st.dataframe(records_df.sort_values("density_vs_flat", ascending=False), use_container_width=True, hide_index=True)

        csv = records_df.to_csv(index=False, encoding="utf-8-sig")
        st.download_button("탐색 결과 CSV 다운로드", csv, file_name="tire_angle_search_results.csv", mime="text/csv")

    else:
        st.info("왼쪽 사이드바에서 타이어 규격과 탐색 조건을 설정한 뒤 실행하세요.")


if __name__ == "__main__":
    main()
