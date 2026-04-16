import itertools
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.opt import SolverFactory


# ============================================================
# 1. 全局参数
# ============================================================
DELTA_S = 10.0
NUM_SAMPLES_PER_ROUTE = 10
TIME_GAP = 10.0

GLOBAL_SPEED_LIMITS_KMH = [40.0, 60.0, 70.0, 80.0]
LOCAL_SPEED_LIMIT_OPTIONS_KMH = [None, 60.0, 40.0]
SECTION_LENGTH_M = 500.0
ROUTE_SECTION_STARTS_KM = {
    25: [10.0, 15.0, 20.0],
    20: [8.0, 12.0, 15.0],
    18: [7.0, 11.0, 14.0],
    15: [8.0, 12.0],
}

A_MAX = 1.0
A_MIN = -1.0
V0 = 0.0
VF = 0.0

C0 = 0.001
A_R = 0.00002
B_R = 0.00000001

J_MIN = -0.4
J_MAX = 0.4

TINY_GRADE_AMPLITUDE = 1e-8
TINY_CURVE_RES = 1e-8

IPOPT_EXECUTABLE = None
IPOPT_OPTIONS = {
    "tol": 1e-6,
    "print_level": 0,
    "max_iter": 5000,
}

OUTPUT_DIR = "generated_trajectory_dataset_energy_only_fixed"


# ============================================================
# 2. 基础函数
# ============================================================
def base_resistance(v):
    return C0 + A_R * v**2 + B_R * v


def generate_near_zero_line_profiles(length_m: int, delta_s: float):
    n = int(length_m / delta_s)
    s = np.linspace(0.0, length_m, n + 1)

    gradient = TINY_GRADE_AMPLITUDE * np.sin(2 * np.pi * s / max(length_m, 1.0))
    curve_radius = np.full(n + 1, 1e12)
    curve_res = np.full(n + 1, TINY_CURVE_RES)
    grade_res = gradient
    line_res = grade_res + curve_res

    return s, gradient, curve_radius, curve_res, line_res


def build_route_configs() -> List[Dict[str, object]]:
    route_configs: List[Dict[str, object]] = []
    for route_length_km, section_starts_km in ROUTE_SECTION_STARTS_KM.items():
        for global_limit_kmh in GLOBAL_SPEED_LIMITS_KMH:
            for section_limits_kmh in itertools.product(
                LOCAL_SPEED_LIMIT_OPTIONS_KMH,
                repeat=len(section_starts_km),
            ):
                route_configs.append({
                    "route_length_km": route_length_km,
                    "global_limit_kmh": global_limit_kmh,
                    "section_starts_km": list(section_starts_km),
                    "section_limits_kmh": list(section_limits_kmh),
                })
    return route_configs


def format_limit_value(limit_kmh: Optional[float]) -> str:
    return "none" if limit_kmh is None else str(int(limit_kmh))


def format_section_limit_info(
    global_limit_kmh: float,
    section_starts_km: List[float],
    section_limits_kmh: List[Optional[float]],
) -> str:
    parts = [f"global:{int(global_limit_kmh)}"]
    for start_km, limit_kmh in zip(section_starts_km, section_limits_kmh):
        end_km = start_km + SECTION_LENGTH_M / 1000.0
        parts.append(f"{start_km:g}-{end_km:g}km:{format_limit_value(limit_kmh)}")
    return " | ".join(parts)


def generate_speed_limit_file(
    length_m: int,
    delta_s: float,
    output_dir: str,
    route_length_km: int,
    global_limit_kmh: float,
    section_starts_km: List[float],
    section_limits_kmh: List[Optional[float]],
):
    n = int(length_m / delta_s)
    s = np.linspace(0.0, length_m, n + 1)

    v_min = np.zeros(n + 1)
    v_max = np.full(n + 1, global_limit_kmh / 3.6)

    for start_km, section_limit_kmh in zip(section_starts_km, section_limits_kmh):
        if section_limit_kmh is None:
            continue

        start_m = start_km * 1000.0
        end_m = min(start_m + SECTION_LENGTH_M, length_m)
        mask = (s >= start_m) & (s <= end_m)
        v_max[mask] = np.minimum(v_max[mask], section_limit_kmh / 3.6)

    v_min[0] = 0.0
    v_max[0] = 0.0
    v_min[-1] = 0.0
    v_max[-1] = 0.0

    df = pd.DataFrame({
        "s": s,
        "v_min": v_min,
        "v_max": v_max,
    })

    section_tag = "_".join(
        f"{int(start_km)}km-{format_limit_value(limit_kmh)}"
        for start_km, limit_kmh in zip(section_starts_km, section_limits_kmh)
    )
    file_path = os.path.join(
        output_dir,
        f"speed_limits_{route_length_km}km_global{int(global_limit_kmh)}_{section_tag}.csv",
    )
    df.to_csv(file_path, index=False)
    return df, file_path


def build_solver():
    if IPOPT_EXECUTABLE:
        solver = SolverFactory("ipopt", executable=IPOPT_EXECUTABLE)
    else:
        solver = SolverFactory("ipopt")

    if solver is None or not solver.available(False):
        raise RuntimeError("未检测到 IPOPT，请先安装 IPOPT 或设置 IPOPT_EXECUTABLE。")

    for k, v in IPOPT_OPTIONS.items():
        solver.options[k] = v
    return solver


# ============================================================
# 3. 初值构造
# ============================================================
def build_kinematic_initial_guess(length_m: int, delta_s: float, v_max_array: np.ndarray):
    n = int(length_m / delta_s)

    v_fwd = np.zeros(n + 1)
    v_fwd[0] = V0
    for k in range(n):
        v_next_sq = v_fwd[k] ** 2 + 2.0 * A_MAX * delta_s
        v_fwd[k + 1] = min(np.sqrt(max(v_next_sq, 0.0)), v_max_array[k + 1])

    v_bwd = np.zeros(n + 1)
    v_bwd[-1] = VF
    for k in range(n - 1, -1, -1):
        v_prev_sq = v_bwd[k + 1] ** 2 + 2.0 * abs(A_MIN) * delta_s
        v_bwd[k] = min(np.sqrt(max(v_prev_sq, 0.0)), v_max_array[k])

    v_init = np.minimum(v_fwd, v_bwd)
    v_init[0] = V0
    v_init[-1] = VF

    t_init = np.zeros(n + 1)
    eps = 1e-6
    for k in range(n):
        denom = max(v_init[k] + v_init[k + 1], eps)
        t_init[k + 1] = t_init[k] + 2.0 * delta_s / denom

    T_init = np.zeros(n)
    B_init = np.zeros(n)
    for k in range(n):
        net_req = (
            (v_init[k + 1] ** 2 - v_init[k] ** 2) / (2.0 * delta_s)
            + base_resistance(v_init[k])
        )
        if net_req >= 0:
            T_init[k] = min(net_req, A_MAX)
            B_init[k] = 0.0
        else:
            T_init[k] = 0.0
            B_init[k] = max(net_req, A_MIN)

    return {
        "v": v_init,
        "t": t_init,
        "T": T_init,
        "B": B_init,
    }


def build_scaled_guess_from_solution(
    sol_ref: Dict[str, np.ndarray],
    target_time: float,
    length_m: int,
    delta_s: float,
    v_min_array: np.ndarray,
    v_max_array: np.ndarray,
    line_res_array: np.ndarray,
):
    n = int(length_m / delta_s)
    t_ref = sol_ref["t"][-1]
    scale = min(t_ref / max(target_time, 1e-6), 1.0)

    v_init = sol_ref["v"] * scale
    v_init = np.minimum(v_init, v_max_array)
    v_init = np.maximum(v_init, v_min_array)
    v_init[0] = V0
    v_init[-1] = VF

    t_init = np.zeros(n + 1)
    eps = 1e-6
    for k in range(n):
        denom = max(v_init[k] + v_init[k + 1], eps)
        t_init[k + 1] = t_init[k] + 2.0 * delta_s / denom
    if t_init[-1] > 0:
        t_init *= target_time / t_init[-1]

    T_init = np.zeros(n)
    B_init = np.zeros(n)
    for k in range(n):
        net_req = (
            (v_init[k + 1] ** 2 - v_init[k] ** 2) / (2.0 * delta_s)
            + base_resistance(v_init[k])
            + line_res_array[k]
        )
        if net_req >= 0:
            T_init[k] = min(net_req, A_MAX)
            B_init[k] = 0.0
        else:
            T_init[k] = 0.0
            B_init[k] = max(net_req, A_MIN)

    return {
        "v": v_init,
        "t": t_init,
        "T": T_init,
        "B": B_init,
    }


# ============================================================
# 4. 模型构建
# ============================================================
def build_model(
    length_m: int,
    delta_s: float,
    v_min_array: np.ndarray,
    v_max_array: np.ndarray,
    line_res_array: np.ndarray,
    mode: str,
    target_time: Optional[float] = None,
    init_guess: Optional[Dict[str, np.ndarray]] = None,
):
    n = int(length_m / delta_s)
    model = pyo.ConcreteModel()

    model.K = pyo.RangeSet(0, n)
    model.KC = pyo.RangeSet(0, n - 1)

    if init_guess is None:
        init_guess = build_kinematic_initial_guess(length_m, delta_s, v_max_array)

    def v_init_rule(model, k):
        return float(max(init_guess["v"][k], 0.0))

    def t_init_rule(model, k):
        return float(max(init_guess["t"][k], 0.0))

    def T_init_rule(model, k):
        return float(np.clip(init_guess["T"][k], 0.0, A_MAX))

    def B_init_rule(model, k):
        return float(np.clip(init_guess["B"][k], A_MIN, 0.0))

    model.T = pyo.Var(model.KC, domain=pyo.NonNegativeReals, bounds=(0.0, A_MAX), initialize=T_init_rule)
    model.B = pyo.Var(model.KC, bounds=(A_MIN, 0.0), initialize=B_init_rule)
    model.v = pyo.Var(model.K, domain=pyo.NonNegativeReals, initialize=v_init_rule)
    model.t = pyo.Var(model.K, domain=pyo.NonNegativeReals, initialize=t_init_rule)

    if mode == "min_time":
        model.obj = pyo.Objective(expr=model.t[n], sense=pyo.minimize)
    elif mode == "min_energy":
        model.obj = pyo.Objective(expr=sum(model.T[k] * delta_s for k in model.KC), sense=pyo.minimize)
    else:
        raise ValueError(f"未知 mode: {mode}")

    def dynamics_rule(model, k):
        vk = model.v[k]
        total_res = base_resistance(vk) + float(line_res_array[k])
        net_force = model.T[k] + model.B[k] - total_res
        return model.v[k + 1] ** 2 - model.v[k] ** 2 == 2.0 * net_force * delta_s

    model.dynamics = pyo.Constraint(model.KC, rule=dynamics_rule)

    EPS_V = 1e-6

    def time_rule(model, k):
        return model.t[k + 1] - model.t[k] == 2.0 * delta_s / (model.v[k] + model.v[k + 1] + EPS_V)

    model.time_integral = pyo.Constraint(model.KC, rule=time_rule)
    model.v0_const = pyo.Constraint(expr=model.v[0] == V0)
    model.vF_const = pyo.Constraint(expr=model.v[n] == VF)
    model.t0_const = pyo.Constraint(expr=model.t[0] == 0.0)

    def vmax_rule(model, k):
        return model.v[k] <= float(v_max_array[k])

    def vmin_rule(model, k):
        return model.v[k] >= float(v_min_array[k])

    model.vmax_path = pyo.Constraint(model.K, rule=vmax_rule)
    model.vmin_path = pyo.Constraint(model.K, rule=vmin_rule)

    def jerk_rule(model, k):
        return pyo.inequality(
            J_MIN,
            (model.T[k + 1] + model.B[k + 1]) - (model.T[k] + model.B[k]),
            J_MAX,
        )

    if n >= 2:
        model.jerk_constraint = pyo.Constraint(pyo.RangeSet(0, n - 2), rule=jerk_rule)

    if mode == "min_energy":
        if target_time is None:
            raise ValueError("min_energy 模式必须提供 target_time")
        model.target_time_const = pyo.Constraint(expr=model.t[n] == float(target_time))

    return model


# ============================================================
# 5. 求解与提取
# ============================================================
def extract_solution(model, length_m: int, delta_s: float):
    n = int(length_m / delta_s)
    return {
        "T": np.array([pyo.value(model.T[k]) for k in range(n)], dtype=float),
        "B": np.array([pyo.value(model.B[k]) for k in range(n)], dtype=float),
        "v": np.array([pyo.value(model.v[k]) for k in range(n + 1)], dtype=float),
        "t": np.array([pyo.value(model.t[k]) for k in range(n + 1)], dtype=float),
    }


def solve_model(model, solver, length_m: int, delta_s: float):
    start = time.time()
    results = solver.solve(model, tee=False)
    elapsed = time.time() - start

    ok = (
        results.solver.status == pyo.SolverStatus.ok
        and results.solver.termination_condition in [
            pyo.TerminationCondition.optimal,
            pyo.TerminationCondition.locallyOptimal,
        ]
    )

    if not ok:
        return None, elapsed, results

    return extract_solution(model, length_m, delta_s), elapsed, results


# ============================================================
# 6. 单条数据整理
# ============================================================
def build_case_dataframe(
    sample_id: int,
    route_length_km: int,
    final_time: float,
    s: np.ndarray,
    gradient: np.ndarray,
    curve_radius: np.ndarray,
    v_max_array: np.ndarray,
    sol: Dict[str, np.ndarray],
):
    control_acc = np.r_[sol["T"] + sol["B"], (sol["T"][-1] + sol["B"][-1]) if len(sol["T"]) > 0 else np.nan]

    df = pd.DataFrame({
        "sample_id": sample_id,
        "length": route_length_km,
        "total_time": final_time,
        "x": s,
        "v_limit": v_max_array * 3.6,
        "gradient": gradient,
        "curvature": curve_radius,
        "v(km/h)": sol["v"] * 3.6,
        "a": control_acc,
    })
    return df


# ============================================================
# 7. 主程序
# ============================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    solver = build_solver()

    all_rows = []
    route_configs = build_route_configs()
    experiment_group_id = 1

    print(f"开始生成数据，共 {len(route_configs)} 组限速配置。\n")

    for config_idx, config in enumerate(route_configs, start=1):
        route_length_km = int(config["route_length_km"])
        global_limit_kmh = float(config["global_limit_kmh"])
        section_starts_km = list(config["section_starts_km"])
        section_limits_kmh = list(config["section_limits_kmh"])
        length_m = int(route_length_km * 1000)

        print(
            f"================ 配置 {config_idx}/{len(route_configs)} | "
            f"{route_length_km}km | 全局限速 {int(global_limit_kmh)} km/h ================"
        )

        df_limit, speed_limit_path = generate_speed_limit_file(
            length_m=length_m,
            delta_s=DELTA_S,
            output_dir=OUTPUT_DIR,
            route_length_km=route_length_km,
            global_limit_kmh=global_limit_kmh,
            section_starts_km=section_starts_km,
            section_limits_kmh=section_limits_kmh,
        )
        v_min_array = df_limit["v_min"].to_numpy(dtype=float)
        v_max_array = df_limit["v_max"].to_numpy(dtype=float)

        s, gradient, curve_radius, curve_res, line_res = generate_near_zero_line_profiles(length_m, DELTA_S)

        init_guess_min_time = build_kinematic_initial_guess(length_m, DELTA_S, v_max_array)
        min_time_model = build_model(
            length_m=length_m,
            delta_s=DELTA_S,
            v_min_array=v_min_array,
            v_max_array=v_max_array,
            line_res_array=line_res,
            mode="min_time",
            init_guess=init_guess_min_time,
        )
        min_time_sol, min_time_elapsed, min_time_results = solve_model(min_time_model, solver, length_m, DELTA_S)

        if min_time_sol is None:
            raise RuntimeError(
                f"{route_length_km}km / global {global_limit_kmh}kmh 最短时间求解失败，"
                f"终止条件: {min_time_results.solver.termination_condition}"
            )

        true_min_time = float(min_time_sol["t"][-1])
        limit_info = format_section_limit_info(global_limit_kmh, section_starts_km, section_limits_kmh)
        print(f"最短可行运行时间: {true_min_time:.3f} s, 求解耗时 {min_time_elapsed:.2f} s")
        print(f"限速配置: {limit_info}")

        prev_sol = min_time_sol

        for sample_idx in range(NUM_SAMPLES_PER_ROUTE):
            target_time = true_min_time + sample_idx * TIME_GAP
            print(f"  -> 样本 {sample_idx + 1:02d}/{NUM_SAMPLES_PER_ROUTE}, target_time = {target_time:.3f} s")

            if sample_idx == 0:
                init_guess = min_time_sol
            else:
                init_guess = build_scaled_guess_from_solution(
                    sol_ref=prev_sol,
                    target_time=target_time,
                    length_m=length_m,
                    delta_s=DELTA_S,
                    v_min_array=v_min_array,
                    v_max_array=v_max_array,
                    line_res_array=line_res,
                )

            energy_model = build_model(
                length_m=length_m,
                delta_s=DELTA_S,
                v_min_array=v_min_array,
                v_max_array=v_max_array,
                line_res_array=line_res,
                mode="min_energy",
                target_time=target_time,
                init_guess=init_guess,
            )
            sol, elapsed, results = solve_model(energy_model, solver, length_m, DELTA_S)

            if sol is None:
                energy_model = build_model(
                    length_m=length_m,
                    delta_s=DELTA_S,
                    v_min_array=v_min_array,
                    v_max_array=v_max_array,
                    line_res_array=line_res,
                    mode="min_energy",
                    target_time=target_time,
                    init_guess=min_time_sol,
                )
                sol, elapsed, results = solve_model(energy_model, solver, length_m, DELTA_S)

            if sol is None:
                print(f"     样本失败，已跳过。终止条件: {results.solver.termination_condition}")
                continue

            prev_sol = sol
            final_time = float(sol["t"][-1])
            sample_id = experiment_group_id
            print(f"     成功，sample_id = {sample_id}, final_time = {final_time:.3f} s")

            df_case = build_case_dataframe(
                sample_id=sample_id,
                route_length_km=route_length_km,
                final_time=final_time,
                s=s,
                gradient=gradient,
                curve_radius=curve_radius,
                v_max_array=v_max_array,
                sol=sol,
            )

            all_rows.append(df_case)
            experiment_group_id += 1

    if all_rows:
        df_all = pd.concat(all_rows, axis=0, ignore_index=True)
        all_csv_path = os.path.join(OUTPUT_DIR, "trajectory_dataset_all.csv")
        df_all.to_csv(all_csv_path, index=False)
        print(f"\n总数据 CSV 已保存: {all_csv_path}")

        npy_path = os.path.join(OUTPUT_DIR, "trajectory_dataset_all.npy")
        np.save(npy_path, df_all.to_records(index=False), allow_pickle=True)
        print(f"总数据 NPY 已保存: {npy_path}")

    print("\n全部完成。")


if __name__ == "__main__":
    main()
