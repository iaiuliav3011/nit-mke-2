import numpy as np

SORTAMENT = {
    "Канат одинарной свивки Ø10 мм (ГОСТ 3062-80)": {"A_cm2": 0.588, "E": 1.3e8, "q": 0.0049, "Ny": 75.0},
    "Канат одинарной свивки Ø15 мм (ГОСТ 3063-80)": {"A_cm2": 1.320, "E": 1.3e8, "q": 0.0110, "Ny": 168.0},
    "Канат двойной свивки Ø20 мм (ГОСТ 7668-80)": {"A_cm2": 1.850, "E": 1.1e8, "q": 0.0155, "Ny": 215.0},
    "Канат двойной свивки Ø28 мм (ГОСТ 7668-80)": {"A_cm2": 3.620, "E": 1.1e8, "q": 0.0305, "Ny": 420.0},
    "Круг стальной Ø16 мм С245 (ГОСТ 2590-2006)": {"A_cm2": 2.011, "E": 2.06e8, "q": 0.0155, "Ny": 49.3},
    "Круг стальной Ø20 мм С245 (ГОСТ 2590-2006)": {"A_cm2": 3.142, "E": 2.06e8, "q": 0.0242, "Ny": 77.0},
    "Круг стальной Ø25 мм С345 (ГОСТ 2590-2006)": {"A_cm2": 4.909, "E": 2.06e8, "q": 0.0378, "Ny": 169.4},
}


def generate_mesh(p1_s, p1_e, n1, p2_s, p2_e, n2, tol=1e-4):
    pts1 = np.linspace(p1_s, p1_e, int(n1) + 1)
    pts2 = np.linspace(p2_s, p2_e, int(n2) + 1)
    nodes = []

    def get_or_add_node(pt):
        for idx, existing in enumerate(nodes):
            if np.linalg.norm(pt - existing) < tol:
                return idx
        nodes.append(pt.copy())
        return len(nodes) - 1

    map1 = [get_or_add_node(pt) for pt in pts1]
    map2 = [get_or_add_node(pt) for pt in pts2]
    elements = []
    for k in range(int(n1)):
        elements.append((map1[k], map1[k + 1], 1))
    for k in range(int(n2)):
        elements.append((map2[k], map2[k + 1], 2))

    end_candidates = [map1[0], map1[-1], map2[0], map2[-1]]
    boundary_nodes = [idx for idx in set(end_candidates) if end_candidates.count(idx) == 1]
    return np.array(nodes, dtype=float), elements, boundary_nodes
import numpy as np
import pandas as pd


def run_solver(coords0, elements, df_nodes, EF, Ny, q1, q2, geom_nl, phys_nl, steps, adaptive):
    n_nodes = len(coords0)
    ndof = 3 * n_nodes

    fixed_dofs = []
    for idx, row in df_nodes.iterrows():
        if row["X"]:
            fixed_dofs.append(3 * idx)
        if row["Y"]:
            fixed_dofs.append(3 * idx + 1)
        if row["Z"]:
            fixed_dofs.append(3 * idx + 2)
    free_dofs = np.setdiff1d(np.arange(ndof), fixed_dofs)

    if len(free_dofs) == 0:
        return coords0, np.zeros_like(coords0), pd.DataFrame(), np.zeros((n_nodes, 3)), ["Все узлы полностью закреплены."]

    L0_list = [np.linalg.norm(coords0[j] - coords0[i]) for i, j, _ in elements]

    F_total = np.zeros(ndof)
    for idx, row in df_nodes.iterrows():
        F_total[3 * idx + 2] += float(row["Pz (кН)"])

    for el_idx, (i, j, cable_id) in enumerate(elements):
        L0 = L0_list[el_idx]
        q_el = q1 if cable_id == 1 else q2
        f_nodal = 0.5 * q_el * L0
        F_total[3 * i + 2] += f_nodal
        F_total[3 * j + 2] += f_nodal

    def assemble(u_vec):
        coords = coords0 + u_vec.reshape((n_nodes, 3)) if geom_nl else coords0
        K_tan = np.zeros((ndof, ndof))
        F_int = np.zeros(ndof)
        el_results = []

        for el_idx, (i, j, cable_id) in enumerate(elements):
            L0 = L0_list[el_idx]
            vec0 = coords0[j] - coords0[i]
            e0 = vec0 / L0

            if geom_nl:
                vec = coords[j] - coords[i]
                L = np.linalg.norm(vec)
                e = vec / L
                eps = (L - L0) / L0
            else:
                L = L0
                e = e0
                du_el = u_vec[3 * j: 3 * j + 3] - u_vec[3 * i: 3 * i + 3]
                eps = np.dot(du_el, e0) / L0

            if phys_nl:
                if eps <= 0.0:
                    N = 0.0
                    EA_t = 1e-5
                    state = "Выключен (провисание)"
                else:
                    eps_y = Ny / EF
                    if eps <= eps_y:
                        N = EF * eps
                        EA_t = EF
                        state = "Растяжение (упруго)"
                    else:
                        N = Ny + 0.01 * EF * (eps - eps_y)
                        EA_t = 0.01 * EF
                        state = "Пластичность (текучесть)"
            else:
                if geom_nl and eps < 0.0:
                    N = 0.0
                    EA_t = 1e-5
                    state = "Провисание (N=0)"
                else:
                    N = EF * eps
                    EA_t = EF
                    state = "Растяжение" if N >= 0 else "Сжатие"

            f_el = N * e
            dofs = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
            F_int[dofs[:3]] -= f_el
            F_int[dofs[3:]] += f_el

            eeT = np.outer(e, e)
            if geom_nl:
                N_geom = max(N, 1e-4)
                k_block = (EA_t / L0) * eeT + (N_geom / L) * (np.eye(3) - eeT)
            else:
                k_block = (EA_t / L0) * eeT + 1e-4 * np.eye(3)

            K_el = np.block([[k_block, -k_block], [-k_block, k_block]])
            K_tan[np.ix_(dofs, dofs)] += K_el

            el_results.append({
                "Стержень": el_idx + 1,
                "Нить": f"Нить {cable_id}",
                "Узлы": f"{i + 1} – {j + 1}",
                "L0 (м)": round(L0, 4),
                "L кон. (м)": round(L, 4),
                "Усилие N (кН)": round(N, 4),
                "Состояние": state,
            })

        return K_tan, F_int, el_results

    u = np.zeros(ndof)
    log_msgs = []

    if steps == 0 or (not geom_nl and not phys_nl):
        K0, _, _ = assemble(u)
        u[free_dofs] = np.linalg.solve(K0[np.ix_(free_dofs, free_dofs)], F_total[free_dofs])
        _, F_int_final, el_results = assemble(u)
        log_msgs.append("Выполнен одношаговый линейный расчёт (шагов = 0).")
    else:
        lam = 0.0
        dlam_base = 1.0 / steps
        dlam = dlam_base
        accepted_steps = 0

        while lam < 1.0 - 1e-9:
            if lam + dlam > 1.0:
                dlam = 1.0 - lam
            lam_trial = lam + dlam
            F_target = lam_trial * F_total
            u_trial = u.copy()
            converged = False

            for it in range(1, 35):
                K_tan, F_int, _ = assemble(u_trial)
                R = F_target - F_int
                res_norm = np.linalg.norm(R[free_dofs])
                ref_norm = max(np.linalg.norm(F_target[free_dofs]), 1.0)

                if res_norm < 1e-6 * ref_norm or res_norm < 1e-7:
                    converged = True
                    break

                try:
                    du = np.linalg.solve(K_tan[np.ix_(free_dofs, free_dofs)], R[free_dofs])
                    u_trial[free_dofs] += du
                except np.linalg.LinAlgError:
                    converged = False
                    break

            if converged:
                u = u_trial
                lam = lam_trial
                accepted_steps += 1
                if adaptive and it <= 4 and dlam < dlam_base:
                    dlam = min(dlam_base, dlam * 1.5)
            else:
                if adaptive:
                    dlam *= 0.5
                    if dlam < 1e-6:
                        log_msgs.append(f"⚠️ Расчёт остановлен на λ = {lam:.3f}: шаг стал слишком малым.")
                        break
                else:
                    log_msgs.append(f"⚠️ Шаг на λ = {lam_trial:.3f} не сошёлся (включите автоподбор шага).")
                    u = u_trial
                    lam = lam_trial

        _, F_int_final, el_results = assemble(u)
        log_msgs.append(f"Успешно выполнено шагов: {accepted_steps} (достигнут уровень нагрузки λ = {lam:.3f}).")

    coords_final = coords0 + u.reshape((n_nodes, 3))
    reactions = F_int_final.reshape((n_nodes, 3))
    return coords_final, u.reshape((n_nodes, 3)), pd.DataFrame(el_results), reactions, log_msgs
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from data import SORTAMENT, generate_mesh
from solver import run_solver

st.set_page_config(page_title="Расчёт двух нелинейных нитей", layout="wide")
st.title("Расчёт системы двух геометрически и физически нелинейных нитей")

st.header("1. Геометрия и разбиение нитей")
col_c1, col_c2 = st.columns(2)

with col_c1:
    st.subheader("Первая нить")
    c1_s1, c1_s2, c1_s3 = st.columns(3)
    x1_s = c1_s1.number_input("Начало X1 (м)", value=0.0, step=1.0)
    y1_s = c1_s2.number_input("Начало Y1 (м)", value=0.0, step=1.0)
    z1_s = c1_s3.number_input("Начало Z1 (м)", value=0.0, step=1.0)
    c1_e1, c1_e2, c1_e3 = st.columns(3)
    x1_e = c1_e1.number_input("Конец X1 (м)", value=20.0, step=1.0)
    y1_e = c1_e2.number_input("Конец Y1 (м)", value=0.0, step=1.0)
    z1_e = c1_e3.number_input("Конец Z1 (м)", value=0.0, step=1.0)
    n_seg1 = st.number_input("На сколько частей разбита 1-я нить", min_value=1, max_value=100, value=20, step=1)
    p1_start = np.array([x1_s, y1_s, z1_s], dtype=float)
    p1_end = np.array([x1_e, y1_e, z1_e], dtype=float)
    L1 = float(np.linalg.norm(p1_end - p1_start))
    step1 = L1 / n_seg1 if n_seg1 > 0 else 0.0
    st.info(f"Длина 1-й нити: **{L1:.3f} м** | Шаг разбиения: **{step1:.3f} м**")

with col_c2:
    st.subheader("Вторая нить")
    c2_s1, c2_s2, c2_s3 = st.columns(3)
    x2_s = c2_s1.number_input("Начало X2 (м)", value=20.0, step=1.0)
    y2_s = c2_s2.number_input("Начало Y2 (м)", value=0.0, step=1.0)
    z2_s = c2_s3.number_input("Начало Z2 (м)", value=0.0, step=1.0)
    c2_e1, c2_e2, c2_e3 = st.columns(3)
    x2_e = c2_e1.number_input("Конец X2 (м)", value=20.0, step=1.0)
    y2_e = c2_e2.number_input("Конец Y2 (м)", value=20.0, step=1.0)
    z2_e = c2_e3.number_input("Конец Z2 (м)", value=0.0, step=1.0)
    n_seg2 = st.number_input("На сколько частей разбита 2-я нить", min_value=1, max_value=100, value=20, step=1)
    p2_start = np.array([x2_s, y2_s, z2_s], dtype=float)
    p2_end = np.array([x2_e, y2_e, z2_e], dtype=float)
    L2 = float(np.linalg.norm(p2_end - p2_start))
    step2 = L2 / n_seg2 if n_seg2 > 0 else 0.0
    st.info(f"Длина 2-й нити: **{L2:.3f} м** | Шаг разбиения: **{step2:.3f} м**")

coords0, elements, default_supports = generate_mesh(p1_start, p1_end, n_seg1, p2_start, p2_end, n_seg2)

st.header("2. Узлы, закрепления и узловые нагрузки")
st.caption("Для каждого узла доступны 6 флажков закреплений. В расчёт нити передаются линейные связи **X, Y, Z**.")

geom_signature = (
    round(x1_s, 4), round(y1_s, 4), round(z1_s, 4),
    round(x1_e, 4), round(y1_e, 4), round(z1_e, 4), int(n_seg1),
    round(x2_s, 4), round(y2_s, 4), round(z2_s, 4),
    round(x2_e, 4), round(y2_e, 4), round(z2_e, 4), int(n_seg2)
)

node_rows = []
for idx, pt in enumerate(coords0):
    is_sup = idx in default_supports
    node_rows.append({
        "Узел": idx + 1, "X (м)": round(pt[0], 4), "Y (м)": round(pt[1], 4), "Z (м)": round(pt[2], 4),
        "X": is_sup, "Y": is_sup, "Z": is_sup, "UX": False, "UY": False, "UZ": False, "Pz (кН)": 0.0,
    })

edited_nodes = st.data_editor(
    pd.DataFrame(node_rows),
    key=f"nodes_editor_{hash(geom_signature)}",
    use_container_width=True,
    height=280,
    disabled=["Узел", "X (м)", "Y (м)", "Z (м)"],
    column_config={
        "X": st.column_config.CheckboxColumn("X"), "Y": st.column_config.CheckboxColumn("Y"),
        "Z": st.column_config.CheckboxColumn("Z"), "UX": st.column_config.CheckboxColumn("UX"),
        "UY": st.column_config.CheckboxColumn("UY"), "UZ": st.column_config.CheckboxColumn("UZ"),
        "Pz (кН)": st.column_config.NumberColumn("Pz (кН)", format="%.3f"),
    }
)

st.header("3. Задание жёсткостей")
stiff_mode = st.radio(
    "Вариант задания жёсткости:",
    ["Вариант 1: Выбор из сортамента", "Вариант 2: Ручной ввод характеристик EF (кН) и q (кН/м)"],
    horizontal=True
)

if stiff_mode == "Вариант 1: Выбор из сортамента":
    col_s1, col_s2 = st.columns([2, 1])
    profile_name = col_s1.selectbox("Выберите профиль / канат из сортамента:", list(SORTAMENT.keys()))
    prof = SORTAMENT[profile_name]
    EF = prof["E"] * (prof["A_cm2"] * 1e-4)
    q_self = prof["q"]
    Ny = prof["Ny"]
    col_s2.metric("Жёсткость EF (кН)", f"{EF:,.1f}")
    st.caption(f"Площадь A = {prof['A_cm2']} см² | Собственный вес q = {q_self:.4f} кН/м | Предел текучести Ny = {Ny:.1f} кН")
else:
    col_m1, col_m2, col_m3 = st.columns(3)
    EF = col_m1.number_input("Продольная жёсткость EF (кН)", min_value=1.0, value=62800.0, step=1000.0, format="%.1f")
    q_self = col_m2.number_input("Собственный вес q (кН/м)", min_value=0.0, value=0.0242, step=0.001, format="%.4f")
    Ny = col_m3.number_input("Предел текучести Ny (кН) для физ. нелинейности", min_value=0.1, value=150.0, step=10.0, format="%.1f")

st.header("4. Нагрузки на нити")
col_l1, col_l2, col_l3 = st.columns(3)
q1_ext = col_l1.number_input("Распределённая нагрузка на 1-ю нить q1 (кН/м)", value=-0.001, step=0.001, format="%.4f")
q2_ext = col_l2.number_input("Распределённая нагрузка на 2-ю нить q2 (кН/м)", value=-0.001, step=0.001, format="%.4f")
add_self_weight = col_l3.checkbox("Учесть собственный вес (согласно жёсткости) на обе нити", value=False)

q1_total = q1_ext - (q_self if add_self_weight else 0.0)
q2_total = q2_ext - (q_self if add_self_weight else 0.0)
st.caption(f"Суммарная погонная нагрузка по Z: на 1-ю нить = **{q1_total:.4f} кН/м**, на 2-ю нить = **{q2_total:.4f} кН/м**")

st.header("5. Настройки нелинейного расчёта")
col_n1, col_n2, col_n3, col_n4 = st.columns(4)
geom_nonlin = col_n1.checkbox("Геометрическая нелинейность", value=True)
phys_nonlin = col_n2.checkbox("Физическая нелинейность", value=False)
n_steps = col_n3.slider("Количество шагов (шаговый метод)", min_value=0, max_value=300, value=30)
auto_step = col_n4.checkbox("Автоматический подбор шага", value=True)

if L1 == 0 or L2 == 0:
    st.error("Длина каждой нити должна быть больше нуля.")
    st.stop()

coords_def, disp, df_elements, reactions, logs = run_solver(
    coords0, elements, edited_nodes, EF, Ny, q1_total, q2_total,
    geom_nonlin, phys_nonlin, n_steps, auto_step
)

for msg in logs:
    st.warning(msg) if "⚠️" in msg else st.success(msg)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Макс. прогиб ΔZ (м)", f"{np.min(disp[:, 2]):.4f}")
m2.metric("Макс. перемещение ΔX (м)", f"{np.max(np.abs(disp[:, 0])):.4f}")
m3.metric("Макс. перемещение ΔY (м)", f"{np.max(np.abs(disp[:, 1])):.4f}")
m4.metric("Макс. усилие N (кН)", f"{df_elements['Усилие N (кН)'].max():.3f}" if not df_elements.empty else "0.0")

st.subheader("3D-модель системы нитей")
vis_col1, vis_col2 = st.columns([1, 3])
scale = vis_col1.slider("Масштаб прогибов", 1.0, 50.0, 1.0, 0.5)
show_node_nums = vis_col2.checkbox("Показывать номера узлов на схеме", value=True)

coords_vis = coords0 + disp * scale
fig = go.Figure()

for idx, (i, j, cable_id) in enumerate(elements):
    fig.add_trace(go.Scatter3d(
        x=[coords0[i, 0], coords0[j, 0]], y=[coords0[i, 1], coords0[j, 1]], z=[coords0[i, 2], coords0[j, 2]],
        mode="lines", line=dict(color="gray", width=2, dash="dash"),
        name="Исходная схема" if idx == 0 else None, showlegend=(idx == 0), hoverinfo="skip"
    ))

for idx, (i, j, cable_id) in enumerate(elements):
    color = "royalblue" if cable_id == 1 else "darkorange"
    name = "Нить 1 (деформ.)" if cable_id == 1 else "Нить 2 (деформ.)"
    show_leg = (idx == 0) or (cable_id == 2 and elements[idx - 1][2] == 1)
    fig.add_trace(go.Scatter3d(
        x=[coords_vis[i, 0], coords_vis[j, 0]], y=[coords_vis[i, 1], coords_vis[j, 1]], z=[coords_vis[i, 2], coords_vis[j, 2]],
        mode="lines+markers", line=dict(color=color, width=5), marker=dict(size=3, color=color),
        name=name, showlegend=show_leg
    ))

sup_mask = edited_nodes["X"] | edited_nodes["Y"] | edited_nodes["Z"]
fig.add_trace(go.Scatter3d(
    x=coords_vis[sup_mask, 0], y=coords_vis[sup_mask, 1], z=coords_vis[sup_mask, 2],
    mode="markers", marker=dict(size=7, color="red", symbol="diamond"), name="Опоры (закрепления)"
))

if show_node_nums:
    fig.add_trace(go.Scatter3d(
        x=coords_vis[:, 0], y=coords_vis[:, 1], z=coords_vis[:, 2],
        mode="text", text=[str(k + 1) for k in range(len(coords_vis))],
        textposition="top center", textfont=dict(size=10, color="black"), name="Номера узлов"
    ))

fig.update_layout(
    scene=dict(xaxis_title="X (м)", yaxis_title="Y (м)", zaxis_title="Z (м)", aspectmode="data"),
    height=560, margin=dict(l=0, r=0, b=0, t=20)
)
st.plotly_chart(fig, use_container_width=True)

tab1, tab2, tab3 = st.tabs(["Усилия в стержнях", "Перемещения узлов", "Опорные реакции"])
with tab1:
    st.dataframe(df_elements, use_container_width=True, height=350)
with tab2:
    st.dataframe(pd.DataFrame({
        "Узел": np.arange(1, len(coords0) + 1),
        "ΔX (м)": np.round(disp[:, 0], 5), "ΔY (м)": np.round(disp[:, 1], 5), "ΔZ (м)": np.round(disp[:, 2], 5),
    }), use_container_width=True, height=350)
with tab3:
    st.dataframe(pd.DataFrame({
        "Узел": np.arange(1, len(coords0) + 1)[sup_mask],
        "Rx (кН)": np.round(reactions[sup_mask, 0], 4),
        "Ry (кН)": np.round(reactions[sup_mask, 1], 4),
        "Rz (кН)": np.round(reactions[sup_mask, 2], 4),
    }), use_container_width=True)
