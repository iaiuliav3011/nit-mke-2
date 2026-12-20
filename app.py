import numpy as np
import pandas as pd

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

    def get_or_add(pt):
        for idx, ex in enumerate(nodes):
            if np.linalg.norm(pt - ex) < tol:
                return idx
        nodes.append(pt.copy())
        return len(nodes) - 1

    map1 = [get_or_add(pt) for pt in pts1]
    map2 = [get_or_add(pt) for pt in pts2]
    elements = [(map1[k], map1[k + 1], 1) for k in range(int(n1))] + [
        (map2[k], map2[k + 1], 2) for k in range(int(n2))
    ]
    ends = [map1[0], map1[-1], map2[0], map2[-1]]
    supports = [idx for idx in set(ends) if ends.count(idx) == 1]
    return np.array(nodes, dtype=float), elements, supports


def run_solver(coords0, elements, df_nodes, EF, Ny, q1, q2, geom_nl, phys_nl, steps, adaptive):
    n_nodes = len(coords0)
    ndof = 3 * n_nodes
    fixed = []
    for idx, r in df_nodes.iterrows():
        if r["X"]:
            fixed.append(3 * idx)
        if r["Y"]:
            fixed.append(3 * idx + 1)
        if r["Z"]:
            fixed.append(3 * idx + 2)
    free = np.setdiff1d(np.arange(ndof), fixed)
    if len(free) == 0:
        return coords0, np.zeros_like(coords0), pd.DataFrame(), np.zeros((n_nodes, 3)), ["Все узлы закреплены."]

    L0_list = [np.linalg.norm(coords0[j] - coords0[i]) for i, j, _ in elements]
    F_tot = np.zeros(ndof)
    for idx, r in df_nodes.iterrows():
        F_tot[3 * idx + 2] += float(r["Pz (кН)"])
    for idx, (i, j, cid) in enumerate(elements):
        fn = 0.5 * (q1 if cid == 1 else q2) * L0_list[idx]
        F_tot[3 * i + 2] += fn
        F_tot[3 * j + 2] += fn

    def assemble(u_vec):
        coords = coords0 + u_vec.reshape((n_nodes, 3)) if geom_nl else coords0
        K_tan = np.zeros((ndof, ndof))
        F_int = np.zeros(ndof)
        res = []
        for idx, (i, j, cid) in enumerate(elements):
            L0 = L0_list[idx]
            e0 = (coords0[j] - coords0[i]) / L0
            if geom_nl:
                vec = coords[j] - coords[i]
                L = np.linalg.norm(vec)
                e = vec / L
                eps = (L - L0) / L0
            else:
                L, e = L0, e0
                eps = np.dot(u_vec[3 * j: 3 * j + 3] - u_vec[3 * i: 3 * i + 3], e0) / L0

            if phys_nl:
                if eps <= 0.0:
                    N, EA_t, st_txt = 0.0, 1e-5, "Выключен (провисание)"
                elif eps <= Ny / EF:
                    N, EA_t, st_txt = EF * eps, EF, "Растяжение (упруго)"
                else:
                    N, EA_t, st_txt = Ny + 0.01 * EF * (eps - Ny / EF), 0.01 * EF, "Пластичность"
            else:
                if geom_nl and eps < 0.0:
                    N, EA_t, st_txt = 0.0, 1e-5, "Провисание (N=0)"
                else:
                    N, EA_t = EF * eps, EF
                    st_txt = "Растяжение" if N >= 0 else "Сжатие"

            f_el = N * e
            dofs = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
            F_int[dofs[:3]] -= f_el
            F_int[dofs[3:]] += f_el
            eeT = np.outer(e, e)
            kb = ((EA_t / L0) * eeT + (max(N, 1e-4) / L) * (np.eye(3) - eeT)) if geom_nl else ((EA_t / L0) * eeT + 1e-4 * np.eye(3))
            K_tan[np.ix_(dofs, dofs)] += np.block([[kb, -kb], [-kb, kb]])
            res.append({"Стержень": idx + 1, "Нить": f"Нить {cid}", "Узлы": f"{i + 1} – {j + 1}", "L0 (м)": round(L0, 4), "L кон. (м)": round(L, 4), "Усилие N (кН)": round(N, 4), "Состояние": st_txt})
        return K_tan, F_int, res

    u = np.zeros(ndof)
    logs = []
    if steps == 0 or (not geom_nl and not phys_nl):
        K0, _, _ = assemble(u)
        u[free] = np.linalg.solve(K0[np.ix_(free, free)], F_tot[free])
        _, F_fin, res = assemble(u)
        logs.append("Выполнен линейный расчёт (шагов = 0).")
    else:
        lam, dlam_b, acc = 0.0, 1.0 / steps, 0
        dlam = dlam_b
        while lam < 1.0 - 1e-9:
            dlam = min(dlam, 1.0 - lam)
            lam_t = lam + dlam
            u_t = u.copy()
            ok = False
            for it in range(1, 35):
                Kt, Fi, _ = assemble(u_t)
                R = lam_t * F_tot - Fi
                rn = np.linalg.norm(R[free])
                if rn < 1e-6 * max(np.linalg.norm(lam_t * F_tot[free]), 1.0) or rn < 1e-7:
                    ok = True
                    break
                try:
                    u_t[free] += np.linalg.solve(Kt[np.ix_(free, free)], R[free])
                except np.linalg.LinAlgError:
                    break
            if ok:
                u, lam, acc = u_t, lam_t, acc + 1
                if adaptive and it <= 4 and dlam < dlam_b:
                    dlam = min(dlam_b, dlam * 1.5)
            elif adaptive:
                dlam *= 0.5
                if dlam < 1e-6:
                    logs.append(f"⚠️ Остановка на λ = {lam:.3f}: шаг слишком мал.")
                    break
            else:
                logs.append(f"⚠️ Шаг λ = {lam_t:.3f} не сошёлся.")
                u, lam = u_t, lam_t
        _, F_fin, res = assemble(u)
        logs.append(f"Выполнено шагов: {acc} (уровень нагрузки λ = {lam:.3f}).")

    return coords0 + u.reshape((n_nodes, 3)), u.reshape((n_nodes, 3)), pd.DataFrame(res), F_fin.reshape((n_nodes, 3)), logs
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def render_results(coords0, elements, edited_nodes, disp, df_elements, reactions, logs):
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
    show_nums = vis_col2.checkbox("Показывать номера узлов на схеме", value=True)

    coords_vis = coords0 + disp * scale
    fig = go.Figure()

    for idx, (i, j, _) in enumerate(elements):
        fig.add_trace(go.Scatter3d(
            x=[coords0[i, 0], coords0[j, 0]],
            y=[coords0[i, 1], coords0[j, 1]],
            z=[coords0[i, 2], coords0[j, 2]],
            mode="lines",
            line=dict(color="gray", width=2, dash="dash"),
            name="Исходная схема" if idx == 0 else None,
            showlegend=(idx == 0),
            hoverinfo="skip",
        ))

    for idx, (i, j, cid) in enumerate(elements):
        color = "royalblue" if cid == 1 else "darkorange"
        name = "Нить 1 (деформ.)" if cid == 1 else "Нить 2 (деформ.)"
        show_leg = (idx == 0) or (cid == 2 and elements[idx - 1][2] == 1)
        fig.add_trace(go.Scatter3d(
            x=[coords_vis[i, 0], coords_vis[j, 0]],
            y=[coords_vis[i, 1], coords_vis[j, 1]],
            z=[coords_vis[i, 2], coords_vis[j, 2]],
            mode="lines+markers",
            line=dict(color=color, width=5),
            marker=dict(size=3, color=color),
            name=name,
            showlegend=show_leg,
        ))

    sup_mask = edited_nodes["X"] | edited_nodes["Y"] | edited_nodes["Z"]
    fig.add_trace(go.Scatter3d(
        x=coords_vis[sup_mask, 0],
        y=coords_vis[sup_mask, 1],
        z=coords_vis[sup_mask, 2],
        mode="markers",
        marker=dict(size=7, color="red", symbol="diamond"),
        name="Опоры (закрепления)",
    ))

    if show_nums:
        fig.add_trace(go.Scatter3d(
            x=coords_vis[:, 0],
            y=coords_vis[:, 1],
            z=coords_vis[:, 2],
            mode="text",
            text=[str(k + 1) for k in range(len(coords_vis))],
            textposition="top center",
            textfont=dict(size=10, color="black"),
            name="Номера узлов",
        ))

    fig.update_layout(
        scene=dict(xaxis_title="X (м)", yaxis_title="Y (м)", zaxis_title="Z (м)", aspectmode="data"),
        height=560,
        margin=dict(l=0, r=0, b=0, t=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    tab1, tab2, tab3 = st.tabs(["Усилия в стержнях", "Перемещения узлов", "Опорные реакции"])
    with tab1:
        st.dataframe(df_elements, use_container_width=True, height=350)
    with tab2:
        st.dataframe(pd.DataFrame({
            "Узел": np.arange(1, len(coords0) + 1),
            "ΔX (м)": np.round(disp[:, 0], 5),
            "ΔY (м)": np.round(disp[:, 1], 5),
            "ΔZ (м)": np.round(disp[:, 2], 5),
        }), use_container_width=True, height=350)
    with tab3:
        st.dataframe(pd.DataFrame({
            "Узел": np.arange(1, len(coords0) + 1)[sup_mask],
            "Rx (кН)": np.round(reactions[sup_mask, 0], 4),
            "Ry (кН)": np.round(reactions[sup_mask, 1], 4),
            "Rz (кН)": np.round(reactions[sup_mask, 2], 4),
        }), use_container_width=True)
import streamlit as st
import numpy as np
import pandas as pd
from part1 import SORTAMENT, generate_mesh, run_solver
from part2 import render_results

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
    st.info(f"Длина 1-й нити: **{L1:.3f} м** | Шаг разбиения: **{L1 / n_seg1:.3f} м**")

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
    st.info(f"Длина 2-й нити: **{L2:.3f} м** | Шаг разбиения: **{L2 / n_seg2:.3f} м**")

coords0, elements, default_supports = generate_mesh(p1_start, p1_end, n_seg1, p2_start, p2_end, n_seg2)

st.header("2. Узлы, закрепления и узловые нагрузки")
st.caption("Для каждого узла доступны 6 флажков закреплений. В расчёт нити передаются линейные связи **X, Y, Z**.")
geom_sig = (
    round(x1_s, 4), round(y1_s, 4), round(z1_s, 4), round(x1_e, 4), round(y1_e, 4), round(z1_e, 4), int(n_seg1),
    round(x2_s, 4), round(y2_s, 4), round(z2_s, 4), round(x2_e, 4), round(y2_e, 4), round(z2_e, 4), int(n_seg2)
)
node_rows = [
    {
        "Узел": idx + 1, "X (м)": round(pt[0], 4), "Y (м)": round(pt[1], 4), "Z (м)": round(pt[2], 4),
        "X": idx in default_supports, "Y": idx in default_supports, "Z": idx in default_supports,
        "UX": False, "UY": False, "UZ": False, "Pz (кН)": 0.0,
    }
    for idx, pt in enumerate(coords0)
]
edited_nodes = st.data_editor(
    pd.DataFrame(node_rows), key=f"nodes_editor_{hash(geom_sig)}", use_container_width=True, height=280,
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
    prof = SORTAMENT[col_s1.selectbox("Выберите профиль / канат из сортамента:", list(SORTAMENT.keys()))]
    EF, q_self, Ny = prof["E"] * (prof["A_cm2"] * 1e-4), prof["q"], prof["Ny"]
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
add_sw = col_l3.checkbox("Учесть собственный вес (согласно жёсткости) на обе нити", value=False)
q1_tot = q1_ext - (q_self if add_sw else 0.0)
q2_tot = q2_ext - (q_self if add_sw else 0.0)
st.caption(f"Суммарная погонная нагрузка по Z: на 1-ю нить = **{q1_tot:.4f} кН/м**, на 2-ю нить = **{q2_tot:.4f} кН/м**")

st.header("5. Настройки нелинейного расчёта")
col_n1, col_n2, col_n3, col_n4 = st.columns(4)
geom_nl = col_n1.checkbox("Геометрическая нелинейность", value=True)
phys_nl = col_n2.checkbox("Физическая нелинейность", value=False)
n_steps = col_n3.slider("Количество шагов (шаговый метод)", min_value=0, max_value=300, value=30)
auto_step = col_n4.checkbox("Автоматический подбор шага", value=True)

if L1 == 0 or L2 == 0:
    st.error("Длина каждой нити должна быть больше нуля.")
    st.stop()

coords_def, disp, df_el, reactions, logs = run_solver(
    coords0, elements, edited_nodes, EF, Ny, q1_tot, q2_tot, geom_nl, phys_nl, n_steps, auto_step
)
render_results(coords0, elements, edited_nodes, disp, df_el, reactions, logs)
